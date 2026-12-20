import torch
import torch.nn as nn
import torch.nn.functional as F
import logging

from transformers import AutoTokenizer, CLIPVisionModel, CLIPImageProcessor, CLIPVisionConfig, CLIPTokenizer, \
    CLIPTextModel, CLIPTextConfig, CLIPVisionModelWithProjection, CLIPTextModelWithProjection, CLIPModel

import numpy as np
import os
from typing import Optional
from ablation_experiments.core.performance_profiler import (
    create_performance_profiler,
    noop_profiler_section,
)

logger = logging.getLogger(__name__)

# Import utility functions and helper classes from separated modules
from .clip_encoder_utils import complement_idx, find_max_derivative_position
from .clip_encoder_modules import AttentionHookManager, TokenClusteringHelper, CrossModalScorer

try:
    from ablation_experiments.methods.layer_selection import safe_parse_layer_selection
except Exception:
    def safe_parse_layer_selection(layers_config, total_layers=24, fallback=1):
        if isinstance(layers_config, int):
            if layers_config <= 0:
                layers_config = fallback
            return list(range(max(0, total_layers - layers_config), total_layers))
        if isinstance(layers_config, list):
            selected = set()
            for item in layers_config:
                if isinstance(item, int):
                    if 0 <= item < total_layers:
                        selected.add(item)
                elif isinstance(item, list) and len(item) == 2:
                    start, end = item
                    if 0 <= start <= end < total_layers:
                        selected.update(range(start, end + 1))
            return sorted(selected) if selected else safe_parse_layer_selection(fallback, total_layers, fallback)
        return safe_parse_layer_selection(fallback, total_layers, fallback)


class CLIPTextEncoder(nn.Module):
    ASSISTANT_MARKERS = ("ASSISTANT:", "Assistant:")
    USER_MARKERS = ("USER:", "Human:")

    def __init__(self, text_encoder, args, delay_load=False):
        super().__init__()

        self.is_loaded = False
        self.llm_tokenizer_source = self._resolve_llm_tokenizer_source()
        self.tokenzier_llama = AutoTokenizer.from_pretrained(self.llm_tokenizer_source, use_fast=False)
        self.text_encoder_name = text_encoder
        self.select_layer = args.mm_vision_select_layer
        self.select_feature = getattr(args, 'mm_text_select_feature', 'patch')
        self.max_length = args.max_length

        if not delay_load:
            self.load_model()
        else:
            self.cfg_only = CLIPTextConfig.from_pretrained(self.text_encoder_name)

    @staticmethod
    def _resolve_llm_tokenizer_source():
        """Resolve the tokenizer used to decode LLaVA/Vicuna token ids."""
        candidates = []

        for env_name in ("LLM_TOKENIZER_PATH", "MODEL_PATH"):
            candidate = os.getenv(env_name)
            if candidate:
                candidates.append(candidate)

        for candidate in candidates:
            if not candidate or not os.path.isdir(candidate):
                continue

            has_tokenizer_files = (
                os.path.exists(os.path.join(candidate, "tokenizer.model")) or
                os.path.exists(os.path.join(candidate, "tokenizer.json")) or
                os.path.exists(os.path.join(candidate, "tokenizer_config.json"))
            )
            if has_tokenizer_files:
                return candidate

        raise FileNotFoundError(
            "Unable to resolve the LLM tokenizer path. "
            "Set LLM_TOKENIZER_PATH or MODEL_PATH to a local LLaVA/Vicuna tokenizer directory."
        )

    def load_model(self):
        self.text_processor = CLIPTokenizer.from_pretrained(self.text_encoder_name)
        self.text_encoder = CLIPTextModelWithProjection.from_pretrained(self.text_encoder_name)
        self.text_encoder.requires_grad_(False)

        self.is_loaded = True

    def feature_select(self, text_forward_outs):
        text_features = text_forward_outs.hidden_states[self.select_layer]
        if self.select_feature == 'patch':
            text_features = text_features[:, 1:]
        elif self.select_feature == 'cls_patch':
            text_features = text_features
        else:
            raise ValueError(f'Unexpected select feature: {self.select_feature}')
        return text_features

    @classmethod
    def extract_user_query(cls, decoded_prompt):
        text = decoded_prompt.strip()
        if not text:
            raise ValueError("cannot extract a query from an empty decoded prompt")

        # LLaVA places the image token immediately before a newline and the user query.
        if '\n' in text:
            query = text.split('\n', 1)[1].strip()
        else:
            query = text
            for marker in cls.USER_MARKERS:
                if marker in query:
                    query = query.rsplit(marker, 1)[1].strip()
                    break

        for marker in cls.ASSISTANT_MARKERS:
            if marker in query:
                query = query.rsplit(marker, 1)[0].strip()

        if not query:
            logger.warning("user query extraction was empty; using the decoded prompt")
            return text
        return query

    @torch.no_grad()
    def forward(self, input_ids_noim):
        input_text = self.tokenzier_llama.decode(
            input_ids_noim,
            skip_special_tokens=True,
        )
        input_text_ = self.extract_user_query(input_text)

        input_ids = self.text_processor(input_text_,
                                        max_length=77,  # Standard CLIP max length
                                        truncation=True,
                                        padding="max_length",
                                        return_tensors="pt")

        # Tokenize for CLIP text encoder
        attention_mask = input_ids['attention_mask'].data
        attention_mask = attention_mask.bool()

        text_forward_out = self.text_encoder(input_ids["input_ids"].to(device=self.device))

        text_forward_out = text_forward_out['last_hidden_state']
        
        # Extract token-level text features
        text_token_features = text_forward_out  # [B, seq_len, hidden_dim]
        # Project into CLIP embedding space
        text_token_features_projected = self.text_encoder.text_projection(text_token_features)
        
        # Extract global feature from the [EOS] token
        eos_indices = attention_mask.sum(dim=1) - 1  # Index of the last valid token per sequence
        text_features = text_forward_out[torch.arange(text_forward_out.size(0)), eos_indices]
        text_features = self.text_encoder.text_projection(text_features)
        
        # Always return (global_features, token_features, input_text)
        return (text_features, text_token_features_projected, input_text_)

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.text_encoder.dtype

    @property
    def device(self):
        return self.text_encoder.device

    @property
    def config(self):
        if self.is_loaded:
            return self.text_encoder.config
        else:
            return self.cfg_only

    @property
    def hidden_size(self):
        return self.config.hidden_size


class CLIPVisionTower(nn.Module):
    def __init__(self, vision_tower, args, delay_load=False):
        super().__init__()

        self.is_loaded = False
        self.args = args  # Store args for load_model

        self.vision_tower_name = vision_tower
        self.select_layer = args.mm_vision_select_layer  # default: -2
        self.select_feature = getattr(args, 'mm_vision_select_feature', 'patch')
        self.total_tokens = 0
        
        # Active padding mask
        self._current_padding_mask = None

        # Configuration & strategy manager
        self.ablation_manager = None
        self._initialize_ablation_manager()
        
        # Unified token manager
        self.token_manager = None
        self._initialize_token_manager()
        
        # Helper modules
        self.attention_hook_manager = AttentionHookManager()
        self.clustering_helper = TokenClusteringHelper()
        self.cross_modal_scorer = None  # Initialized during load_model
        
        

        if not delay_load:
            self.load_model()
        else:
            self.cfg_only = CLIPVisionConfig.from_pretrained(self.vision_tower_name)
            
    def load_model(self):
        self.image_processor = CLIPImageProcessor.from_pretrained(self.vision_tower_name)
        self.vision_tower = CLIPVisionModel.from_pretrained(self.vision_tower_name)
        self.vision_tower_with_project = CLIPVisionModelWithProjection.from_pretrained(self.vision_tower_name)
        self.vision_tower.requires_grad_(False)
        self.vision_tower_with_project.requires_grad_(False)
        
        # Initialize cross-modal scorer
        self.cross_modal_scorer = CrossModalScorer(self.vision_tower_with_project)

        self.is_loaded = True
        
        # Log padding mask configuration once on load
        if self.ablation_manager:
            logger.debug("[CLIPVisionTower] Config: %s", self.ablation_manager.get_config())
            logger.debug("[CLIPVisionTower] Padding mask enabled: %s", self.ablation_manager.is_padding_mask_enabled())
            if self.ablation_manager.is_padding_mask_enabled():
                logger.debug("[CLIPVisionTower] Padding mask filtering enabled for similarity computation")
        
        # Padding filter debug prints removed

    def _get_max_compression_ratio(self) -> float:
        if self.ablation_manager and self.ablation_manager.is_enabled():
            return self.ablation_manager.config.get('max_compression_ratio', 1.0)
        return 1.0

    def _initialize_ablation_manager(self):
        """Initialize configuration and strategy manager."""
        try:
            # Import ablation manager
            import sys
            import os
            current_dir = os.path.dirname(os.path.abspath(__file__))
            # Resolve repository root from current file
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
            ablation_path = os.path.join(project_root, 'ablation_experiments')
            
            if ablation_path not in sys.path:
                sys.path.insert(0, ablation_path)
            
            from core.ablation_manager import AblationManager
            self.ablation_manager = AblationManager.get_instance()
            logger.debug("Evaluation manager initialized: %s", self.ablation_manager.get_experiment_name())
            # Initialize head-level hook manager
            self._initialize_head_hook_manager()


            # Start token statistics collector
            from core.token_statistics import start_token_statistics
            if self.ablation_manager.is_enabled():
                experiment_name = self.ablation_manager.get_experiment_name()
                start_token_statistics(experiment_name)
                logger.debug("Token statistics collector started: %s", experiment_name)
            else:
                # Baseline mode statistics collector
                start_token_statistics("baseline")
                logger.debug("Token statistics collector started (baseline)")
            
        except ImportError as e:
            # Fall back to baseline statistics if import fails
            logger.warning("Failed to import ablation_experiments; falling back to default behavior: %s", e)
            self.ablation_manager = None
            self._try_start_baseline_statistics()
        except Exception as e:
            logger.warning("Failed to initialize ablation manager: %s", e)
            self.ablation_manager = None
            self._try_start_baseline_statistics()
    
    def _try_start_baseline_statistics(self):
        """Start baseline token statistics collector when manager is unavailable."""
        try:
            import sys
            import os
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
            ablation_path = os.path.join(project_root, 'ablation_experiments')
            
            if ablation_path not in sys.path:
                sys.path.insert(0, ablation_path)
            
            from core.token_statistics import start_token_statistics
            start_token_statistics("baseline")
            logger.debug("Baseline token statistics collector started")
            
        except Exception as e:
            logger.warning("Failed to start baseline token statistics collector: %s", e)
            # Non-fatal; continue inference

    def _get_selection_config(self):
        if self.ablation_manager:
            return self.ablation_manager.config.get('selection', {})
        return {}

    def _get_selection_params(self):
        config = self._get_selection_config()
        return config.get('params', {}) if isinstance(config, dict) else {}

    def _resolve_selection_layers(self, total_layers, default_idx, selection_strategy=None):
        requested = []

        params = self._get_selection_params()
        layers_cfg = params.get('layers')
        if layers_cfg is not None:
            try:
                requested.extend(safe_parse_layer_selection(layers_cfg, total_layers=total_layers, fallback=1))
            except Exception:
                pass

        if selection_strategy and hasattr(selection_strategy, 'get_required_layers'):
            try:
                req = selection_strategy.get_required_layers(total_layers=total_layers)
            except TypeError:
                req = selection_strategy.get_required_layers()
            if req:
                requested.extend(req)

        if not requested:
            return [default_idx]

        normalized = []
        for idx in requested:
            if idx < 0:
                idx = total_layers + idx
            if 0 <= idx < total_layers:
                normalized.append(idx)
        return sorted(set(normalized)) if normalized else [default_idx]

    def _calculate_cls_attention_from_projections(self, desired_q, desired_k):
        if desired_q is None or desired_k is None:
            return None
        attn = (desired_q @ desired_k.transpose(-2, -1)) * (desired_q.shape[-1] ** -0.5)
        attn = F.softmax(attn, dim=-1)
        return attn[:, 0, 1:]

    def _compute_cls_attn_layers(self, hook_outputs):
        cls_attn_layers = {}
        layer_output_dict = hook_outputs.get('layers', {}) or {}

        for layer_idx, tensors in layer_output_dict.items():
            desired_q = tensors.get('desired_q')
            desired_k = tensors.get('desired_k')
            cls_scores = self._calculate_cls_attention_from_projections(desired_q, desired_k)
            if cls_scores is not None:
                cls_attn_layers[layer_idx] = cls_scores

        cls_attn_primary = None
        primary_idx = hook_outputs.get('primary_layer_idx')

        if primary_idx is not None and primary_idx in cls_attn_layers:
            cls_attn_primary = cls_attn_layers[primary_idx]
        elif 'desired_q' in hook_outputs and 'desired_k' in hook_outputs:
            cls_attn_primary = self._calculate_cls_attention_from_projections(
                hook_outputs.get('desired_q'), hook_outputs.get('desired_k'))
        elif cls_attn_layers:
            # fallback to any available layer
            cls_attn_primary = next(iter(cls_attn_layers.values()))

        return cls_attn_primary, cls_attn_layers

    def _aggregate_cls_layers(self, tensors, mode, weights=None):
        if not tensors:
            return None
        if len(tensors) == 1:
            return tensors[0]

        stacked = torch.stack(tensors, dim=0)
        if mode == 'sum':
            return stacked.sum(dim=0)
        if mode == 'max':
            return stacked.max(dim=0).values
        if mode == 'weighted_sum':
            if weights and len(weights) == stacked.shape[0]:
                weight_tensor = torch.tensor(weights, device=stacked.device, dtype=stacked.dtype)
            else:
                weight_tensor = torch.linspace(0.5, 1.0, steps=stacked.shape[0],
                                               device=stacked.device, dtype=stacked.dtype)
            weight_tensor = weight_tensor / weight_tensor.sum()
            return (stacked * weight_tensor.view(-1, 1, 1)).sum(dim=0)
        return stacked.mean(dim=0)

    def _maybe_apply_multilayer_scoring(self, base_cls_attn, cls_attn_layers, total_layers):
        selection_cfg = self._get_selection_config()
        selection_method = selection_cfg.get('method', 'original') if isinstance(selection_cfg, dict) else 'original'
        params = self._get_selection_params()
        layers_cfg = params.get('layers')
        if not layers_cfg or not cls_attn_layers:
            return base_cls_attn

        layer_indices = safe_parse_layer_selection(layers_cfg, total_layers=total_layers, fallback=1)
        tensors = [cls_attn_layers[idx] for idx in layer_indices if idx in cls_attn_layers]
        if not tensors:
            return base_cls_attn

        aggregation = params.get('aggregation', 'mean')
        weights = params.get('weights')
        aggregated = self._aggregate_cls_layers(tensors, aggregation, weights)
        if aggregated is None:
            return base_cls_attn

        # Let multi-layer strategies consume cls_attn_layers directly
        if selection_method == 'multi_layer_cls':
            return base_cls_attn if base_cls_attn is not None else aggregated

        # Other strategies use aggregated scores
        return aggregated
    
    def _initialize_token_manager(self):
        """Initialize UnifiedTokenManager."""
        try:
            from core.token_manager import UnifiedTokenManager, TokenConfig, TokenPosition
            
            # Read include_cls from config
            include_cls = False
            if self.ablation_manager and self.ablation_manager.is_enabled():
                config = self.ablation_manager.config
                selection_config = config.get('selection', {})
                params = selection_config.get('params', {})
                include_cls = params.get('include_cls', False)
                logger.debug("Loaded include_cls=%s from selection config", include_cls)
            
            # CLS token is at index 0 in CLIP
            cls_position = TokenPosition.FIRST
            
            # Expected patch count (24x24 for ViT-L/14-336)
            expected_patches = (self.cfg_only.image_size // self.cfg_only.patch_size) ** 2 if hasattr(self, 'cfg_only') else 576
            
            token_config = TokenConfig(
                include_cls=include_cls,
                cls_position=cls_position,
                expected_patches=expected_patches,
                hidden_dim=self.cfg_only.hidden_size if hasattr(self, 'cfg_only') else 1024
            )
            
            self.token_manager = UnifiedTokenManager(token_config)
            logger.debug("Token manager initialized (include_cls=%s, expected_patches=%s)", include_cls, expected_patches)
            
        except Exception as e:
            logger.warning("Failed to initialize token manager: %s", e)
            self.token_manager = None
    
    def _initialize_head_hook_manager(self):
        """Initialize HeadLevelHookManager when required by similarity strategy."""
        try:
            from .clip_encoder_modules import HeadLevelHookManager

            decision = "skipped (baseline)"
            if self.ablation_manager and self.ablation_manager.is_enabled():
                similarity_config = self.ablation_manager.config.get('similarity', {})
                method = similarity_config.get('method')
                if method == 'head_level_attention':
                    self.head_hook_manager = HeadLevelHookManager()
                    self.head_level_outputs = []

                    decision = "created"
                else:
                    self.head_hook_manager = None
                    decision = "skipped (method does not require head hooks)"
            else:
                self.head_hook_manager = None
                          
        except Exception as e:
            self.head_hook_manager = None

    def feature_select(self, image_forward_outs):
        image_features = image_forward_outs.hidden_states[self.select_layer]  # penultimate layer output
        if self.select_feature == 'patch':
            image_features = image_features[:, 1:]
        elif self.select_feature == 'cls_patch':
            image_features = image_features
        else:
            raise ValueError(f'Unexpected select feature: {self.select_feature}')
        return image_features

    
    def get_score_by_text(self, images, text_feature):
        """Compute cross-modal similarity using CrossModalScorer."""

        if self.cross_modal_scorer is None:
            raise ValueError("Cross-modal scorer not initialized. Make sure model is loaded.")
        
        if hasattr(self, 'head_hook_manager') and self.head_hook_manager is not None:

            # Clear previous hook outputs
            self.head_hook_manager.clear()
            
            # Resolve layers to hook from active similarity strategy
            # Register head hooks before vision forward
            try:
                selected_layers = self.ablation_manager.similarity_strategy.get_selected_layers()
                self.head_hook_manager.register_head_hooks(self.vision_tower_with_project, selected_layers, self)
            except Exception as e:
                logger.error(f"Failed to register head hooks in get_score_by_text: {e}")
        # Retrieve padding mask
        padding_mask = None
        if self.ablation_manager and self.ablation_manager.is_padding_mask_enabled():
            # Prefer real padding mask from preprocessing
            padding_mask = self.get_current_padding_mask()
            if padding_mask is None:
                # Fallback returns None
                padding_mask = self._detect_padding_from_images(images)
        
        should_pass_vision_tower = getattr(self, 'head_hook_manager', None) is not None
        # Compute similarity and always restore head-level patches
        try:
            return self.cross_modal_scorer.compute_similarity(
                images, text_feature, self.device, self.dtype,
                padding_mask=padding_mask,
                vision_tower=self if should_pass_vision_tower else None,
            )
        finally:
            if hasattr(self, "head_hook_manager") and self.head_hook_manager is not None:
                self.head_hook_manager.clear()
                strategy = getattr(self.ablation_manager, "similarity_strategy", None)
                if strategy is not None and hasattr(strategy, "head_outputs"):
                    strategy.head_outputs = None
                    strategy.vision_model = None
    
    def _detect_padding_from_images(self, images):
        """Deprecated placeholder; real padding masks come from image preprocessing."""
        # No fallback mask
        return None
    
    def set_padding_mask(self, padding_mask):
        """Set active padding mask."""
        self._current_padding_mask = padding_mask
        # if self.ablation_manager and self.ablation_manager.is_padding_mask_enabled():
    
    def clear_padding_mask(self):
        """Clear active padding mask."""
        self._current_padding_mask = None
    
    def get_current_padding_mask(self):
        """Return active padding mask."""
        return self._current_padding_mask






    def token_recycling_with_text_in_vision_and_clustering(self, images, text_score, reduction_ratio=0.05):
        
        # === Token statistics: start timer ===
        token_collector = None
        try:
            from core.token_statistics import get_current_token_collector
            token_collector = get_current_token_collector()
            if token_collector:
                token_collector.start_timing()
                # Record selection timing when configured
                if self.ablation_manager and self.ablation_manager.is_enabled():
                    token_collector.start_selection_timing()
        except:
            pass  # Non-fatal if statistics module is unavailable

        ablation_enabled = bool(self.ablation_manager and self.ablation_manager.is_enabled())

        profiler = None
        profile_section = noop_profiler_section
        profiling_config = self.ablation_manager.config.get('profiling', {}) if ablation_enabled else {}
        try:
            profiler = create_performance_profiler(profiling_config, device=self.device)
            if profiler:
                profile_section = profiler.section
        except Exception as profiler_exc:
            logger.warning(f"Failed to initialize performance profiler: {profiler_exc}")
            profiler = None
        
        # Register projection hooks via AttentionHookManager
        encoder_layers = self.vision_tower.vision_model.encoder.layers
        total_encoder_layers = len(encoder_layers)

        default_layer_idx = total_encoder_layers - 1
        selection_strategy = getattr(self.ablation_manager, 'selection_strategy', None) if self.ablation_manager else None
        layers_to_use = self._resolve_selection_layers(total_encoder_layers, default_layer_idx, selection_strategy)

        layers_with_modules = []
        for idx in layers_to_use:
            normalized_idx = idx
            if normalized_idx < 0:
                normalized_idx = total_encoder_layers + normalized_idx
            if normalized_idx < 0 or normalized_idx >= total_encoder_layers:
                logger.warning(f"Selection layer index {idx} out of range (0~{total_encoder_layers - 1}); ignoring.")
                continue
            layers_with_modules.append((normalized_idx, encoder_layers[normalized_idx]))

        if not layers_with_modules:
            layers_with_modules = [(default_layer_idx, encoder_layers[default_layer_idx])]

        primary_layer_idx = layers_with_modules[-1][0]
        hooked_layer_indices = [item[0] for item in layers_with_modules]
        self.attention_hook_manager.register_layers(layers_with_modules, primary_layer_idx=primary_layer_idx)
        similarity = text_score[0]
        input_text = text_score[1]

        with profile_section("vision.forward_pass", {
            'selected_layers': hooked_layer_indices,
            'select_feature': self.select_feature,
        }):
            image_forward_outs = self.attention_hook_manager.run_forward(
                lambda: self.vision_tower(
                    images.to(device=self.device, dtype=self.dtype),
                    output_hidden_states=True,
                )
            )
            cls_token_last_layer = image_forward_outs.hidden_states[self.select_layer][:, 0:1]
            image_features = self.feature_select(image_forward_outs).to(images.dtype)
        B, N, C = image_features.shape

        # === Token manager: register initial stage ===
        if self.token_manager:
            # Check whether CLS token is present
            has_cls = (self.select_feature == 'cls_patch')
            self.token_manager.register_stage(
                'initial', 
                image_features, 
                has_cls=has_cls,
                cls_token=cls_token_last_layer if not has_cls else None
            )

        # === Token statistics: record original token count ===
        if token_collector:
            token_collector.record_original_tokens(N)


        attention_metadata = {
            'primary_layer': primary_layer_idx if primary_layer_idx is not None else -1,
            'tokens': int(N),
        }

        with profile_section("vision.attention_scores", attention_metadata):
            hook_outputs = self.attention_hook_manager.get_outputs()
            primary_layer_idx = hook_outputs.get('primary_layer_idx', primary_layer_idx)
            desired_layer_k = hook_outputs.get("desired_k")
            desired_layer_q = hook_outputs.get("desired_q")
            self.attention_hook_manager.clear()

            cls_attn_primary, cls_attn_layers = self._compute_cls_attn_layers(hook_outputs)
            if cls_attn_primary is None:
                raise RuntimeError("Unable to compute CLS attention weights: K/Q hook outputs missing.")

            cls_attn = self._maybe_apply_multilayer_scoring(cls_attn_primary, cls_attn_layers, total_encoder_layers)
            if cls_attn is None:
                cls_attn = cls_attn_primary
        
        
        # === Token statistics: start vision selection timer ===
        if token_collector:
            token_collector.start_vision_selection_timing()
            
        selection_method_name = 'lof_derivative'
        if ablation_enabled:
            selection_method_name = self.ablation_manager.config.get('selection', {}).get('method', 'unknown')

        selection_metadata = {
            'method': selection_method_name,
            'ablation_enabled': ablation_enabled,
        }

        with profile_section("vision.selection_strategy", selection_metadata):
            if ablation_enabled:
                # Read include_cls flag
                include_cls = self.ablation_manager.config.get('selection', {}).get('params', {}).get('include_cls', False)

                leverage_scores = None

                index_by_vision, reduction_ratio_vision = self.ablation_manager.apply_selection(
                    cls_attn, leverage_scores,
                    image_features=image_features,
                    desired_layer_k=desired_layer_k,
                    similarity=similarity,
                    token_manager=self.token_manager,
                    current_stage='selection',
                    cls_attn_layers=cls_attn_layers,
                    available_layers=hooked_layer_indices,
                    total_layers=total_encoder_layers
                )

                if index_by_vision is None:
                    selection_metadata['method'] = 'lof_derivative'
                    reduction_ratio_vision = find_max_derivative_position(cls_attn, k=20)
                    _, index_by_vision = torch.topk(cls_attn, int(cls_attn.shape[-1] * reduction_ratio_vision), dim=1, largest=True)
            else:
                reduction_ratio_vision = find_max_derivative_position(cls_attn, k=20)
                _, index_by_vision = torch.topk(cls_attn, int(cls_attn.shape[-1] * reduction_ratio_vision), dim=1, largest=True)


        # === Token statistics: record vision selection ===
        if token_collector:
            token_collector.end_vision_selection_timing()  # Stop vision selection timer
            vision_method = selection_metadata.get('method', 'unknown')
            token_collector.record_vision_selection(index_by_vision, vision_method)

        # === Token statistics: start text selection timer ===
        if token_collector:
            token_collector.start_text_selection_timing()
            
        with profile_section("text.selection_preprocess", {
            'ablation_enabled': ablation_enabled,
        }):
            if len(similarity.shape) == 3:
                similarity = similarity[:, 0, :]
            elif len(similarity.shape) != 2:
                logger.warning("Unexpected similarity tensor shape: %s", similarity.shape)

            min_t, ___ = torch.min(similarity, dim=-1)
            valid_mask = index_by_vision < similarity.shape[-1]
            if not torch.all(valid_mask):
                logger.warning("Some indices exceed similarity bounds: shape=%s, max_index=%s", similarity.shape, index_by_vision.max())
            for batch_idx in range(similarity.shape[0]):
                valid_indices = index_by_vision[batch_idx, valid_mask[batch_idx]]
                if valid_indices.numel() > 0:
                    similarity[batch_idx, valid_indices] = min_t[batch_idx]

            lof_k = 20
            if ablation_enabled:
                lof_k = self.ablation_manager.config.get('similarity', {}).get('params', {}).get('lof_k', 20)

            reduction_ratio_text = find_max_derivative_position(similarity, k=lof_k)

            threshold_multiplier = 1.0
            if self.ablation_manager:
                threshold_multiplier = self.ablation_manager.get_threshold_multiplier()

            max_compression_ratio = self._get_max_compression_ratio()
            max_total_tokens = int(N * max_compression_ratio)

            planned_text_tokens = int((similarity.shape[-1] - index_by_vision.shape[-1]) * reduction_ratio_text * threshold_multiplier)
            max_text_tokens = max(0, max_total_tokens - index_by_vision.shape[-1] - 1)
            actual_text_tokens = min(planned_text_tokens, max_text_tokens)

        with profile_section("text.selection_topk", {
            'k': int(actual_text_tokens),
        }):
            _, index_by_text = torch.topk(similarity, actual_text_tokens, dim=1, largest=True)
        

        # === Token statistics: record text selection ===
        if token_collector:
            token_collector.end_text_selection_timing()  # Stop text selection timer
            token_collector.record_text_selection(index_by_text, "similarity_topk")

        # === Token index management ===
        # Read include_cls for final stage
        include_cls = False
        if self.ablation_manager and self.ablation_manager.is_enabled():
            include_cls = self.ablation_manager.config.get('selection', {}).get('params', {}).get('include_cls', False)
        
        with profile_section("clustering.prepare_kept_tokens", {
            'vision_tokens': int(index_by_vision.shape[-1]),
            'text_tokens': int(index_by_text.shape[-1]),
        }):
            index_all = torch.cat((index_by_vision, index_by_text), dim=-1)
            index_all_s, __ = torch.sort(index_all, dim=-1)

            if index_all_s.dim() == 1:
                index_all_s = index_all_s.unsqueeze(0)

            index = index_all_s.unsqueeze(-1).expand(-1, -1, C)
            image_features_all = torch.gather(image_features, dim=1, index=index)
        
        # Token manager: register post-selection stage
        if self.token_manager:
            self.token_manager.register_stage(
                'after_selection',
                image_features_all,
                has_cls=False,  # Selected tokens are patch tokens
                indices=index_all_s
            )

        with profile_section("clustering.remaining_tokens_setup", {
            'total_tokens': int(N),
        }):
            index_other = complement_idx(index_all_s, N)
            sim = torch.gather(similarity, dim=1, index=index_other.squeeze(1))
            cls_attn = torch.gather(cls_attn, dim=1, index=index_other.squeeze(1))
            reduction_ratio = find_max_derivative_position(cls_attn)

        with profile_section("clustering.rate_control", {
            'selected_tokens': int(image_features_all.shape[1]),
        }):
            num_already_selected = image_features_all.shape[1]
            max_compression_ratio = self._get_max_compression_ratio()

            planned_clustering_tokens = int(N * reduction_ratio)
            max_total_tokens = int(N * max_compression_ratio)
            max_clustering_tokens = max(0, max_total_tokens - num_already_selected - 1)
            actual_clustering_tokens = min(planned_clustering_tokens, max_clustering_tokens)
        
        
        if actual_clustering_tokens < planned_clustering_tokens:
            # Debug only
            pass

        with profile_section("clustering.topk_candidates", {
            'planned_tokens': int(planned_clustering_tokens),
            'actual_tokens': int(actual_clustering_tokens),
        }):
            if actual_clustering_tokens > 0:
                _, idx = torch.topk(cls_attn, actual_clustering_tokens, dim=1, largest=True)
            else:
                idx = torch.empty((cls_attn.shape[0], 0), dtype=torch.long, device=cls_attn.device)

        cluster_center_indices = torch.gather(index_other, dim=1, index=idx)
        
        index_ = idx.unsqueeze(-1).expand(-1, -1, C)

        clustering_prep_metadata = {
            'actual_clustering_tokens': int(actual_clustering_tokens),
        }

        with profile_section("clustering.prepare_tensors", clustering_prep_metadata):
            image_features = torch.gather(image_features, dim=1, index=index_other.unsqueeze(-1).expand(-1, -1, C))

            if actual_clustering_tokens == 0:
                image_features = torch.empty((image_features_all.shape[0], 0, image_features_all.shape[2]),
                                            dtype=image_features_all.dtype,
                                            device=image_features_all.device)
                updated_x_others = image_features
            else:
                B, N, C = image_features.shape
                clustering_prep_metadata['candidates'] = int(N)

                image_text_score = torch.gather(similarity, dim=1, index=index_other)
                image_text_score = 50 * image_text_score

                Key_wo_cls = desired_layer_k[:, 1:]

                x_others = torch.gather(image_features, dim=1, index=index_)
                x_others_attn = torch.gather(cls_attn, dim=1, index=idx)
                x_other_text_score = torch.gather(image_text_score, dim=1, index=idx)
                Key_others = torch.gather(Key_wo_cls, dim=1, index=index_)

                compl = complement_idx(idx, N)
                non_topk = torch.gather(image_features, dim=1,
                                        index=compl.unsqueeze(-1).expand(-1, -1, C))
                non_topk_Key = torch.gather(Key_wo_cls, dim=1, index=compl.unsqueeze(-1).expand(-1, -1, C))
                non_topk_attn = torch.gather(cls_attn, dim=1, index=compl)
                non_topk_text_score = torch.gather(image_text_score, dim=1, index=compl)

        clustering_method = "none"
        if actual_clustering_tokens > 0:
            clustering_method = "unknown"
            clustering_metadata = {
                'method': self.ablation_manager.config.get('clustering', {}).get('method', 'unknown') if ablation_enabled else 'original',
                'actual_tokens': int(actual_clustering_tokens),
            }

            with profile_section("clustering.strategy", clustering_metadata):
                if ablation_enabled:
                    clustering_method = clustering_metadata['method']

                    if token_collector:
                        token_collector.end_selection_timing()
                        token_collector.start_clustering_timing()

                    updated_x_others = self.ablation_manager.apply_clustering(
                        x_others, Key_others,
                        non_topk=non_topk,
                        non_topk_keys=non_topk_Key,
                        tokens_attn=x_others_attn,
                        non_topk_attn=non_topk_attn,
                        tokens_text_score=x_other_text_score,
                        non_topk_text_score=non_topk_text_score
                    )

                    if updated_x_others is None:
                        clustering_method = "original"
                        clustering_metadata['method'] = "original"
                        updated_x_others = self._original_clustering(
                            x_others, Key_others, non_topk, non_topk_Key,
                            x_others_attn, non_topk_attn, x_other_text_score, non_topk_text_score
                        )
                else:
                    clustering_method = "original"
                    updated_x_others = self._original_clustering(
                        x_others, Key_others, non_topk, non_topk_Key,
                        x_others_attn, non_topk_attn, x_other_text_score, non_topk_text_score
                    )

        # === Token statistics: finalize clustering stage ===
        if actual_clustering_tokens == 0:
            # Close timers even when clustering is skipped
            if token_collector:
                token_collector.end_selection_timing()
                token_collector.start_clustering_timing()
                token_collector.end_clustering_timing()
                clustering_method = "none"  # Clustering skipped
        
        image_features = updated_x_others
        

        # === Token statistics: record clustering ===
        if token_collector:
            if actual_clustering_tokens > 0:
                token_collector.end_clustering_timing()
            token_collector.record_clustering(image_features, clustering_method)

        if image_features.shape[1] > 0:
            image_features = torch.cat((image_features_all, image_features), dim=1)
        else:
            image_features = image_features_all
            

        # === Token manager: register final stage ===
        if self.token_manager:
            # Check whether final output should include CLS token
            final_has_cls = False
            if include_cls and self.select_feature == 'patch':
                # Prepend CLS token if required by config
                cls_token = self.token_manager._find_cls_token()
                if cls_token is not None:
                    image_features = self.token_manager._add_cls_token(image_features, cls_token)
                    final_has_cls = True
                    
            self.token_manager.register_stage(
                'final',
                image_features,
                has_cls=final_has_cls
            )

        # === Token statistics: record profiler metrics ===
        if token_collector and profiler:
            token_collector.record_detailed_metrics(profiler.as_serializable())

        # === Token statistics: record final tokens and stop timer ===
        if token_collector:
            token_collector.record_final_tokens(image_features)
            token_collector.end_timing()

        return image_features

    def _original_clustering(self, x_others, Key_others, non_topk, non_topk_Key,
                           x_others_attn, non_topk_attn, x_other_text_score, non_topk_text_score):
        """Default token clustering via TokenClusteringHelper."""
        return self.clustering_helper.original_clustering(
            x_others, Key_others, non_topk, non_topk_Key,
            x_others_attn, non_topk_attn, x_other_text_score, non_topk_text_score,
            cluster_size=32
        )

    @torch.no_grad()
    def forward(self, images, text_features):
        if type(images) is list:
            image_features = []
            for image in images:
                image_forward_out = self.vision_tower(image.to(device=self.device, dtype=self.dtype).unsqueeze(0), output_hidden_states=True)
                image_feature = self.feature_select(image_forward_out).to(image.dtype)
                image_features.append(image_feature)
            return image_features
        else:
            text_score = self.get_score_by_text(images, text_features)
            return self.token_recycling_with_text_in_vision_and_clustering(
                images, text_score, reduction_ratio=0.05
            )

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.vision_tower.dtype

    @property
    def device(self):
        return self.vision_tower.device

    @property
    def config(self):
        if self.is_loaded:
            return self.vision_tower.config
        else:
            return self.cfg_only

    @property
    def hidden_size(self):
        return self.config.hidden_size

    @property
    def num_patches(self):
        return (self.config.image_size // self.config.patch_size) ** 2

"""
Module classes for CLIP encoder.

This module contains helper classes used by the CLIP encoder,
including attention hook management, clustering algorithms, and cross-modal scoring.
"""

import torch
import torch.nn.functional as F
import logging

logger = logging.getLogger(__name__)

class AttentionHookManager:
    """
    Manager for attention hooks in transformer layers.
    
    This class manages the registration and removal of PyTorch hooks
    to capture intermediate outputs from attention layers.
    """
    
    def __init__(self):
        self.outputs = {}
        self.handles = []
        self.primary_layer_idx = None

    def _make_proj_hook(self, layer_idx, proj_name):
        """Create a hook function for a specific projection and layer."""

        def hook(module, input, output):
            # Initialize output storage
            if 'layers' not in self.outputs:
                self.outputs['layers'] = {}

            if layer_idx is not None:
                layer_dict = self.outputs['layers'].setdefault(layer_idx, {})
                layer_dict[f'desired_{proj_name}'] = output
            else:
                # Backward compatibility for single-layer hooks
                self.outputs[f'desired_{proj_name}'] = output

            # Update primary layer projection
            if layer_idx is None or layer_idx == self.primary_layer_idx:
                self.outputs[f'desired_{proj_name}'] = output

        return hook

    def register_hooks(self, layer, layer_idx: int = None):
        """
        Register hooks on the attention layer.
        
        Args:
            layer: The transformer layer to hook into
        """
        self.register_layers([(layer_idx, layer)])

    def register_kqv_hooks(self, layer, layer_idx: int = None):
        """Register hooks for K, Q, and V projections."""
        self.register_layers([(layer_idx, layer)], include_v=True)

    def register_layers(self, layers, primary_layer_idx: int = None, include_v: bool = False):
        """
        Register hooks on multiple layers.

        Args:
            layers: list of (layer_idx, layer_module) tuples
            primary_layer_idx: layer to be treated as default for legacy access
            include_v: whether to capture V projection
        """
        self.clear()

        if not layers:
            return

        processed_layers = []
        for item in layers:
            if isinstance(item, tuple):
                idx, layer_module = item
            else:
                idx, layer_module = None, item

            if layer_module is None or not hasattr(layer_module, 'self_attn'):
                logger.warning("AttentionHookManager: invalid layer module provided, skipping")
                continue

            hook_k = self._make_proj_hook(idx, 'k')
            hook_q = self._make_proj_hook(idx, 'q')
            handle_k = layer_module.self_attn.k_proj.register_forward_hook(hook_k)
            handle_q = layer_module.self_attn.q_proj.register_forward_hook(hook_q)

            self.handles.extend([handle_k, handle_q])

            if include_v:
                hook_v = self._make_proj_hook(idx, 'v')
                handle_v = layer_module.self_attn.v_proj.register_forward_hook(hook_v)
                self.handles.append(handle_v)

            processed_layers.append(idx)

        if not processed_layers:
            return

        if primary_layer_idx is None:
            # Default to the last valid layer as primary
            primary_layer_idx = processed_layers[-1]

        self.primary_layer_idx = primary_layer_idx
        self.outputs['primary_layer_idx'] = primary_layer_idx
        self.outputs['layer_indices'] = [idx for idx in processed_layers if idx is not None]

    def get_outputs(self):
        """Get captured outputs."""
        return self.outputs

    def remove_hooks(self):
        """Remove registered hooks while retaining captured outputs."""
        for handle in self.handles:
            try:
                handle.remove()
            except Exception:
                logger.debug("AttentionHookManager: failed to remove hook", exc_info=True)
        self.handles = []

    def run_forward(self, forward_fn):
        """Run one forward pass and always remove projection hooks."""
        try:
            return forward_fn()
        finally:
            self.remove_hooks()

    def clear(self):
        """Remove all hooks and clear outputs."""
        self.remove_hooks()
        self.outputs = {}
        self.primary_layer_idx = None
    
    def __del__(self):
        """Cleanup hooks when object is destroyed."""
        self.clear()

import torch
import torch.nn.functional as F
from transformers.models.clip.modeling_clip import CLIPAttention
from typing import List, Tuple, Dict
import logging

logger = logging.getLogger(__name__)

class HeadLevelHookManager:
    """
    Head-level attention hook manager.
    
    Captures per-head attention outputs and stores them in both
    the manager and the caller instance:
    1. self.head_outputs (for direct access)
    2. caller_instance.head_level_outputs (for vision tower access)
    """

    def __init__(self):
        self.head_outputs: Dict[int, torch.Tensor] = {}
        self._patched_modules: List[Tuple[torch.nn.Module, callable]] = []
        self._is_hooked = False
        self.vision_tower_instance = None # Reference to the hooked vision model
        self.caller_instance = None

    def _create_patched_forward(self, layer_idx: int):
        """
        Create a patched forward method for the specified encoder layer.
        """
        def patched_forward(module_self, *args, **kwargs):
            hidden_states = args[0] if args else kwargs.get('hidden_states')
            output_attentions = args[3] if len(args) > 3 else kwargs.get('output_attentions', False)

            if hidden_states is None:
                logger.error(f"Could not find 'hidden_states' in args or kwargs for layer {layer_idx}.")
                original_forward = next(orig_f for mod, orig_f in self._patched_modules if mod is module_self)
                return original_forward(*args, **kwargs)
            
            # Standard attention forward computation
            bsz, q_len, embed_dim = hidden_states.size()
            q_states = module_self.q_proj(hidden_states) * module_self.scale
            k_states = module_self.k_proj(hidden_states)
            v_states = module_self.v_proj(hidden_states)
            q_states = q_states.view(bsz, q_len, module_self.num_heads, module_self.head_dim).transpose(1, 2)
            k_states = k_states.view(bsz, q_len, module_self.num_heads, module_self.head_dim).transpose(1, 2)
            v_states = v_states.view(bsz, q_len, module_self.num_heads, module_self.head_dim).transpose(1, 2)
            proj_shape = (bsz * module_self.num_heads, -1, module_self.head_dim)
            query_states, key_states, value_states = (
                q.reshape(*proj_shape) for q in (q_states, k_states, v_states)
            )
            attn_weights = torch.bmm(query_states, key_states.transpose(1, 2))
            attn_weights = F.softmax(attn_weights, dim=-1)
            
            attn_weights_reshaped = None
            if output_attentions:
                attn_weights_reshaped = attn_weights.view(bsz, module_self.num_heads, q_len, -1)
            
            attn_probs = F.dropout(attn_weights, p=module_self.dropout, training=module_self.training)
            attn_output = torch.bmm(attn_probs, value_states)
            
            # Capture per-head attention outputs
            # Store detached head outputs
            captured_output_tensor = attn_output.view(bsz, module_self.num_heads, q_len, module_self.head_dim).detach()
            
            # Store in manager
            self.head_outputs[layer_idx] = captured_output_tensor
            
            # Mirror onto caller instance
            if self.caller_instance is not None:
                # Initialize list if absent
                if not hasattr(self.caller_instance, 'head_level_outputs'):
                    self.caller_instance.head_level_outputs = []
                # Append layer head outputs
                self.caller_instance.head_level_outputs.append((layer_idx, captured_output_tensor))
            # End capture

            attn_output = attn_output.view(bsz, module_self.num_heads, q_len, module_self.head_dim)
            attn_output = attn_output.transpose(1, 2).reshape(bsz, q_len, embed_dim)
            final_output = module_self.out_proj(attn_output)

            return final_output, attn_weights_reshaped

        return patched_forward

    def register_head_hooks(self, vision_model, layer_indices: List[int], caller_instance):
        """
        Register head-level forward patches on the selected layers.
        
        Args:
            vision_model: target CLIP vision model
            layer_indices: layer indices to patch
            caller_instance: CLIPVisionTower instance receiving captured outputs
        """
        self.clear()
        self.caller_instance = caller_instance  # Caller reference
        self.vision_tower_instance = vision_model  # Hooked vision model reference
        
        # Ensure caller output buffer exists
        if not hasattr(caller_instance, 'head_level_outputs'):
            caller_instance.head_level_outputs = []
        

        try:
            layers = vision_model.vision_model.encoder.layers
        except AttributeError:
            logger.error("Could not find `vision_model.vision_model.encoder.layers`. Please check the model structure.")
            return

        try:
            for layer_idx in layer_indices:
                if layer_idx < 0 or layer_idx >= len(layers):
                    logger.warning(f"Layer index {layer_idx} is out of bounds. Max index is {len(layers) - 1}.")
                    continue
                module_to_patch = layers[layer_idx].self_attn
                original_forward = module_to_patch.forward
                self._patched_modules.append((module_to_patch, original_forward))
                new_forward_impl = self._create_patched_forward(layer_idx)
                module_to_patch.forward = new_forward_impl.__get__(module_to_patch, type(module_to_patch))
        except Exception:
            self.clear()
            raise
        
        if self._patched_modules:
            self._is_hooked = True
            logger.debug(f"Successfully applied monkey-patch to {len(self._patched_modules)} specified CLIPAttention layers.")

    def get_head_outputs(self) -> List[Tuple[int, torch.Tensor]]:
        return list(self.head_outputs.items())

    def clear(self):
        """
        Restore patched forward methods and clear captured outputs.
        """

        for module, original_forward in self._patched_modules:
            try:
                module.forward = original_forward
            except Exception:
                logger.debug("HeadLevelHookManager: failed to restore forward", exc_info=True)
            
        # Clear caller buffer
        if self.caller_instance and hasattr(self.caller_instance, 'head_level_outputs'):
            self.caller_instance.head_level_outputs = []
            
        self._patched_modules = []
        self.head_outputs = {}
        self._is_hooked = False
        self.vision_tower_instance = None # Clear model reference
        self.caller_instance = None # Clear caller reference
        logger.debug("Restored all patched forward methods and cleared outputs.")

    def __del__(self):
        self.clear()

class TokenClusteringHelper:
    """
    Helper class for token clustering operations.
    
    This class implements various token clustering algorithms used
    in the token compression pipeline.
    """
    
    def __init__(self):
        self.cluster_size = 32  # Default cluster size
    
    def original_clustering(self, x_others, Key_others, non_topk, non_topk_Key,
                          x_others_attn, non_topk_attn, x_other_text_score, 
                          non_topk_text_score, cluster_size=None):
        """
        Original clustering method implementation.
        
        This method clusters tokens based on key similarity and text scores,
        updating cluster centers using attention-weighted averaging.
        
        Args:
            x_others: Selected token features to be cluster centers
            Key_others: Key projections of selected tokens
            non_topk: Features of tokens not selected as centers
            non_topk_Key: Key projections of non-selected tokens
            x_others_attn: Attention scores of selected tokens
            non_topk_attn: Attention scores of non-selected tokens
            x_other_text_score: Text similarity scores of selected tokens
            non_topk_text_score: Text similarity scores of non-selected tokens
            cluster_size: Number of tokens to cluster around each center
            
        Returns:
            updated_x_others: Updated cluster centers with merged information
        """
        if cluster_size is None:
            cluster_size = self.cluster_size
            
        Key_others_norm = F.normalize(Key_others, p=2, dim=-1)
        non_topk_Key_norm = F.normalize(non_topk_Key, p=2, dim=-1)

        B, left_tokens, C = x_others.size()
        updated_x_others = torch.zeros_like(x_others)

        for b in range(B):
            for i in range(left_tokens):
                key_others_norm = Key_others_norm[b, i, :].unsqueeze(0).unsqueeze(0)

                before_i_Key = Key_others_norm[b, :i, :].unsqueeze(0)
                after_i_Key = Key_others_norm[b, i + 1:, :].unsqueeze(0)

                before_i_x_others = x_others[b, :i, :].unsqueeze(0)
                after_i_x_others = x_others[b, i + 1:, :].unsqueeze(0)
                rest_x_others = torch.cat([before_i_x_others, after_i_x_others, non_topk[b, :, :].unsqueeze(0)], dim=1)
                before_i_x_others_attn = x_others_attn[b, :i].unsqueeze(0)
                after_i_x_others_attn = x_others_attn[b, i + 1:].unsqueeze(0)
                rest_x_others_attn = torch.cat(
                    [before_i_x_others_attn, after_i_x_others_attn, non_topk_attn[b, :].unsqueeze(0)], dim=1)

                rest_Keys = torch.cat([before_i_Key, after_i_Key, non_topk_Key_norm[b, :, :].unsqueeze(0)], dim=1)
                cos_sim_matrix = torch.bmm(key_others_norm, rest_Keys.transpose(1, 2))

                key_other_text_score = x_other_text_score[b, i].unsqueeze(0)
                before_i_key_text_score = x_other_text_score[b, :i].unsqueeze(0)
                after_i_kry_text_score = x_other_text_score[b, i + 1:].unsqueeze(0)

                rest_x_others_text_score = torch.cat(
                    [before_i_key_text_score, after_i_kry_text_score, non_topk_text_score[b, :].unsqueeze(0)], dim=1)
                _, cluster_indices = torch.topk((cos_sim_matrix + rest_x_others_text_score.unsqueeze(0)
                                                 ), k=int(cluster_size), dim=2, largest=True)

                cluster_tokens = rest_x_others[:, cluster_indices.squeeze(), :]

                # update cluster centers
                weights = rest_x_others_attn[:, cluster_indices.squeeze()].unsqueeze(-1)

                # update cluster centers
                weighted_avg = torch.sum(cluster_tokens * weights, dim=1)
                updated_center = weighted_avg + x_others[b, i, :]
                updated_x_others[b, i, :] = updated_center

        extra_one_token = torch.sum(non_topk * non_topk_attn.unsqueeze(-1), dim=1, keepdim=True)
        updated_x_others = torch.cat([updated_x_others, extra_one_token], dim=1)
        
        return updated_x_others


class CrossModalScorer:
    """
    Helper class for computing cross-modal similarity scores.
    
    This class handles the computation of similarity between
    image and text features in the CLIP space.
    """
    
    def __init__(self, vision_tower_with_project=None, text_encoder=None):
        self.vision_tower_with_project = vision_tower_with_project
        self.text_encoder = text_encoder
        self.ablation_manager = None
        self._initialize_ablation_manager()
    
    def _initialize_ablation_manager(self):
        """Initialize ablation manager."""
        try:
            import sys
            import os
            current_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.dirname(os.path.dirname(os.path.dirname(current_dir)))
            ablation_path = os.path.join(project_root, 'ablation_experiments')
            
            if ablation_path not in sys.path:
                sys.path.insert(0, ablation_path)
            
            from core.ablation_manager import AblationManager
            self.ablation_manager = AblationManager.get_instance()
            
        except ImportError as e:
            self.ablation_manager = None
    
    def set_vision_tower(self, vision_tower_with_project):
        """Set the vision tower for projection."""
        self.vision_tower_with_project = vision_tower_with_project
    
    def set_text_encoder(self, text_encoder):
        """Set the text encoder for token features."""
        self.text_encoder = text_encoder
    
    def compute_similarity(self, images, text_feature, device, dtype, padding_mask=None, vision_tower=None):
        """
        Compute similarity between image patches and text features.
        
        Args:
            images: Input images
            text_feature: Tuple of (text_features, input_text) or (text_features, text_token_features, input_text)
            device: Computation device
            dtype: Data type
            padding_mask: Optional mask for padding regions [H, W] or [N_patches]
            
        Returns:
            Tuple of (similarity_matrix, input_text)
        """
        # print(f"[DEBUG compute_similarity] Called with padding_mask: {padding_mask is not None}, ablation_manager: {self.ablation_manager is not None}")


        if self.vision_tower_with_project is None:
            raise ValueError("Vision tower not set. Call set_vision_tower first.")
        
        # Unpack text encoder outputs
        if len(text_feature) == 2:
            # Legacy format: (text_features, input_text)
            text_global_features = text_feature[0]
            text_token_features = None
            input_text = text_feature[1]
        elif len(text_feature) == 3:
            # Standard format: (text_global_features, text_token_features, input_text)
            text_global_features = text_feature[0]
            text_token_features = text_feature[1]
            input_text = text_feature[2]
        else:
            raise ValueError(f"Unexpected text_feature format with length {len(text_feature)}")

        # Extract image features
        images_features = self.vision_tower_with_project(images.to(device=device, dtype=dtype))
        images_features_output_project = self.vision_tower_with_project.visual_projection(
            images_features['last_hidden_state'])  # [B, 576+1, 768]

        image_features = images_features_output_project[:, 1:, :]  # [B, 576, 768]
        
        # Use configured similarity strategy if enabled
        if self.ablation_manager and self.ablation_manager.is_enabled():
            strategy = self.ablation_manager.similarity_strategy
            if strategy and hasattr(strategy, 'get_name'):
                strategy_name = strategy.get_name()
                
                if strategy_name == "head_level_attention":
                      # Forward captured head outputs when available
                    if vision_tower and hasattr(vision_tower,'head_level_outputs') and vision_tower.head_level_outputs:
                        if hasattr(strategy, 'set_head_outputs'):
                            strategy.set_head_outputs(
                                vision_tower.head_level_outputs,
                                self.vision_tower_with_project
                            )
            
            # Run configured similarity strategy
            similarity = self.ablation_manager.apply_similarity(
                image_features=image_features,
                text_features=text_global_features.to(image_features.device),
                text_token_features=text_token_features.to(image_features.device) if text_token_features is not None else None,
                padding_mask=padding_mask,  # Forward padding_mask
                images=images,  # Forward raw images
            )
            
            if similarity is not None:
                return (similarity, input_text)
        
        # Fall back to baseline global similarity
        text_features = text_global_features.to(image_features.device)  # [B, 768]

        # Normalize image features
        text_features = F.normalize(text_features, p=2, dim=-1)
        image_features_ = image_features  # Keep unnormalized copy
        image_features_norm = F.normalize(image_features, p=2, dim=-1)

        # Calculate similarity between the vision and the text ----- Image-text score
        # Compute cross-modal similarity
        similarity = text_features @ image_features_norm.transpose(-2, -1) * image_features.shape[-1] ** -0.5
        
        # Apply padding mask if provided and enabled
        # Debug logging suppressed
        # print(f"[DEBUG] Before mask check - padding_mask: {padding_mask is not None}, ablation_manager: {self.ablation_manager is not None}")
        # if self.ablation_manager:
        #     print(f"[DEBUG] is_enabled: {self.ablation_manager.is_enabled()}")
        #     print(f"[DEBUG] is_padding_mask_enabled: {self.ablation_manager.is_padding_mask_enabled()}")
        #     print(f"[DEBUG] should_apply_padding_mask_in_similarity: {self.ablation_manager.should_apply_padding_mask_in_similarity()}")
        
        if padding_mask is not None and self.ablation_manager and self.ablation_manager.should_apply_padding_mask_in_similarity():
            # print(f"[DEBUG] Applying padding mask to similarity, shape: {similarity.shape}")
            similarity = self._apply_padding_mask(similarity, padding_mask, device)
        # else:
        #     if padding_mask is None:
        #         print(f"[DEBUG] Padding mask is None")
        #     if not self.ablation_manager:
        #         print(f"[DEBUG] Ablation manager is None")
        #     elif not self.ablation_manager.should_apply_padding_mask_in_similarity():
        #         print(f"[DEBUG] should_apply_padding_mask_in_similarity() returns False")

        return (similarity, input_text)
    
    def _apply_padding_mask(self, similarity, padding_mask, device):
        """
        Apply padding mask to similarity scores
        
        Args:
            similarity: [B, N_patches] similarity scores
            padding_mask: numpy array [H, W] where 1=valid, 0=padding
            device: torch device
            
        Returns:
            similarity with padding positions set to -inf
        """
        import numpy as np
        import torch
        
        # Convert mask to tensor if needed
        if isinstance(padding_mask, np.ndarray):
            mask_tensor = torch.from_numpy(padding_mask).float().to(device)
        else:
            mask_tensor = padding_mask
        
        # Handle batch dimension if present
        if mask_tensor.dim() == 3 and mask_tensor.shape[0] == 1:
            # Remove batch dimension: [1, H, W] -> [H, W]
            mask_tensor = mask_tensor.squeeze(0)
        
        # Flatten spatial mask to match similarity shape
        if mask_tensor.dim() == 2:
            # Assume square patches, e.g., 24x24 for 576 patches
            patch_size = int(similarity.shape[-1] ** 0.5)
            
            # Downsample mask to patch resolution if needed
            if mask_tensor.shape[0] != patch_size:
                # Use average pooling to downsample
                mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
                mask_tensor = torch.nn.functional.adaptive_avg_pool2d(mask_tensor, (patch_size, patch_size))
                mask_tensor = mask_tensor.squeeze()  # [patch_size, patch_size]
            
            # Flatten to match similarity shape
            mask_tensor = mask_tensor.flatten()  # [N_patches]
        
        # Apply mask: set padding positions to minimum value (not -inf to avoid issues with LOF)
        padding_positions = mask_tensor < 0.5  # 0 indicates padding
        if padding_positions.any():
            # print(f"[DEBUG] Found {padding_positions.sum().item()} padding positions out of {mask_tensor.shape[0]}")
            # print(f"[DEBUG] Similarity shape: {similarity.shape}, mask_tensor shape: {mask_tensor.shape}")
            similarity = similarity.clone()
            
            # Minimum score across valid positions
            non_padding_positions = ~padding_positions
            if similarity.dim() == 3:
                # 3D case: [B, 1, N_patches] or [B, N_text, N_patches]
                if similarity.shape[1] == 1:
                    # [B, 1, N_patches] - typical case
                    min_vals = []
                    for b in range(similarity.shape[0]):
                        if non_padding_positions.any():
                            min_val = similarity[b, 0, non_padding_positions].min()
                        else:
                            min_val = similarity[b].min()
                        min_vals.append(min_val)
                    # Fill padded positions with minimum score
                    for b in range(similarity.shape[0]):
                        similarity[b, 0, padding_positions] = min_vals[b]
                else:
                    # [B, N_text, N_patches] - multi-text case
                    min_vals = []
                    for b in range(similarity.shape[0]):
                        if non_padding_positions.any():
                            min_val = similarity[b, :, non_padding_positions].min()
                        else:
                            min_val = similarity[b].min()
                        min_vals.append(min_val)
                    # Fill padded positions with minimum score
                    for b in range(similarity.shape[0]):
                        similarity[b, :, padding_positions] = min_vals[b]
            else:
                # 2D case: [B, N_patches]
                if non_padding_positions.any():
                    min_val = similarity[:, non_padding_positions].min()
                else:
                    min_val = similarity.min()
                similarity[:, padding_positions] = min_val
            
            # print(f"[DEBUG] Similarity range after masking - Min: {similarity.min():.6f}, Max: {similarity.max():.6f}")
        # else:
        #     print(f"[DEBUG] No padding positions found!")
        
        return similarity

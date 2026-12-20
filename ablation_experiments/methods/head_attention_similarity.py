"""
Head-Level Attention Similarity Strategy

Computes image-patch to text similarity using per-head attention outputs.
Projects per-head attention outputs into the CLIP semantic space for fine-grained scoring.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List, Tuple, Union
import logging
from .similarity_methods import SimilarityStrategy

logger = logging.getLogger(__name__)


class HeadLevelAttentionSimilarity(SimilarityStrategy):
    """
    Head-level attention similarity strategy.
    
    Projects per-layer, per-head attention outputs into the CLIP semantic space
    with configurable head-level and layer-level aggregation.
    """
    
    def __init__(self, 
                 layers: Union[int, List] = 4,           # Layer selection spec
                 heads: Union[str, List[int]] = 'all',   # Head selection: 'all' or list of head indices
                 head_aggregation: str = 'sum',          # Head aggregation method
                 layer_aggregation: str = 'sum',         # Layer aggregation method
                 spatial_mode: bool = True,              # Preserve spatial patch layout
                 **params):
        """
        Initialize head-level attention similarity strategy.
        
        Args:
            layers: layer selection specification
            heads: head selection specification
                - 'all': use all attention heads
                - List[int]: specific head indices, e.g. [0, 1, 2, 8, 15]
            head_aggregation: aggregation across heads ('sum', 'mean', 'weighted_sum')
            layer_aggregation: aggregation across layers ('sum', 'mean', 'weighted_sum')
            spatial_mode: whether to preserve spatial patch dimensions
        """
        self.layers = params.get('layers', layers)
        self.heads = params.get('heads', heads)
        self.head_aggregation = params.get('head_aggregation', head_aggregation)
        self.layer_aggregation = params.get('layer_aggregation', layer_aggregation)
        self.spatial_mode = params.get('spatial_mode', spatial_mode)
        self.params = params
        
        # Cached head-level outputs and model reference
        self.head_outputs = None  # [(layer_idx, head_outputs_tensor), ...]
        self.vision_model = None
        
        # CLIP ViT-L defaults
        self.num_heads = 16
        self.head_dim = 64
        self.embed_dim = 1024
        
        logger.info(f"HeadLevelAttentionSimilarity initialized: "
                   f"layers={self.layers}, heads={self.heads}, "
                   f"head_agg={self.head_aggregation}, layer_agg={self.layer_aggregation}")
    
    def get_selected_layers(self, total_layers: int = 24) -> List[int]:
        """Return selected layer indices."""
        from .layer_selection import safe_parse_layer_selection
        return safe_parse_layer_selection(self.layers, total_layers)
    
    def get_selected_heads(self) -> List[int]:
        """Return selected attention head indices."""
        if self.heads == 'all':
            return list(range(self.num_heads))
        elif isinstance(self.heads, list):
            # Validate head indices
            valid_heads = [h for h in self.heads if 0 <= h < self.num_heads]
            if len(valid_heads) != len(self.heads):
                logger.warning(f"Some head indices out of range. Using: {valid_heads}")
            return valid_heads
        else:
            logger.warning(f"Invalid heads config: {self.heads}. Using all heads.")
            return list(range(self.num_heads))
    
    def set_head_outputs(self, head_outputs: List[Tuple[int, torch.Tensor]], vision_model):
        """
        Store captured head-level outputs from the hook manager.
        
        Args:
            head_outputs: List[(layer_idx, head_tensor)] 
                         head_tensor shape: [batch, num_heads, tokens, head_dim]
            vision_model: vision model reference for CLIP projection
        """
        self.head_outputs = head_outputs
        self.vision_model = vision_model
        logger.debug(f"Received head outputs for {len(head_outputs)} layers")
    
    def project_head_to_clip_space(self, head_output: torch.Tensor) -> torch.Tensor:
        """
        Project per-head outputs into the shared CLIP semantic space.
        
        Args:
            head_output: head output tensor [B, H, N_tokens, D_head]
            
        Returns:
            projected: projected tensor [B, H, N_tokens, D_clip]
        """
        if self.vision_model is None:
            raise ValueError("Vision model not set. Call set_head_outputs first.")
        
        B, H, N, D_head = head_output.shape
        
        # Resolve CLIP projection modules
        post_layernorm = None
        projection = None
        
        # Search common attribute paths for projection layers
        if hasattr(self.vision_model, 'vision_model'):
            if hasattr(self.vision_model.vision_model, 'post_layernorm'):
                post_layernorm = self.vision_model.vision_model.post_layernorm
            elif hasattr(self.vision_model.vision_model, 'ln_post'):
                post_layernorm = self.vision_model.vision_model.ln_post
        
        if post_layernorm is None and hasattr(self.vision_model, 'post_layernorm'):
            post_layernorm = self.vision_model.post_layernorm
        
        if hasattr(self.vision_model, 'visual_projection'):
            projection = self.vision_model.visual_projection
        elif hasattr(self.vision_model, 'proj'):
            projection = self.vision_model.proj
        
        if post_layernorm is None or projection is None:
            raise ValueError(f"Cannot find post_layernorm or projection in vision model. "
                           f"Model type: {type(self.vision_model)}")
        
        # Project each head
        projected_heads = []
        
        for h in range(H):
            # Single head output: [B, N_tokens, D_head]
            single_head = head_output[:, h, :, :]  # [B, N, D_head]
            
            # Expand head_dim to embed_dim before applying visual projection
            # Repeat head features across embed_dim
            if D_head * H == self.embed_dim:
                # Repeat when head_dim divides embed_dim evenly
                expanded = torch.zeros(B, N, self.embed_dim, device=single_head.device, dtype=single_head.dtype)
                expanded[:, :, h*D_head:(h+1)*D_head] = single_head
            else:
                # Otherwise tile and truncate to embed_dim
                # Tile to cover embed_dim
                repeat_factor = self.embed_dim // D_head
                expanded = single_head.repeat(1, 1, repeat_factor)[:, :, :self.embed_dim]
            
            # Apply standard CLIP post-layernorm and projection
            normalized = post_layernorm(expanded)
            projected = projection(normalized)
            projected = F.normalize(projected, dim=-1)
            
            projected_heads.append(projected)
        
        # Stack to [B, H, N, D_clip]
        projected_tensor = torch.stack(projected_heads, dim=1)
        
        return projected_tensor
    
    def aggregate_heads(self, head_outputs: torch.Tensor, selected_heads: List[int]) -> torch.Tensor:
        """
        Aggregate selected attention heads.
        
        Args:
            head_outputs: [B, H, N_patches, D_clip]
            selected_heads: list of selected head indices
            
        Returns:
            aggregated: [B, N_patches, D_clip]
        """
        # Slice selected heads
        selected_head_outputs = head_outputs[:, selected_heads, :, :]  # [B, selected_H, N, D]
        
        if self.head_aggregation == 'sum':
            return selected_head_outputs.sum(dim=1)  # [B, N, D]
        
        elif self.head_aggregation == 'mean':
            return selected_head_outputs.mean(dim=1)  # [B, N, D]
        
        elif self.head_aggregation == 'weighted_sum':
            # Linear weights from 0.5 to 1.0
            num_selected = len(selected_heads)
            weights = torch.linspace(0.5, 1.0, num_selected, device=selected_head_outputs.device)
            weights = weights / weights.sum()
            
            # Broadcast weights [selected_H] -> [1, selected_H, 1, 1]
            weights = weights.view(1, -1, 1, 1)
            weighted = selected_head_outputs * weights
            return weighted.sum(dim=1)  # [B, N, D]
        
        else:
            raise ValueError(f"Unknown head aggregation method: {self.head_aggregation}")
    
    def aggregate_layers(self, layer_outputs: List[torch.Tensor]) -> torch.Tensor:
        """
        Aggregate outputs across selected layers.
        
        Args:
            layer_outputs: list of tensors shaped [B, N_patches, D_clip]
            
        Returns:
            aggregated: [B, N_patches, D_clip]
        """
        if self.layer_aggregation == 'sum':
            return sum(layer_outputs)
        
        elif self.layer_aggregation == 'mean':
            return torch.stack(layer_outputs).mean(dim=0)
        
        elif self.layer_aggregation == 'weighted_sum':
            # Linear layer weights
            num_layers = len(layer_outputs)
            weights = torch.linspace(0.5, 1.0, num_layers, device=layer_outputs[0].device)
            weights = weights / weights.sum()
            
            aggregated = torch.zeros_like(layer_outputs[0])
            for i, (weight, layer_out) in enumerate(zip(weights, layer_outputs)):
                aggregated += weight * layer_out
            return aggregated
        
        else:
            raise ValueError(f"Unknown layer aggregation method: {self.layer_aggregation}")
    
    def compute_similarity(self, image_features: torch.Tensor, text_features: torch.Tensor, **kwargs):
        """
        Compute patch-to-text similarity from head-level attention outputs.
        
        Args:
            image_features: final-layer patch features [B, N_patches, D] (used for fallback)
            text_features: text features [B, D_clip]
            
        Returns:
            similarity: similarity scores [B, N_patches]
        """
        if self.head_outputs is None or self.vision_model is None:
            logger.warning("Head outputs not available. Using fallback to image_features.")
            # Fall back to standard similarity
            image_norm = F.normalize(image_features, dim=-1)
            text_norm = F.normalize(text_features, dim=-1) 
            similarity = torch.bmm(image_norm, text_norm.unsqueeze(-1)).squeeze(-1)
            return similarity
        
        # Resolve selected heads
        selected_heads = self.get_selected_heads()
        logger.debug(f"Using heads: {selected_heads}")
        
        # Process each captured layer
        layer_aggregated_outputs = []
        
        for layer_idx, layer_head_output in self.head_outputs:
            # layer_head_output: [B, H, N_tokens, D_head]
            
            # Extract patch tokens (exclude CLS token)
            if layer_head_output.shape[2] > 1:  # Ensure patch tokens exist
                patches_head_output = layer_head_output[:, :, 1:, :]  # [B, H, N_patches, D_head]
                
                try:
                    # Project to CLIP space
                    projected_heads = self.project_head_to_clip_space(patches_head_output)  # [B, H, N, D_clip]
                    
                    # Aggregate selected heads
                    aggregated_heads = self.aggregate_heads(projected_heads, selected_heads)  # [B, N, D_clip]
                    
                    layer_aggregated_outputs.append(aggregated_heads)
                    
                except Exception as e:
                    logger.error(f"Failed to process layer {layer_idx}: {e}")
                    continue
        
        if not layer_aggregated_outputs:
            logger.error("No layers processed successfully. Using fallback.")
            # Fallback
            image_norm = F.normalize(image_features, dim=-1)
            text_norm = F.normalize(text_features, dim=-1)
            similarity = torch.bmm(image_norm, text_norm.unsqueeze(-1)).squeeze(-1)
            return similarity
        
        # Aggregate across layers
        final_aggregated = self.aggregate_layers(layer_aggregated_outputs)  # [B, N_patches, D_clip]
        
        # Normalize text features
        text_norm = F.normalize(text_features, dim=-1)
        
        # Compute similarity
        similarity = torch.bmm(final_aggregated, text_norm.unsqueeze(-1)).squeeze(-1)  # [B, N_patches]
        
        return similarity
    
    def get_name(self) -> str:
        return "head_level_attention"
    
    def needs_head_outputs(self) -> bool:
        """Indicate that this strategy requires head-level hook outputs."""
        return True
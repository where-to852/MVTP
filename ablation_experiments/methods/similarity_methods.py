"""
Cross-Modal Similarity Strategies

Implementations of vision-text similarity computation strategies.
"""

import torch
import torch.nn.functional as F
from typing import Optional, Tuple
from abc import ABC, abstractmethod
import logging
import numpy as np

logger = logging.getLogger(__name__)


class SimilarityStrategy(ABC):
    """Abstract base class for similarity strategies."""
    
    @abstractmethod
    def compute_similarity(self, image_features, text_features, **kwargs):
        """Compute similarity between image patch features and text features."""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Return strategy name."""
        pass


class OriginalSimilarityStrategy(SimilarityStrategy):
    """Baseline similarity strategy using global text features."""
    
    def __init__(self, **params):
        self.params = params
        # Initialize manager for padding mask settings
        self._initialize_ablation_manager()
    
    def _initialize_ablation_manager(self):
        """Initialize ablation manager."""
        try:
            from core.ablation_manager import AblationManager
            self.ablation_manager = AblationManager.get_instance()
        except:
            self.ablation_manager = None
    
    def compute_similarity(self, image_features, text_features, **kwargs):
        """
        Compute baseline cosine similarity with global text features.
        
        Args:
            image_features: image patch features [B, N_patches, D]
            text_features: global text features [B, D]
            
        Returns:
            similarity: similarity scores [B, N_patches]
        """
        # Normalize features
        text_features = F.normalize(text_features, p=2, dim=-1)
        image_features_norm = F.normalize(image_features, p=2, dim=-1)
        
        # Compute similarity
        similarity = text_features @ image_features_norm.transpose(-2, -1)
        similarity = similarity * image_features.shape[-1] ** -0.5
        
        # Apply padding mask if enabled
        padding_mask = kwargs.get('padding_mask', None)
        if padding_mask is not None and self.ablation_manager and self.ablation_manager.should_apply_padding_mask_in_similarity():
            # print(f"[DEBUG OriginalSimilarity] Applying padding mask, similarity shape: {similarity.shape}, mask shape: {padding_mask.shape if hasattr(padding_mask, 'shape') else 'numpy array'}")
            similarity = self._apply_padding_mask(similarity, padding_mask, image_features.device)
        
        return similarity
    
    def _apply_padding_mask(self, similarity, padding_mask, device):
        """Apply padding mask to similarity scores."""
        import numpy as np
        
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
            # print(f"[DEBUG] Mask tensor shape: {mask_tensor.shape}, similarity shape: {similarity.shape}, patch_size: {patch_size}")
            
            # Downsample mask to patch resolution if needed
            if mask_tensor.shape[0] != patch_size:
                # Use average pooling to downsample
                mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)  # [1, 1, H, W]
                mask_tensor = F.adaptive_avg_pool2d(mask_tensor, (patch_size, patch_size))
                mask_tensor = mask_tensor.squeeze()  # [patch_size, patch_size]
                # print(f"[DEBUG] After downsampling, mask shape: {mask_tensor.shape}")
            
            # Flatten to match similarity shape
            mask_tensor = mask_tensor.flatten()  # [N_patches]
            # print(f"[DEBUG] After flattening, mask shape: {mask_tensor.shape}")
        
        # Apply mask: set padding positions to minimum value (not -inf to avoid issues with LOF)
        padding_positions = mask_tensor < 0.5  # 0 indicates padding
        if padding_positions.any():
            # print(f"[DEBUG OriginalSimilarity] Found {padding_positions.sum().item()} padding positions out of {mask_tensor.shape[0]}")
            similarity = similarity.clone()
            
            # Minimum score across non-padded positions
            non_padding_positions = ~padding_positions
            if similarity.dim() == 3:
                # Minimum value per batch item
                min_vals = []
                for b in range(similarity.shape[0]):
                    if non_padding_positions.any():
                        min_val = similarity[b, :, non_padding_positions].min()
                    else:
                        min_val = similarity[b].min()
                    min_vals.append(min_val)
                # Assign minimum value to padded positions
                for b in range(similarity.shape[0]):
                    similarity[b, :, padding_positions] = min_vals[b]
            else:
                # 2D case
                if non_padding_positions.any():
                    min_val = similarity[:, non_padding_positions].min()
                else:
                    min_val = similarity.min()
                similarity[:, padding_positions] = min_val
            
            # print(f"[DEBUG OriginalSimilarity] Similarity range after masking - Min: {similarity.min():.6f}, Max: {similarity.max():.6f}")
        
        return similarity
    
    def get_name(self) -> str:
        return "original"

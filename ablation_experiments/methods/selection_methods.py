"""
Token Selection Strategies

Implementations of visual token selection strategies.
"""

import torch
import torch.nn.functional as F
import numpy as np
import logging
from typing import Tuple, Optional, List
from sklearn.neighbors import LocalOutlierFactor

# Strategy registry import
try:
    from ablation_experiments.core.strategy_registry import SelectionStrategy
except ImportError:
    # Fallback relative import
    from ..core.strategy_registry import SelectionStrategy

try:
    from ablation_experiments.methods.layer_selection import safe_parse_layer_selection
except ImportError:
    from ..methods.layer_selection import safe_parse_layer_selection

logger = logging.getLogger(__name__)

# Optional UnifiedTokenManager import
try:
    from ablation_experiments.core.token_manager import UnifiedTokenManager
    TOKEN_MANAGER_AVAILABLE = True
except ImportError:
    try:
        from ..core.token_manager import UnifiedTokenManager
        TOKEN_MANAGER_AVAILABLE = True
    except ImportError:
        TOKEN_MANAGER_AVAILABLE = False
        logger.debug("Token manager not available")


class OriginalSelectionStrategy(SelectionStrategy):
    """Baseline LOF-based token selection strategy."""
    
    def __init__(self, k=20, contamination='auto'):
        self.k = k
        self.contamination = contamination
    
    def get_name(self) -> str:
        return "original"
    
    def select_tokens(self, cls_scores, leverage_scores=None, **kwargs) -> Tuple[torch.Tensor, float]:
        """Select tokens using the baseline LOF derivative method."""
        reduction_ratio = self._find_max_derivative_position(cls_scores, self.k, self.contamination)
        _, indices = torch.topk(cls_scores, int(cls_scores.shape[-1] * reduction_ratio), dim=1, largest=True)
        
        return indices, reduction_ratio
    
    def _find_max_derivative_position(self, data, k=10, contamination='auto'):
        """Baseline LOF derivative threshold estimator."""
        data_np = data.to(dtype=torch.float32).cpu().numpy().flatten()
        data_2d = [[data_np[i]] for i in range(len(data_np))]
        
        lof = LocalOutlierFactor(n_neighbors=k, contamination=contamination)
        y_pred = lof.fit_predict(data_2d)
        
        outlier_count = np.sum(y_pred == -1)
        outlier_ratio = outlier_count / len(y_pred)
        
        return outlier_ratio


class MultiLayerClsSelectionStrategy(SelectionStrategy):
    """Multi-layer CLS visual saliency selection strategy."""

    def __init__(self,
                 layers=None,
                 aggregation: str = 'mean',
                 weights: Optional[List[float]] = None,
                 k: int = 20,
                 contamination: str = 'auto',
                 include_cls: bool = False):
        self.layers_config = layers if layers is not None else 1
        self.aggregation = aggregation
        self.weights = weights
        self.k = k
        self.contamination = contamination
        self.include_cls = include_cls

    def get_name(self) -> str:
        return "multi_layer_cls"

    def get_required_layers(self, total_layers: int = 24) -> List[int]:
        return safe_parse_layer_selection(self.layers_config, total_layers=total_layers, fallback=1)

    def select_tokens(self, cls_scores, leverage_scores=None, **kwargs) -> Tuple[torch.Tensor, float]:
        cls_attn_layers = kwargs.get('cls_attn_layers') or {}
        total_layers = kwargs.get('total_layers', 24)

        if not cls_attn_layers:
            logger.warning("MultiLayerClsSelectionStrategy: multi-layer CLS scores missing; falling back to baseline")
            return OriginalSelectionStrategy(k=self.k, contamination=self.contamination).select_tokens(
                cls_scores, leverage_scores, **kwargs)

        target_layers = self.get_required_layers(total_layers=total_layers)
        layer_tensors = []
        used_layers = []

        for layer_idx in target_layers:
            if layer_idx in cls_attn_layers:
                layer_tensors.append(cls_attn_layers[layer_idx])
                used_layers.append(layer_idx)

        if not layer_tensors:
            logger.warning("MultiLayerClsSelectionStrategy: requested layers not captured; falling back to baseline")
            return OriginalSelectionStrategy(k=self.k, contamination=self.contamination).select_tokens(
                cls_scores, leverage_scores, **kwargs)

        aggregated_scores = self._aggregate_layers(layer_tensors, used_layers)
        reduction_ratio = self._find_max_derivative_position(aggregated_scores, self.k, self.contamination)
        num_select = max(1, int(aggregated_scores.shape[-1] * reduction_ratio))

        _, indices = torch.topk(aggregated_scores, num_select, dim=1, largest=True)
        return indices, reduction_ratio

    def _aggregate_layers(self, tensors: List[torch.Tensor], layers: List[int]) -> torch.Tensor:
        if len(tensors) == 1:
            return tensors[0]

        stacked = torch.stack(tensors, dim=0)

        if self.aggregation == 'sum':
            return stacked.sum(dim=0)
        elif self.aggregation == 'max':
            return stacked.max(dim=0).values
        elif self.aggregation == 'weighted_sum':
            weights = self._prepare_weights(len(tensors), tensors[0].device, tensors[0].dtype)
            weighted = stacked * weights.view(-1, 1, 1)
            return weighted.sum(dim=0)
        else:
            # Default to mean aggregation
            return stacked.mean(dim=0)

    def _prepare_weights(self, count: int, device, dtype):
        if self.weights and len(self.weights) == count:
            weights = torch.tensor(self.weights, device=device, dtype=dtype)
        else:
            weights = torch.linspace(0.5, 1.0, steps=count, device=device, dtype=dtype)
        weights = weights / weights.sum()
        return weights

    def _find_max_derivative_position(self, data, k=10, contamination='auto'):
        data_np = data.to(dtype=torch.float32).cpu().numpy().flatten()
        data_2d = [[data_np[i]] for i in range(len(data_np))]

        lof = LocalOutlierFactor(n_neighbors=k, contamination=contamination)
        y_pred = lof.fit_predict(data_2d)

        outlier_count = np.sum(y_pred == -1)
        outlier_ratio = outlier_count / len(y_pred)

        return outlier_ratio

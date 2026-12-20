"""
Token Manager for handling dimension mismatches across different ablation experiments.

This module provides a unified interface for managing tokens (especially CLS tokens)
across different stages of the vision processing pipeline, ensuring compatibility
between various experimental configurations.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any, Tuple, List
import torch
import torch.nn.functional as F
from enum import Enum
import logging

# Setup logging
logger = logging.getLogger(__name__)


class TokenPosition(Enum):
    """Enum for special token positions"""
    FIRST = "first"
    LAST = "last"
    NONE = "none"


@dataclass
class TokenConfig:
    """Configuration for token management"""
    include_cls: bool = False
    cls_position: TokenPosition = TokenPosition.FIRST
    expected_patches: int = 576  # 24x24 for ViT-L/14
    special_tokens: Dict[str, int] = field(default_factory=dict)
    
    # Additional tokens that might be added in future
    include_register_tokens: bool = False
    num_register_tokens: int = 0
    
    # Token dimension info
    hidden_dim: int = 1024  # Hidden dimension size
    
    def __post_init__(self):
        """Convert string to enum if needed"""
        if isinstance(self.cls_position, str):
            self.cls_position = TokenPosition(self.cls_position)


@dataclass
class TokenState:
    """State information for tokens at a specific stage"""
    features: Optional[torch.Tensor] = None
    shape: Optional[Tuple[int, ...]] = None
    has_cls: bool = False
    cls_token: Optional[torch.Tensor] = None
    indices: Optional[torch.Tensor] = None
    stage_name: str = ""
    
    # Additional metadata
    selection_mask: Optional[torch.Tensor] = None  # Boolean mask for selected tokens
    token_scores: Optional[torch.Tensor] = None    # Scores used for selection
    
    def __post_init__(self):
        """Update shape from features if not provided"""
        if self.features is not None and self.shape is None:
            self.shape = tuple(self.features.shape)


class UnifiedTokenManager:
    """
    Unified Token Manager for handling token operations across different stages.
    
    This manager ensures consistency in token handling, especially for CLS tokens,
    across different experimental configurations and processing stages.
    """
    
    def __init__(self, config: TokenConfig):
        """
        Initialize the token manager.
        
        Args:
            config: TokenConfig object with configuration parameters
        """
        self.config = config
        self.token_registry: Dict[str, TokenState] = {}
        self.stage_order: List[str] = []
        
        # Cache for frequently used computations
        self._index_cache: Dict[str, torch.Tensor] = {}
        
        logger.info(f"Token Manager initialized with config: {config}")
    
    def register_stage(self, stage_name: str, features: torch.Tensor, 
                      has_cls: bool, cls_token: Optional[torch.Tensor] = None,
                      indices: Optional[torch.Tensor] = None,
                      selection_mask: Optional[torch.Tensor] = None,
                      token_scores: Optional[torch.Tensor] = None) -> TokenState:
        """
        Register token state for a specific stage.
        
        Args:
            stage_name: Name of the processing stage
            features: Token features tensor
            has_cls: Whether CLS token is included
            cls_token: Separated CLS token if available
            indices: Selected token indices
            selection_mask: Boolean mask for selected tokens
            token_scores: Scores used for token selection
            
        Returns:
            TokenState object for the registered stage
        """
        state = TokenState(
            features=features,
            shape=tuple(features.shape) if features is not None else None,
            has_cls=has_cls,
            cls_token=cls_token,
            indices=indices,
            stage_name=stage_name,
            selection_mask=selection_mask,
            token_scores=token_scores
        )
        
        self.token_registry[stage_name] = state
        if stage_name not in self.stage_order:
            self.stage_order.append(stage_name)
            
        logger.debug(f"Registered stage '{stage_name}' with shape {state.shape}, has_cls={has_cls}")
        
        return state
    
    def harmonize_dimensions(self, features: torch.Tensor, 
                           from_stage: str, to_stage: str,
                           cls_token: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Harmonize token dimensions between different stages.
        
        Args:
            features: Input features tensor
            from_stage: Current stage name
            to_stage: Target stage name
            cls_token: CLS token to add if needed
            
        Returns:
            Features tensor with harmonized dimensions
        """
        from_state = self.token_registry.get(from_stage)
        to_state = self.token_registry.get(to_stage)
        
        if from_state is None or to_state is None:
            logger.warning(f"Stage not found: from={from_stage}, to={to_stage}")
            return features
        
        # Handle CLS token differences
        if from_state.has_cls != to_state.has_cls:
            if to_state.has_cls and not from_state.has_cls:
                # Need to add CLS token
                if cls_token is None:
                    # Try to get CLS token from registry
                    cls_token = self._find_cls_token()
                    
                if cls_token is not None:
                    features = self._add_cls_token(features, cls_token)
                    logger.debug(f"Added CLS token: {features.shape}")
                else:
                    logger.warning("CLS token required but not available")
                    
            elif not to_state.has_cls and from_state.has_cls:
                # Need to remove CLS token
                features = self._remove_cls_token(features)
                logger.debug(f"Removed CLS token: {features.shape}")
        
        return features
    
    def adjust_indices(self, indices: torch.Tensor,
                      from_stage: str, to_stage: str,
                      inverse: bool = False) -> torch.Tensor:
        """
        Adjust indices to account for stage differences.
        
        Args:
            indices: Token indices to adjust
            from_stage: Source stage name
            to_stage: Target stage name
            inverse: Whether to perform inverse transformation
            
        Returns:
            Adjusted indices tensor
        """
        cache_key = f"{from_stage}_{to_stage}_{inverse}"
        
        from_state = self.token_registry.get(from_stage)
        to_state = self.token_registry.get(to_stage)
        
        if from_state is None or to_state is None:
            return indices
        
        adjusted_indices = indices.clone()
        
        # Handle CLS token position differences
        if from_state.has_cls != to_state.has_cls:
            if self.config.cls_position == TokenPosition.FIRST:
                if to_state.has_cls and not from_state.has_cls:
                    # Target has CLS, source doesn't: shift indices right
                    adjusted_indices = adjusted_indices + 1 if not inverse else adjusted_indices - 1
                elif not to_state.has_cls and from_state.has_cls:
                    # Target doesn't have CLS, source does: shift indices left
                    adjusted_indices = adjusted_indices - 1 if not inverse else adjusted_indices + 1
                    # Remove any indices pointing to CLS token
                    if not inverse:
                        adjusted_indices = adjusted_indices[adjusted_indices >= 0]
                        
        logger.debug(f"Adjusted indices from {from_stage} to {to_stage}: "
                    f"{indices.shape} -> {adjusted_indices.shape}")
        
        return adjusted_indices
    
    def get_token_mapping(self, from_stage: str, to_stage: str) -> Dict[int, int]:
        """
        Get token index mapping between stages.
        
        Args:
            from_stage: Source stage name
            to_stage: Target stage name
            
        Returns:
            Dictionary mapping source indices to target indices
        """
        from_state = self.token_registry.get(from_stage)
        to_state = self.token_registry.get(to_stage)
        
        if from_state is None or to_state is None:
            return {}
        
        mapping = {}
        offset = 0
        
        # Calculate offset based on CLS token presence
        if from_state.has_cls != to_state.has_cls:
            if to_state.has_cls and not from_state.has_cls:
                offset = 1
            elif not to_state.has_cls and from_state.has_cls:
                offset = -1
                
        # Build mapping
        from_size = from_state.shape[1] if from_state.shape else 0
        for i in range(from_size):
            if from_state.has_cls and i == 0 and not to_state.has_cls:
                # Skip CLS token mapping
                continue
            mapping[i] = i + offset
            
        return mapping
    
    def validate_features(self, features: torch.Tensor, stage_name: str) -> bool:
        """
        Validate if features match expected dimensions for a stage.
        
        Args:
            features: Features tensor to validate
            stage_name: Stage name to validate against
            
        Returns:
            True if valid, False otherwise
        """
        state = self.token_registry.get(stage_name)
        if state is None:
            logger.warning(f"Stage '{stage_name}' not registered")
            return False
        
        expected_shape = state.shape
        if expected_shape is None:
            return True
        
        # Check batch size and hidden dimension
        if len(features.shape) != len(expected_shape):
            return False
            
        # Allow different batch sizes but same token count and hidden dim
        if features.shape[1:] != expected_shape[1:]:
            logger.warning(f"Shape mismatch for stage '{stage_name}': "
                          f"expected {expected_shape}, got {features.shape}")
            return False
            
        return True
    
    def _add_cls_token(self, features: torch.Tensor, 
                      cls_token: torch.Tensor) -> torch.Tensor:
        """Add CLS token to features."""
        B, N, C = features.shape
        
        # Ensure cls_token has correct shape
        if cls_token.dim() == 2:
            cls_token = cls_token.unsqueeze(1)  # [B, C] -> [B, 1, C]
        
        # Ensure batch dimensions match
        if cls_token.shape[0] == 1 and B > 1:
            cls_token = cls_token.expand(B, -1, -1)
        
        if self.config.cls_position == TokenPosition.FIRST:
            return torch.cat([cls_token, features], dim=1)
        elif self.config.cls_position == TokenPosition.LAST:
            return torch.cat([features, cls_token], dim=1)
        else:
            return features
    
    def _remove_cls_token(self, features: torch.Tensor) -> torch.Tensor:
        """Remove CLS token from features."""
        if self.config.cls_position == TokenPosition.FIRST:
            return features[:, 1:, :]
        elif self.config.cls_position == TokenPosition.LAST:
            return features[:, :-1, :]
        else:
            return features
    
    def _find_cls_token(self) -> Optional[torch.Tensor]:
        """Find CLS token from registered stages."""
        for stage_name in reversed(self.stage_order):
            state = self.token_registry.get(stage_name)
            if state and state.cls_token is not None:
                return state.cls_token
        return None
    
    def extract_cls_token(self, features: torch.Tensor, 
                         has_cls: bool) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Extract CLS token from features if present.
        
        Args:
            features: Input features
            has_cls: Whether features contain CLS token
            
        Returns:
            Tuple of (features_without_cls, cls_token)
        """
        if not has_cls:
            return features, None
        
        if self.config.cls_position == TokenPosition.FIRST:
            cls_token = features[:, 0:1, :]
            features_no_cls = features[:, 1:, :]
        elif self.config.cls_position == TokenPosition.LAST:
            cls_token = features[:, -1:, :]
            features_no_cls = features[:, :-1, :]
        else:
            return features, None
            
        return features_no_cls, cls_token
    
    def merge_tokens(self, main_features: torch.Tensor,
                    additional_features: torch.Tensor,
                    main_has_cls: bool = False,
                    additional_has_cls: bool = False) -> torch.Tensor:
        """
        Merge two sets of token features, handling CLS tokens appropriately.
        
        Args:
            main_features: Main token features
            additional_features: Additional token features to merge
            main_has_cls: Whether main features have CLS
            additional_has_cls: Whether additional features have CLS
            
        Returns:
            Merged features tensor
        """
        # Extract CLS tokens if present
        main_no_cls, main_cls = self.extract_cls_token(main_features, main_has_cls)
        add_no_cls, add_cls = self.extract_cls_token(additional_features, additional_has_cls)
        
        # Merge non-CLS tokens
        merged = torch.cat([main_no_cls, add_no_cls], dim=1)
        
        # Add back CLS token if needed
        if self.config.include_cls:
            # Prefer main CLS token, fallback to additional
            cls_to_use = main_cls if main_cls is not None else add_cls
            if cls_to_use is not None:
                merged = self._add_cls_token(merged, cls_to_use)
                
        return merged
    
    def get_stage_info(self, stage_name: str) -> Dict[str, Any]:
        """Get comprehensive information about a stage."""
        state = self.token_registry.get(stage_name)
        if state is None:
            return {}
            
        return {
            'shape': state.shape,
            'has_cls': state.has_cls,
            'has_indices': state.indices is not None,
            'has_selection_mask': state.selection_mask is not None,
            'has_token_scores': state.token_scores is not None,
            'num_tokens': state.shape[1] if state.shape else 0,
            'num_patches': (state.shape[1] - 1 if state.has_cls else state.shape[1]) 
                          if state.shape else 0
        }
    
    def clear_cache(self):
        """Clear internal caches."""
        self._index_cache.clear()
        
    def reset(self):
        """Reset the token manager to initial state."""
        self.token_registry.clear()
        self.stage_order.clear()
        self.clear_cache()
        logger.info("Token Manager reset")
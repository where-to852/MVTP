"""
Configuration & Strategy Manager

Manages pruning configuration, strategy instantiation, and execution.
"""

import logging
import os
from typing import Dict, Any, Optional, Tuple
import torch

from .config_loader import ConfigLoader
from .strategy_registry import StrategyRegistry

logger = logging.getLogger(__name__)


class AblationManager:
    """Singleton manager for token pruning configurations and strategies."""
    
    _instance = None
    _lock = False  # Re-entrancy guard
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(AblationManager, cls).__new__(cls)
        return cls._instance
    
    def __init__(self):
        if hasattr(self, '_initialized'):
            return
            
        self.config: Optional[Dict[str, Any]] = None
        self.selection_strategy = None
        self.clustering_strategy = None
        self.similarity_strategy = None
        self._initialized = False
        
        # Auto-initialize
        self.initialize()
    
    @classmethod
    def get_instance(cls):
        """Return the singleton manager instance."""
        return cls()
    
    def initialize(self, config_path: Optional[str] = None, force_reload: bool = False):
        """Initialize configuration and strategies."""
        if self._initialized and not force_reload:
            return
            
        if self._lock:
            logger.debug("Manager already initializing; skipping duplicate init.")
            return
            
        self._lock = True
        
        try:
            # 1. Load configuration
            self._load_config(config_path)
            
            # 2. Initialize strategy registry
            StrategyRegistry.initialize()
            
            # 3. Instantiate strategies
            self._initialize_strategies()
            
            self._initialized = True
            logger.info(f"Manager initialized (enabled={self.is_enabled()})")
            
        except Exception as e:
            logger.error(f"Manager initialization failed: {e}")
            self.config = ConfigLoader.get_default_config()
            self._initialized = False
        finally:
            self._lock = False
    
    def _load_config(self, config_path: Optional[str] = None):
        """Load configuration."""
        # Priority: explicit path > environment variable > default
        config = None
        
        if config_path:
            logger.info(f"Loading configuration from path: {config_path}")
            config = ConfigLoader.load_from_file(config_path)
            
        if config is None:
            logger.info("Loading configuration from environment")
            config = ConfigLoader.load_from_env()
            
        if config is None:
            config = ConfigLoader.get_default_config()
            logger.info("Using default baseline configuration (disabled)")
        else:
            if config.get('enabled', False):
                logger.info(f"Loaded configuration: {config.get('experiment_name', 'unknown')}")
            else:
                logger.warning("Configuration loaded with enabled=false (baseline mode)")
        
        self.config = config
        
        # Log active strategy configuration
        if self.config.get('enabled', False):
            exp_name = self.config.get('experiment_name', 'unknown')
            selection_method = self.config.get('selection', {}).get('method', 'unknown')
            clustering_method = self.config.get('clustering', {}).get('method', 'unknown')
            similarity_method = self.config.get('similarity', {}).get('method', 'unknown')
            logger.info(f"Config: {exp_name} | selection={selection_method} | clustering={clustering_method} | similarity={similarity_method}")
    
    def _initialize_strategies(self):
        """Instantiate configured strategies."""
        if not self.config or not self.config.get('enabled', False):
            self.selection_strategy = None
            self.clustering_strategy = None
            self.similarity_strategy = None
            return
        
        try:
            # Selection strategy
            selection_config = self.config.get('selection', {})
            selection_method = selection_config.get('method', 'original')
            selection_params = selection_config.get('params', {})
            
            self.selection_strategy = StrategyRegistry.get_selection_strategy(
                selection_method, **selection_params
            )
            
            # Clustering strategy
            clustering_config = self.config.get('clustering', {})
            clustering_method = clustering_config.get('method', 'original')
            clustering_params = clustering_config.get('params', {})
            
            self.clustering_strategy = StrategyRegistry.get_clustering_strategy(
                clustering_method, **clustering_params
            )
            
            # Similarity strategy
            similarity_config = self.config.get('similarity', {})
            similarity_method = similarity_config.get('method', 'original')
            similarity_params = similarity_config.get('params', {})
            
            self.similarity_strategy = StrategyRegistry.get_similarity_strategy(
                similarity_method, **similarity_params
            )
            
            logger.debug(f"Strategies ready: selection={selection_method}, clustering={clustering_method}, similarity={similarity_method}")
            
        except Exception as e:
            logger.error(f"Strategy initialization failed: {e}")
            self.selection_strategy = None
            self.clustering_strategy = None
            self.similarity_strategy = None
    
    def is_enabled(self) -> bool:
        """Return whether custom strategy overrides are enabled."""
        return (self.config is not None and 
                self.config.get('enabled', False) and 
                self._initialized)
    
    def apply_selection(self, cls_scores, leverage_scores=None, **kwargs) -> Tuple[torch.Tensor, float]:
        """Run the configured token selection strategy."""
        if not self.is_enabled() or self.selection_strategy is None:
            # Return None so caller falls back to baseline
            return None, None
            
        try:
            return self.selection_strategy.select_tokens(
                cls_scores, leverage_scores, **kwargs
            )
        except Exception as e:
            logger.error(f"Selection strategy failed: {e}")
            return None, None
    
    def apply_clustering(self, tokens, keys, **kwargs) -> torch.Tensor:
        """Run the configured token clustering strategy."""
        if not self.is_enabled() or self.clustering_strategy is None:
            # Return None so caller falls back to baseline
            return None
            
        try:
            return self.clustering_strategy.cluster_tokens(tokens, keys, **kwargs)
        except Exception as e:
            logger.error(f"Clustering strategy failed: {e}")
            return None
    
    def apply_similarity(self, image_features, text_features, **kwargs) -> torch.Tensor:
        """Run the configured similarity strategy."""
        if not self.is_enabled() or self.similarity_strategy is None:
            # Return None so caller falls back to baseline
            return None
            
        try:
            # Forward kwargs (including padding_mask) to strategy
            return self.similarity_strategy.compute_similarity(image_features, text_features, **kwargs)
        except Exception as e:
            logger.error(f"Similarity strategy failed: {e}")
            import traceback
            traceback.print_exc()
            return None
    
    def get_config(self) -> Dict[str, Any]:
        """Return active configuration dictionary."""
        return self.config.copy() if self.config else {}
    
    def get_experiment_name(self) -> str:
        """Return active experiment name."""
        if self.config:
            return self.config.get('experiment_name', 'unknown')
        return 'baseline'
    
    def get_threshold_multiplier(self) -> float:
        """Return threshold multiplier."""
        if self.config:
            return self.config.get('threshold_multiplier', 1.0)
        return 1.0
    
    
    def is_padding_mask_enabled(self) -> bool:
        """Return whether padding mask is enabled."""
        if self.config:
            return self.config.get('padding_mask', {}).get('enabled', False)
        return False
    
    def should_apply_padding_mask_in_similarity(self) -> bool:
        """Return whether padding mask is applied in similarity scoring."""
        if self.config:
            padding_config = self.config.get('padding_mask', {})
            return padding_config.get('enabled', False) and padding_config.get('apply_in_similarity', True)
        return False
    
    
    def reload_config(self, config_path: Optional[str] = None):
        """Reload configuration."""
        logger.info("Reloading configuration")
        self.initialize(config_path, force_reload=True)
    
    def reset(self):
        """Reset singleton manager state."""
        self.config = None
        self.selection_strategy = None
        self.clustering_strategy = None
        self.similarity_strategy = None
        self._initialized = False
        logger.info("Manager state reset")


# Global convenience accessor
def get_ablation_manager() -> AblationManager:
    """Return the global manager instance."""
    return AblationManager.get_instance()
"""
Strategy Registry

Manages registration and lookup of token pruning strategies.
"""

import logging
from typing import Dict, Type, Any
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class SelectionStrategy(ABC):
    """Abstract base class for token selection strategies."""
    
    @abstractmethod
    def select_tokens(self, cls_scores, leverage_scores=None, **kwargs):
        """Select tokens."""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Return strategy name."""
        pass


class ClusteringStrategy(ABC):
    """Abstract base class for token clustering strategies."""
    
    @abstractmethod
    def cluster_tokens(self, tokens, keys, **kwargs):
        """Cluster tokens."""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Return strategy name."""
        pass


class SimilarityStrategy(ABC):
    """Abstract base class for similarity strategies."""
    
    @abstractmethod
    def compute_similarity(self, image_features, text_features, **kwargs):
        """Compute similarity scores."""
        pass
    
    @abstractmethod
    def get_name(self) -> str:
        """Return strategy name."""
        pass


class StrategyRegistry:
    """Registry for available selection, clustering, and similarity strategies."""
    
    _selection_strategies: Dict[str, Type[SelectionStrategy]] = {}
    _clustering_strategies: Dict[str, Type[ClusteringStrategy]] = {}
    _similarity_strategies: Dict[str, Type[SimilarityStrategy]] = {}
    _initialized = False
    
    @classmethod
    def initialize(cls):
        """Register built-in strategies."""
        if cls._initialized:
            return

        try:
            from ablation_experiments.methods.selection_methods import (
                OriginalSelectionStrategy, MultiLayerClsSelectionStrategy,
            )
            from ablation_experiments.methods.clustering_methods import OriginalClusteringStrategy
            from ablation_experiments.methods.similarity_methods import OriginalSimilarityStrategy
            from ablation_experiments.methods.head_attention_similarity import HeadLevelAttentionSimilarity

            cls.register_selection_strategy("original", OriginalSelectionStrategy)
            cls.register_selection_strategy("multi_layer_cls", MultiLayerClsSelectionStrategy)
            cls.register_clustering_strategy("original", OriginalClusteringStrategy)
            cls.register_similarity_strategy("original", OriginalSimilarityStrategy)
            cls.register_similarity_strategy("head_level_attention", HeadLevelAttentionSimilarity)
            cls._initialized = True
            logger.info("Strategy registry initialized")
            
        except ImportError as e:
            logger.error(f"Failed to import strategy modules: {e}")
            logger.error("Run from the repository root or install the package with `pip install -e .`.")
            cls._initialized = False
    @classmethod
    def register_selection_strategy(cls, name: str, strategy_class: Type[SelectionStrategy]):
        """Register a selection strategy."""
        cls._selection_strategies[name] = strategy_class
        logger.debug(f"Registered selection strategy: {name}")
    
    @classmethod
    def register_clustering_strategy(cls, name: str, strategy_class: Type[ClusteringStrategy]):
        """Register a clustering strategy."""
        cls._clustering_strategies[name] = strategy_class
        logger.debug(f"Registered clustering strategy: {name}")
    
    @classmethod
    def register_similarity_strategy(cls, name: str, strategy_class: Type[SimilarityStrategy]):
        """Register a similarity strategy."""
        cls._similarity_strategies[name] = strategy_class
        logger.debug(f"Registered similarity strategy: {name}")
    
    @classmethod
    def get_selection_strategy(cls, name: str, **params) -> SelectionStrategy:
        """Instantiate a registered selection strategy."""
        if not cls._initialized:
            cls.initialize()
            
        if name not in cls._selection_strategies:
            logger.warning(f"Selection strategy not found: {name}; falling back to default")
            name = 'original'
            
        strategy_class = cls._selection_strategies[name]
        return strategy_class(**params)
    
    @classmethod
    def get_clustering_strategy(cls, name: str, **params) -> ClusteringStrategy:
        """Instantiate a registered clustering strategy."""
        if not cls._initialized:
            cls.initialize()
            
        if name not in cls._clustering_strategies:
            logger.warning(f"Clustering strategy not found: {name}; falling back to default")
            name = 'original'
            
        strategy_class = cls._clustering_strategies[name]
        return strategy_class(**params)
    
    @classmethod
    def get_similarity_strategy(cls, name: str, **params) -> SimilarityStrategy:
        """Instantiate a registered similarity strategy."""
        if not cls._initialized:
            cls.initialize()
            
        if name not in cls._similarity_strategies:
            logger.warning(f"Similarity strategy not found: {name}; falling back to default")
            name = 'original'
            
        strategy_class = cls._similarity_strategies[name]
        return strategy_class(**params)
    
    @classmethod
    def list_selection_strategies(cls) -> list:
        """List available selection strategies."""
        if not cls._initialized:
            cls.initialize()
        return list(cls._selection_strategies.keys())
    
    @classmethod
    def list_clustering_strategies(cls) -> list:
        """List available clustering strategies."""
        if not cls._initialized:
            cls.initialize()
        return list(cls._clustering_strategies.keys())
    
    @classmethod
    def list_similarity_strategies(cls) -> list:
        """List available similarity strategies."""
        if not cls._initialized:
            cls.initialize()
        return list(cls._similarity_strategies.keys())
    
    @classmethod
    def is_strategy_available(cls, strategy_type: str, name: str) -> bool:
        """Check whether a strategy is registered."""
        if not cls._initialized:
            cls.initialize()
            
        if strategy_type == 'selection':
            return name in cls._selection_strategies
        elif strategy_type == 'clustering':
            return name in cls._clustering_strategies
        elif strategy_type == 'similarity':
            return name in cls._similarity_strategies
        else:
            return False

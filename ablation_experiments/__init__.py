"""
MVTP Evaluation & Configuration Framework

Provides modular configuration management and pluggable token pruning strategies.
"""

__version__ = "1.0.0"
__author__ = "LLaVA Research Team"

from .core.ablation_manager import AblationManager
from .core.config_loader import ConfigLoader

__all__ = [
    'AblationManager',
    'ConfigLoader',
]
"""
Configuration Loader

Loads evaluation configurations from JSON files or environment variables.
"""

import json
import os
import logging
from typing import Dict, Any, Optional

# Ensure basic logging configuration
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ConfigLoader:
    """Loads and validates evaluation configuration dictionaries."""
    
    DEFAULT_CONFIG = {
        "enabled": False,
        "experiment_name": "baseline",
        "selection": {
            "method": "original",
            "params": {}
        },
        "clustering": {
            "method": "original", 
            "params": {}
        },
        "padding_mask": {
            "enabled": False,  # Enable padding mask
            "apply_in_similarity": True  # Apply mask during similarity scoring
        }
    }
    
    @classmethod
    def load_from_file(cls, config_path: str) -> Dict[str, Any]:
        """Load configuration from a JSON file."""
        try:
            if not os.path.isabs(config_path) and not os.path.exists(config_path):
                repository_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
                config_path = os.path.join(repository_root, config_path)

            if not os.path.exists(config_path):
                logger.warning(f"Configuration file not found: {config_path}")
                return None
                
            with open(config_path, 'r', encoding='utf-8') as f:
                config = json.load(f)
                
            # Validate and merge defaults
            validated_config = cls._validate_config(config)
            logger.info(f"Loaded configuration file: {config_path}")
            return validated_config
            
        except json.JSONDecodeError as e:
            logger.error(f"Invalid JSON in configuration file: {e}")
            return None
        except Exception as e:
            logger.error(f"Failed to load configuration file: {e}")
            return None
    
    @classmethod
    def load_from_env(cls) -> Optional[Dict[str, Any]]:
        """Load configuration from environment variables."""
        # Check ABLATION_CONFIG first
        config_path = os.getenv('ABLATION_CONFIG')
        if config_path:
            logger.info(f"Loading config from ABLATION_CONFIG: {config_path}")
            return cls.load_from_file(config_path)
        
        # Fallback to ABLATION_CONFIG_PATH
        config_path = os.getenv('ABLATION_CONFIG_PATH')
        if config_path:
            logger.info(f"Loading config from ABLATION_CONFIG_PATH: {config_path}")
            return cls.load_from_file(config_path)
        
        # Check inline environment variables
        env_config = cls._load_from_env_vars()
        if env_config:
            logger.info("Loading configuration directly from environment variables")
            return env_config
            
        logger.debug("No configuration environment variable found")
        return None
    
    @classmethod
    def _load_from_env_vars(cls) -> Optional[Dict[str, Any]]:
        """Build configuration from environment variables."""
        if not os.getenv('ABLATION_ENABLED'):
            return None
            
        config = {
            "enabled": os.getenv('ABLATION_ENABLED', 'false').lower() == 'true',
            "experiment_name": os.getenv('ABLATION_EXPERIMENT_NAME', 'env_config'),
            "selection": {
                "method": os.getenv('ABLATION_SELECTION_METHOD', 'original'),
                "params": {}
            },
            "clustering": {
                "method": os.getenv('ABLATION_CLUSTERING_METHOD', 'original'),
                "params": {}
            },
        }
        
        return cls._validate_config(config)
    
    @classmethod
    def get_default_config(cls) -> Dict[str, Any]:
        """Return a copy of the default configuration."""
        return cls.DEFAULT_CONFIG.copy()
    
    @classmethod
    def _validate_config(cls, config: Dict[str, Any]) -> Dict[str, Any]:
        """Validate configuration and fill missing defaults."""
        # Deep-merge with defaults
        validated = cls._deep_merge(cls.DEFAULT_CONFIG.copy(), config)
        
        # Validate required fields when enabled
        if validated.get('enabled', False):
            # Check required sections
            required_fields = ['selection', 'clustering']
            for field in required_fields:
                if field not in validated:
                    logger.warning(f"Configuration missing required field: {field}")
                    validated['enabled'] = False
                    break
        
        return validated
    
    @classmethod
    def _deep_merge(cls, base: Dict[str, Any], update: Dict[str, Any]) -> Dict[str, Any]:
        """Deep-merge two dictionaries."""
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                base[key] = cls._deep_merge(base[key], value)
            else:
                base[key] = value
        return base
    
    @classmethod
    def save_config(cls, config: Dict[str, Any], config_path: str) -> bool:
        """Save configuration to a JSON file."""
        try:
            os.makedirs(os.path.dirname(config_path), exist_ok=True)
            with open(config_path, 'w', encoding='utf-8') as f:
                json.dump(config, f, indent=2, ensure_ascii=False)
            logger.info(f"Configuration saved to: {config_path}")
            return True
        except Exception as e:
            logger.error(f"Failed to save configuration: {e}")
            return False
import logging

logger = logging.getLogger(__name__)


def parse_layer_selection(layers_config, total_layers=24):
    """
    Parse layer selection specification.
    
    Args:
        layers_config: layer selection specification
            - int: last n layers (e.g., 4 -> [20, 21, 22, 23])
            - list: mixed format
                - int: single layer index (e.g., 2)
                - [start, end]: inclusive range (e.g., [7, 10])
                - mixed: [2, [7, 10], 15]
                
    Returns:
        list: sorted list of layer indices
        
    Examples:
        4 -> [20, 21, 22, 23]
        [2, 5, 8] -> [2, 5, 8] 
        [[7, 10]] -> [7, 8, 9, 10]
        [2, [7, 10], 15] -> [2, 7, 8, 9, 10, 15]
    """
    if isinstance(layers_config, int):
        # Last n layers
        if layers_config <= 0:
            return []
        return list(range(max(0, total_layers - layers_config), total_layers))
    
    if isinstance(layers_config, list):
        selected_layers = set()
        
        for item in layers_config:
            if isinstance(item, int):
                # Single layer
                if 0 <= item < total_layers:
                    selected_layers.add(item)
                    
            elif isinstance(item, list) and len(item) == 2:
                # Inclusive range [start, end]
                start, end = item
                if start <= end and 0 <= start < total_layers and 0 <= end < total_layers:
                    selected_layers.update(range(start, end + 1))
                    
            else:
                raise ValueError(f"Invalid layer specification: {item}")
        
        return sorted(list(selected_layers))
    
    raise ValueError(f"Invalid layers config type: {type(layers_config)}")


def safe_parse_layer_selection(layers_config, total_layers=24, fallback=4):
    """Parse layer selection with fallback error handling."""
    try:
        result = parse_layer_selection(layers_config, total_layers)
        if not result:
            logger.warning(f"Empty layer selection {layers_config}, using fallback")
            return parse_layer_selection(fallback, total_layers)
        return result
    except Exception as e:
        logger.error(f"Failed to parse layer config {layers_config}: {e}")
        logger.info(f"Using fallback: last {fallback} layers")
        return parse_layer_selection(fallback, total_layers)

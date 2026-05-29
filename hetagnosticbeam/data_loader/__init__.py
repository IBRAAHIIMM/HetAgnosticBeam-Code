"""
Data loading module for HetAgnosticBeam.

This module provides utilities for loading and processing channel data
from various sources and formats.
"""

# Lazy loading for heavy modules to avoid TensorFlow imports at startup
class LazyDataLoader:
    """Lazy loading wrapper for data loader modules"""
    def __init__(self, module_path, class_name):
        self._module_path = module_path
        self._class_name = class_name
        self._class = None
    
    def __call__(self, *args, **kwargs):
        if self._class is None:
            module = __import__(self._module_path, fromlist=[self._class_name])
            self._class = getattr(module, self._class_name)
        return self._class(*args, **kwargs)
    
    def __getattr__(self, name):
        if self._class is None:
            module = __import__(self._module_path, fromlist=[self._class_name])
            self._class = getattr(module, self._class_name)
        return getattr(self._class, name)

# Create lazy instances for heavy modules
ChannelLoader = LazyDataLoader('hetagnosticbeam.data_loader.channel_loader', 'ChannelLoader')

# Light imports that don't use TensorFlow
from .path_loader import PathTracingDataLoader

# Convenience functions for commonly used imports
def get_channel_loader_functions():
    """Get channel loader functions - only imports when called"""
    from .channel_loader import (
        load_channel_data_flexible,
        generate_OFDM_channel,
        stack_orient_successive
    )
    return load_channel_data_flexible, generate_OFDM_channel, stack_orient_successive

__all__ = [
    "ChannelLoader",
    "PathTracingDataLoader",
    "get_channel_loader_functions",
] 
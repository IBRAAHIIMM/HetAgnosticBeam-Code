"""
HetAgnosticBeam - A heterogeneous agnostic beam selection framework
"""

import os
import sys

def setup_dev_path():
    """Add the project root to Python path for development"""
    # Get the directory where this package is located
    package_dir = os.path.dirname(os.path.abspath(__file__))
    # Get the project root (parent of package directory)
    project_root = os.path.dirname(package_dir)
    
    # Add to Python path if not already there
    if project_root not in sys.path:
        sys.path.insert(0, project_root)
        print(f"✓ Added {project_root} to Python path")
        return True
    else:
        print(f"✓ Project root already in Python path")
        return False

# Version info
__version__ = "3.0.0"
__author__ = "HetAgnosticBeam Project"
__description__ = "Heterogeneous Agnostic Beam Selection for Wireless Communication Systems"

# Lazy loading implementation
class LazyModule:
    """Lazy loading wrapper for modules to avoid heavy imports at startup"""
    def __init__(self, module_name):
        self._module_name = module_name
        self._module = None
    
    def __getattr__(self, name):
        if self._module is None:
            self._module = __import__(self._module_name, fromlist=[name])
        return getattr(self._module, name)
    
    def __dir__(self):
        if self._module is None:
            # Return a minimal set of attributes to avoid triggering import
            return ['__class__', '__delattr__', '__dict__', '__dir__', '__doc__', '__eq__', '__format__', '__ge__', '__getattr__', '__getattribute__', '__gt__', '__hash__', '__init__', '__init_subclass__', '__le__', '__lt__', '__module__', '__ne__', '__new__', '__reduce__', '__reduce_ex__', '__repr__', '__setattr__', '__sizeof__', '__str__', '__subclasshook__', '__weakref__', '_module', '_module_name']
        return dir(self._module)

# Create lazy module instances
config = LazyModule('hetagnosticbeam.config')
path_tracer = LazyModule('hetagnosticbeam.path_tracer')
data_processor = LazyModule('hetagnosticbeam.data_processor')
beam_signal = LazyModule('hetagnosticbeam.beam_signal')

# Only import sionna_offline when explicitly requested
# This is the heaviest module due to TensorFlow imports
def get_sionna_offline():
    """Get sionna_offline module - only imports when called"""
    return __import__('hetagnosticbeam.sionna_offline', fromlist=['*'])

def get_data_loader():
    """Get data_loader module - only imports when called"""
    return __import__('hetagnosticbeam.data_loader', fromlist=['*'])

def get_beampanel_selector():
    """Get beampanel_selector module - only imports when called"""
    return __import__('hetagnosticbeam.beampanel_selector', fromlist=['*'])

# Convenience function for commonly used imports
def get_trace_paths():
    """Get trace_paths function - only imports when called"""
    from .path_tracer import trace_paths
    return trace_paths

def get_path_tracing_config():
    """Get PathTracingConfig - only imports when called"""
    from .config.path_tracing import PathTracingConfig
    return PathTracingConfig

__all__ = [
    "config",
    "path_tracer",
    "data_processor",
    "beam_signal",
    "get_sionna_offline",
    "get_trace_paths",
    "get_path_tracing_config",
    "get_data_loader",
    "get_beampanel_selector",
    "setup_dev_path",
] 
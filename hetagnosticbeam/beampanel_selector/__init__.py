# Lazy loading for heavy modules to avoid TensorFlow imports at startup
class LazyBeamSelector:
    """Lazy loading wrapper for beam selector modules"""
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
CountBasedPredictor = LazyBeamSelector('hetagnosticbeam.beampanel_selector.static_pred_paths.path_predictors', 'CountBasedPredictor')
StaticHetAgnosticBeamSelector = LazyBeamSelector('hetagnosticbeam.beampanel_selector.static_pred_paths.beam_selector', 'StaticHetAgnosticBeamSelector')
TracedPathsBeamSelector = LazyBeamSelector('hetagnosticbeam.beampanel_selector.traced_paths.beam_selector', 'TracedPathsBeamSelector')
GenieAidedBeamSelector = LazyBeamSelector('hetagnosticbeam.beampanel_selector.genie.beam_selector', 'GenieAidedBeamSelector')
HierarchicalBeamSelector = LazyBeamSelector('hetagnosticbeam.beampanel_selector.hierarchical_search.beam_selector', 'HierarchicalBeamSelector')
BaselineBeamSelector = LazyBeamSelector('hetagnosticbeam.beampanel_selector.simple_nn.beam_selector', 'BaselineBeamSelector')

__all__ = [
    "CountBasedPredictor",
    "StaticHetAgnosticBeamSelector", 
    "TracedPathsBeamSelector",
    "GenieAidedBeamSelector",
    "HierarchicalBeamSelector",
    "BaselineBeamSelector"
]
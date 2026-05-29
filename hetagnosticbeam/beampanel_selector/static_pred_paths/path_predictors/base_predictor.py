from abc import ABC, abstractmethod
import numpy as np
import os
import pickle
from typing import Tuple, Optional, Dict, Any
from pathlib import Path

# Import experiment manager
try:
    from ....config.experiment_manager import ExperimentManager, create_experiment
except ImportError:
    # Fallback if experiment manager is not available
    ExperimentManager = None
    create_experiment = None


class BasePathPredictor(ABC):
    """
    Abstract base class for path predictors.
    
    This class defines the common interface that all path predictor implementations
    must follow. It provides a standardized way to train, predict, save, and load
    path prediction models.
    """
    
    def __init__(self, grid_size: int, L: int, dtrans_dim: int, **kwargs):
        """
        Initialize the base path predictor.
        
        Args:
            grid_size: Size of the angular grid (number of AoA/AoD bins)
            L: Maximum number of paths per user
            dtrans_dim: Dimension of the path vectors (transmission dimension)
            **kwargs: Additional predictor-specific parameters
        """
        self.grid_size = grid_size
        self.L = L
        self.dtrans_dim = dtrans_dim
        
        # Store additional parameters for saving/loading
        self.predictor_params = kwargs
        
        # Validate parameters
        self._validate_parameters()
    
    def _validate_parameters(self):
        """Validate initialization parameters."""
        if self.grid_size <= 0:
            raise ValueError("grid_size must be positive")
        if self.L <= 0:
            raise ValueError("L must be positive")
        if self.dtrans_dim <= 0:
            raise ValueError("dtrans_dim must be positive")
    
    @abstractmethod
    def train(self, UE_locations: np.ndarray, path_aoa: np.ndarray, 
              path_aod: np.ndarray, path_vectors: np.ndarray, **kwargs) -> Dict[str, Any]:
        """
        Train the path predictor model.
        
        Args:
            UE_locations: (num_users, 2) - User equipment locations [x, y]
            path_aoa: (num_users, L) - Angle of arrival indices for each path
            path_aod: (num_users, L) - Angle of departure indices for each path
            path_vectors: (num_users, L, dtrans_dim) - Complex path vectors
            **kwargs: Additional training parameters (epochs, batch_size, etc.)
            
        Returns:
            Dict containing training history and metrics
        """
        pass
    
    @abstractmethod
    def predict(self, UE_locations: np.ndarray, **kwargs) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Predict paths for given user locations.
        
        Args:
            UE_locations: (num_test_users, 2) - Test user equipment locations [x, y]
            **kwargs: Additional prediction parameters (debug, etc.)
            
        Returns:
            Tuple of (path_aoa_idx, path_aod_idx, path_vectors):
                - path_aoa_idx: (num_test_users, L) - Predicted AoA indices
                - path_aod_idx: (num_test_users, L) - Predicted AoD indices  
                - path_vectors: (num_test_users, L, dtrans_dim) - Predicted complex path vectors
        """
        pass
    
    @abstractmethod
    def save(self, filepath: str, model_name: str = "predictor") -> None:
        """
        Save the trained predictor to disk.
        
        Args:
            filepath: Path to directory where models will be saved
            model_name: Name for the saved model
        """
        pass
    
    @classmethod
    @abstractmethod
    def load(cls, filepath: str, model_name: str = "predictor") -> 'BasePathPredictor':
        """
        Load a trained predictor from disk.
        
        Args:
            filepath: Path to directory where models were saved
            model_name: Name of the saved model
            
        Returns:
            Loaded predictor instance
        """
        pass
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        Get information about the predictor model.
        
        Returns:
            Dictionary containing model information
        """
        return {
            'class_name': self.__class__.__name__,
            'grid_size': self.grid_size,
            'L': self.L,
            'dtrans_dim': self.dtrans_dim,
            'predictor_params': self.predictor_params
        }

    
    def _save_common_params(self, model_dir: str, model_name: str) -> None:
        """
        Save common parameters that all predictors should save.
        
        Args:
            model_dir: Directory to save parameters
            model_name: Name of the model
        """
        # Save common parameters
        params = {
            'grid_size': self.grid_size,
            'L': self.L,
            'dtrans_dim': self.dtrans_dim,
            'predictor_params': self.predictor_params,
            'model_name': model_name,
            'class_name': self.__class__.__name__
        }
        
        with open(os.path.join(model_dir, 'params.pkl'), 'wb') as f:
            pickle.dump(params, f)
    
    def _load_common_params(self, model_dir: str) -> Dict[str, Any]:
        """
        Load common parameters that all predictors should load.
        
        Args:
            model_dir: Directory to load parameters from
            
        Returns:
            Dictionary of loaded parameters
        """
        with open(os.path.join(model_dir, 'params.pkl'), 'rb') as f:
            params = pickle.load(f)
        
        # Validate that this is the correct class
        if params.get('class_name') != self.__class__.__name__:
            raise ValueError(f"Tried to load {params.get('class_name')} into {self.__class__.__name__}")
        
        return params
    
    def _create_model_directory(self, filepath: str, model_name: str) -> str:
        """
        Create model directory and return the path.
        
        Args:
            filepath: Base directory path
            model_name: Name of the model
            
        Returns:
            Path to the created model directory
        """
        os.makedirs(filepath, exist_ok=True)
        model_dir = os.path.join(filepath, model_name)
        os.makedirs(model_dir, exist_ok=True)
        return model_dir
    
    def create_experiment(self, experiment_name: str, description: str = "", 
                         base_dir: str = None) -> str:
        """
        Create a new experiment directory with proper structure and symlinks.
        
        Args:
            experiment_name: Name of the experiment
            description: Description of the experiment
            base_dir: Base directory for the project
            
        Returns:
            Path to the created experiment directory
        """
        if ExperimentManager is None:
            raise ImportError("ExperimentManager not available. Please install the experiment manager.")
        
        model_type = self.__class__.__name__.lower().replace('predictor', '')
        experiment_dir = create_experiment(
            experiment_name=experiment_name,
            model_type=model_type,
            description=description,
            base_dir=base_dir
        )
        
        # Store experiment directory for later use
        self.experiment_dir = experiment_dir
        self.experiment_id = Path(experiment_dir).name
        
        return experiment_dir
    
    def save_to_experiment(self, experiment_id: str = None) -> None:
        """
        Save the model to an existing experiment directory.
        
        Args:
            experiment_id: ID of the experiment (uses current experiment if None)
        """
        if experiment_id is None:
            if not hasattr(self, 'experiment_id'):
                raise ValueError("No experiment ID available. Call create_experiment() first.")
            experiment_id = self.experiment_id
        
        if ExperimentManager is None:
            raise ImportError("ExperimentManager not available. Please install the experiment manager.")
        
        manager = ExperimentManager()
        experiment_path = manager.get_experiment_path(experiment_id)
        
        if experiment_path is None:
            raise ValueError(f"Experiment {experiment_id} not found.")
        
        # Save to the model subdirectory
        model_dir = experiment_path / "model"
        self.save(str(model_dir), "predictor")
        
        # Update symlinks
        manager.create_symlinks(experiment_id)
        
        print(f"Model saved to experiment: {experiment_id}")
    
    def get_experiment_log_path(self, experiment_id: str = None) -> str:
        """
        Get the log file path for an experiment.
        
        Args:
            experiment_id: ID of the experiment (uses current experiment if None)
            
        Returns:
            Path to the log directory
        """
        if experiment_id is None:
            if not hasattr(self, 'experiment_id'):
                raise ValueError("No experiment ID available. Call create_experiment() first.")
            experiment_id = self.experiment_id
        
        if ExperimentManager is None:
            raise ImportError("ExperimentManager not available. Please install the experiment manager.")
        
        manager = ExperimentManager()
        experiment_path = manager.get_experiment_path(experiment_id)
        
        if experiment_path is None:
            raise ValueError(f"Experiment {experiment_id} not found.")
        
        return str(experiment_path / "logs")
    
    def get_experiment_plot_path(self, experiment_id: str = None) -> str:
        """
        Get the plot directory path for an experiment.
        
        Args:
            experiment_id: ID of the experiment (uses current experiment if None)
            
        Returns:
            Path to the plot directory
        """
        if experiment_id is None:
            if not hasattr(self, 'experiment_id'):
                raise ValueError("No experiment ID available. Call create_experiment() first.")
            experiment_id = self.experiment_id
        
        if ExperimentManager is None:
            raise ImportError("ExperimentManager not available. Please install the experiment manager.")
        
        manager = ExperimentManager()
        experiment_path = manager.get_experiment_path(experiment_id)
        
        if experiment_path is None:
            raise ValueError(f"Experiment {experiment_id} not found.")
        
        return str(experiment_path / "plots")
    
    def get_experiment_result_path(self, experiment_id: str = None) -> str:
        """
        Get the result directory path for an experiment.
        
        Args:
            experiment_id: ID of the experiment (uses current experiment if None)
            
        Returns:
            Path to the result directory
        """
        if experiment_id is None:
            if not hasattr(self, 'experiment_id'):
                raise ValueError("No experiment ID available. Call create_experiment() first.")
            experiment_id = self.experiment_id
        
        if ExperimentManager is None:
            raise ImportError("ExperimentManager not available. Please install the experiment manager.")
        
        manager = ExperimentManager()
        experiment_path = manager.get_experiment_path(experiment_id)
        
        if experiment_path is None:
            raise ValueError(f"Experiment {experiment_id} not found.")
        
        return str(experiment_path / "results")

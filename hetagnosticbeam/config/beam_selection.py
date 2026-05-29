from dataclasses import dataclass, field
from typing import List, Dict
import numpy as np
import os

@dataclass
class HetBeamPredictorConfig:

    # Data loading parameters
    traced_path_dir: str = os.path.join(os.path.abspath(os.path.curdir), "data","path_tracing","data_tr38901_scattered_seed_deneme_L_3_notresidual")
    file_pattern: str = r"pathtracing_trajectory_(\d+)_seed_(\d+)_multipanel_orient_(\d+)_(\d+)x(\d+)_(\d+)_(\d+).pickle"
    desired_trajectories: List[int] = field(default_factory=lambda: [1])
    desired_seeds: List[int] = field(default_factory=lambda: np.concatenate([np.arange(0,525),np.arange(540,578)]).tolist())
    desired_orientations: List[float] = field(default_factory=lambda: [0])
    desired_antenna_sizes: List[int] = field(default_factory=lambda: [3])

    # Path processing parameters
    path_matrix_decompose_method: str = "cholesky"
    grid_size: int = 120
    structuring_method: str = "kmeans"
    panel_sel_app: str="order"
    L_paths: int = 3
    dtrans_dim: int = 10


    # Data splitting parameters
    test_size: float = 0.2
    val_size: float = 0.1
    random_state: int = 42

    # Normalization parameters
    # For PathDataPreprocessor: expects (min, max) tuple format
    # x_range and y_range define the actual coordinate bounds
    x_range: tuple[float, float] = (66, 367)
    y_range: tuple[float, float] = (37, 220)
    
    keys_to_normalize = ["Rs_formatted"]  # , "channels", "ant_orientations", "Rs"],"UE_locations",
    normalization_types: Dict[str, str] = field(default_factory=lambda: {
        "UE_locations": "minmax",  # This will be ignored, uses deterministic normalization
        # "path_aoa_indices_structured": "standard",
        # "path_aod_indices_structured": "standard",
        "Rs_formatted": "l2_max_per_user"})


    # Model parameters
    # L_paths: int = 3
    stage1_epochs: int = 40 #40
    stage2_epochs: int = 50 #50 
    stage3_epochs: int = 40 #40
    stage1_model_type: str = "neural_network" #"xgboost"

    path_predictor_name: str = "HierarchicalGridPredictor" #"CountBasedPredictor","ImprovedCountBasedPredictor","HierarchicalGridPredictor","UpgradedHybridPredictor" EnhancedDeepSetsPredictor
    
    # ImprovedCountBasedPredictor specific parameters
    hidden_dim: int = 256
    num_residual_blocks: int = 3
    beam_width: int = 3
    use_beam_search: bool = True
    
    # HierarchicalGridPredictor specific parameters
    spatial_grid_size: int = 16          # Size of each spatial grid (16×16, was 10×10)
    num_levels: int = 2                  # Number of hierarchical levels (reduced from 3)
    use_location_in_stage2: bool = False # Whether Stage 2 uses location grids (experimental)

    ################## Output parameters for het agnostic predictor ##################
    # model_output_dir: str = os.path.join(
    #     os.path.sep, "home", "ibrahim", "Documents", "wsil_projects", "het_beam_project",
    #     "HetAgnosticBM", "current_project", "main_playground", "static_path_predictors_new")
    model_output_dir: str = os.path.join(os.path.abspath(os.path.curdir), "data","trained_models","static_path_predictors")

    # Model filename - matches what train_improved_predictor.py saves
    # For ImprovedCountBasedPredictor: use "CountBasedPredictor_improved"
    # For original CountBasedPredictor: use "CountBasedPredictor"
    model_filename: str = "HierarchicalGridPredictor"
    history_filename: str = "CountBasedPredictor"

    ################## Output parameters for baseline predictor ##################
    # baseline_model_output_dir: str = os.path.join(
    #     os.path.sep, "home", "ibrahim", "Documents", "wsil_projects", "het_beam_project",
    #     "HetAgnosticBM", "current_project", "main_playground", "baseline_predictors_new")

    baseline_model_output_dir: str = os.path.join(os.path.abspath(os.path.curdir), "data","trained_models","baseline_predictors")

    baseline_model_filename: str = "baseline_predictor"
    baseline_history_filename: str = "baseline_training_history.json"

    ##################### Parameters for hierarchical search ########################
    total_points: int = 10000
    levels: int = 2

    # Channel parameters
    num_orient: int = 3
    num_subcarriers: int = 64
    subcarrier_spacing: float = 30e3

    # Physical parameters
    Pt_per_sc_dBm: float = -11.144199392957368#-14.144199392957368 #-6.000000000000001
    Pn_per_sc_dBm: float = -119.22878745280337 #-107.97940008672037
    Nf_dBm: float = 10
    noise_power_dBm: float = -120
    speed_of_light: float = 3e8
    carrier_freq: float = 15e9

    # wavelength: float = field(init=False)
    ng: float = 2.5

    # Current antenna configuration (will be set during initialization)
    Nry: int = 3
    Nrz: int = 3
    Nty: int = 8
    Ntz: int = 8
    dy: float= 0.5
    dz: float= 0.5
    M_UE: int = 9
    M_BS: int = 64

    ue_codebook: str = "angle_limited" #angle limited or dft
    bs_codebook: str = "dft"

    #tx orient
    tx_orient: List[float] = field(default_factory=lambda: [1.816317485347746, 0.100316593075164, 0])

    rx_slant: float = 0 # vertical pol is slant = 0, horizontal  slant = np.pi/2
    tx_slant: float = 0

    rx_pattern: str = "tr38901"
    tx_pattern: str = "tr38901"

    signal_type: str = "SSB"

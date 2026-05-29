"""
Path tracing configuration module.

This module contains the configuration classes for path tracing operations.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple
import os
import numpy as np

@dataclass
class PathTracingConfig:
    # Base paths
    # base_path: str = "/home/ibrahim/Documents/wsil_projects/commag_project/channel_generation/channel_data_new/episode_trajectory_1_seed_4/"

        
    # Optimization parameters

    trajectory_seed_idx: int = 4
    slant_idx: int = 2
    is_slant: bool = False
    trajectory_idx: int = 1
    multi_panel_orient: int = 0

    # base_path: str = os.path.join(os.path.abspath(os.path.curdir),"data","channel",f"episode_trajectory_1_seed_{trajectory_seed_idx}") # \data\\channel\episode_trajectory_1_seed_2/"

    #base_path: str = os.path.join(r"/mnt/storage/ibrahim/commag_hetbeam_chanels/channel_data_backup/channel_data_new_directional",f"episode_trajectory_1_seed_{trajectory_seed_idx}") # \data\\channel\episode_trajectory_1_seed_2/"
    base_path: str = os.path.join(r"/mnt/storage/ibrahim/journal_channel_data/channels/",f"episode_trajectory_1_seed_{trajectory_seed_idx}") # \data\\channel\episode_trajectory_1_seed_2/"

    # Antenna configurations
    antenna_configs: List[Dict[str, int]] = field(default_factory=lambda: [
        {"Nry": 3, "Nrz": 3, "Nty": 8, "Ntz": 8, "M_UE": 9, "M_BS": 64},
        {"Nry": 5, "Nrz": 5, "Nty": 8, "Ntz": 8, "M_UE": 25, "M_BS": 64},
        {"Nry": 7, "Nrz": 7, "Nty": 8, "Ntz": 8, "M_UE": 49, "M_BS": 64}
    ])

    # Current antenna configuration (will be set dursing initialization)
    Nry: int = 3
    Nrz: int = 3
    Nty: int = 8
    Ntz: int = 8
    M_UE: int = 9
    M_BS: int = 64

    #tx orient
    tx_orient: List[float] = field(default_factory=lambda: [1.816317485347746, 0.100316593075164, 0])
    # Codebook types - removed Random and Learned as requested
    codebook_types: List[str] = field(default_factory=lambda: ["dft"])
    bs_codebook: str = "dft" # "dft" or "angle_limited"
    ue_codebook: str = "angle_limited" # "dft" or "angle_limited"

    # Channel parameters
    num_orient: int = 3
    num_subcarriers: int = 64
    subcarrier_spacing: float = 30e3

    # Physical parameters
    Pt_per_sc_dBm: float = -11.144199392957368 #-14.144199392957368 #-6.000000000000001
    Pn_per_sc_dBm: float = -107.97940008672037#-119.22878745280337 #-107.97940008672037
    Nf_dBm: float = 7
    noise_power_dBm: float = -120
    speed_of_light: float = 3e8
    carrier_freq: float = 15e9
    # wavelength: float = field(init=False)
    ng: float = 2.5

    # Antenna parameters
    dy: float = 0.5
    dz: float = 0.5

    # Selection strategies
    selection_strategies: List[str] = field(default_factory=lambda: ["best_beam", "order", "max_prob"])
    current_strategy: str = "best_beam"

    # Grid parameters
    # N_phi: int = 25
    # N_theta: int = 13
    # global_phi_grid: np.ndarray = field(init=False)
    # global_theta_grid: np.ndarray = field(init=False)


    seed: int = 543
    # Environment parameters
    bs_position: List[float] = field(default_factory=lambda: [230, 12.5, 15])
    x_range: List[int] = field(default_factory=lambda: [66, 367])
    y_range: List[int] = field(default_factory=lambda: [37, 220])
    no_of_panels: int = 3
    decouple_method: str = "best"

    # Training and testing configurations
    training_configs: List[Tuple[int, str]] = field(default_factory=lambda: [(0, "dft")])
    testing_configs: List[Tuple[int, str]] = field(default_factory=lambda: [(0, "dft")])

    # Beam selection methods
    beam_selection_methods: List[str] = field(default_factory=lambda: ["PASBeamSelection"])
    current_method: str = "PASBeamSelection"
    
    # Path tracing specific parameters
    L_paths: int = 3
    num_iter_tracing: int = 3
    angle_method: str = "Powell"
    data_type: str = "cir"
    optimize_paths_residual: bool = False
    signal_type: str = "SSB"

    rx_slant: float = 0
    rx_pattern: str = "tr38901"
    tx_slant: float = 0
    tx_pattern: str = "tr38901"
  

    def __post_init__(self):


        # self.base_path = os.path.join(
        #     os.path.abspath(os.path.curdir),
        #     "data", "channel"
        # )

        # self.base_path = r"/mnt/storage/ibrahim/commag_hetbeam_chanels/channel_data_backup/channel_data_new_directional"
        self.base_path = r"/mnt/storage/ibrahim/journal_channel_data/channels/"
        if self.is_slant:
            self.base_path = os.path.join(
                self.base_path,
                f"episode_trajectory_1_seed_{self.trajectory_seed_idx}",
                f"slantangle_{self.slant_idx}"
            )
        else:
            self.base_path = os.path.join(
                self.base_path,
                f"episode_trajectory_{self.trajectory_idx}_seed_{self.trajectory_seed_idx}"
            )

    def get_base_path(self):
        # base_path = os.path.join(
        #     os.path.abspath(os.path.curdir),
        #     "data", "channel"
        # )

        # base_path = r"/mnt/storage/ibrahim/commag_hetbeam_chanels/channel_data_backup/channel_data_new_directional"
        base_path = r"/mnt/storage/ibrahim/journal_channel_data/channels/"
        if self.is_slant:
            base_path = os.path.join(
                base_path,
                f"episode_trajectory_1_seed_{self.trajectory_seed_idx}",
                f"slantangle_{self.slant_idx}"
            )
        else:
            base_path = os.path.join(
                base_path,
                f"episode_trajectory_{self.trajectory_idx}_seed_{self.trajectory_seed_idx}"
            )
        self.base_path = base_path

        return self.base_path

    def get_channel_path(self, antenna_config_idx=None):

        self.base_path = self.get_base_path()
        """Get channel path for specified or current antenna configuration"""
        if antenna_config_idx is not None:
            config = self.get_antenna_config(antenna_config_idx)
            if config:
                return os.path.join(self.base_path, f"{config['Nrz']}x{config['Nry']}",f"multipanel_orient_{self.multi_panel_orient}")

        # Return path for current configuration if no index provided or index invalid
        return os.path.join(self.base_path, f"{self.Nrz}x{self.Nry}",f"multipanel_orient_{self.multi_panel_orient}")

    def get_output_path(self):
        """Get output path for processed data"""
        # Create a string representation of the training configs
        config_str = "_".join([f"{self.get_antenna_config(idx)['Nrz']}x{self.get_antenna_config(idx)['Nry']}_{ctype}"
                               for idx, ctype in self.training_configs])
        return f"pas_grids/{config_str}_trained_data.pickle"

    def get_model_path(self):
        """Get path for saving the trained model"""
        config_str = "_".join([f"{self.get_antenna_config(idx)['Nrz']}x{self.get_antenna_config(idx)['Nry']}_{ctype}"
                               for idx, ctype in self.training_configs])
        return f"models/{config_str}_model.json"

    def update_antenna_config(self, config_idx):
        """Update current antenna configuration"""
        if 0 <= config_idx < len(self.antenna_configs):
            config = self.antenna_configs[config_idx]
            self.Nry = config["Nry"]
            self.Nrz = config["Nrz"]
            self.Nty = config["Nty"]
            self.Ntz = config["Ntz"]
            self.M_UE = config["M_UE"]
            self.M_BS = config["M_BS"]
            return True
        return False

    def get_beam_selection_strategy(self):
        """Get current beam selection strategy"""
        return self.current_strategy

    def get_antenna_config(self, config_idx):
        """Get antenna configuration by index"""
        if 0 <= config_idx < len(self.antenna_configs):
            return self.antenna_configs[config_idx]
        return None


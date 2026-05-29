import os
import re
import pickle
import numpy as np

class PathTracingDataLoader:
    def __init__(self, traced_path_dir="."
                                        "/development/path_tracing_data/",
                 file_pattern=r"pathtracing_trajectory_(\d+)_seed_(\d+)_multipanel_orient_(\d+)_(\d+)x(\d+)_(\d+)_(\d+).pickle"):
        """
        Initialize the data loader.
        """
        self.data = []
        self.traced_path_dir = traced_path_dir
        self.file_pattern = file_pattern

    def load_data(self, desired_trajectories=None, desired_seeds=None,
                  desired_orientations=None, desired_antenna_sizes=None):
        """
        Loads data from files matching the pattern and multiple filters.

        Args:
            traced_path_dir: Directory containing the path tracing data files
            file_pattern: Regex pattern to match filenames
            desired_trajectories: List of trajectory IDs to include (None for all)
            desired_seeds: List of seed values to include (None for all)
            desired_orientations: List of orientation indices to include (None for all)
            desired_antenna_sizes: List of antenna sizes to include (None for all)
        """
        self.data = []  # Clear previous data
        path_filenames = os.listdir(self.traced_path_dir)
        for filename in path_filenames:
            matches = re.match(self.file_pattern, filename)
            if matches:
                trajectory_id = int(matches.group(1))
                seed = int(matches.group(2))
                orient_idx = int(matches.group(3))
                rx_ant_size = int(matches.group(4))
                timestep_start = int(matches.group(6))
                timestep_end = int(matches.group(7))

                # Check if file matches all specified filters
                trajectory_match = not desired_trajectories or trajectory_id in desired_trajectories
                seed_match = not desired_seeds or seed in desired_seeds
                orientation_match = not desired_orientations or orient_idx in desired_orientations
                antenna_match = not desired_antenna_sizes or rx_ant_size in desired_antenna_sizes

                if trajectory_match and seed_match and orientation_match and antenna_match:
                    # print(f"Loading file: {os.path.join(self.traced_path_dir, filename)}")
                    with open(os.path.join(self.traced_path_dir, filename), "rb") as f:
                        data_dict = pickle.load(f)
                        # Add a "seed" key: 1D numpy array of shape (num_users,)
                        # Use the shape of "UE_locations" to determine num_users
                        if "UE_locations" in data_dict:
                            num_users = data_dict["UE_locations"].shape[0]
                        elif "UE_ids" in data_dict:
                            num_users = data_dict["UE_ids"].shape[0]
                        elif "UE_timesteps" in data_dict:
                            num_users = data_dict["UE_timesteps"].shape[0]
                        else:
                            # Fallback: try to infer from any array in dict
                            num_users = None
                            for v in data_dict.values():
                                if isinstance(v, np.ndarray) and v.ndim > 0:
                                    num_users = v.shape[0]
                                    break
                        if num_users is not None:
                            data_dict["seed"] = np.full((num_users,), seed, dtype=int)
                        else:
                            # If we can't determine num_users, just put a scalar array
                            data_dict["seed"] = np.array([seed], dtype=int)
                        self.data.append(data_dict)
        return self.data


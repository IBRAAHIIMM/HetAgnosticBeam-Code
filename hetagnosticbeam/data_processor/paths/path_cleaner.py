import numpy as np
from ...path_tracer.coordinate_utils import polar2cartesian,cartesian2polar

class PathCleaner:
    """A class for cleaning and processing path data dictionaries."""

    def __init__(self, num_panels=3, snr_threshold=5, eigenvalue_threshold=-1e-1, rsrp_train_mse_target=0.0):
        """
        Initialize the path cleaner with cleaning parameters.

        Args:
            num_panels (int): Number of panels per user
            snr_threshold (float): Minimum SNR threshold in dB
            eigenvalue_threshold (float): Minimum eigenvalue threshold
            rsrp_train_mse_target (float): Target value to use for missing rsrp_train_mse
        """
        self.num_panels = num_panels
        self.snr_threshold = snr_threshold
        self.eigenvalue_threshold = eigenvalue_threshold
        self.rsrp_train_mse_target = rsrp_train_mse_target

    def clean_data_and_merge(self, data_list):
        """
        Clean a list of path dictionaries and merge them.

        Args:
            data_list (list): List of path dictionaries to clean

        Returns:
            dict: Cleaned and merged path dictionary
        """
        # Ensure all dictionaries have the rsrp_train_mse key
        for path_dict in data_list:
            if "rsrp_train_mse" not in path_dict:
                if "UE_locations" in path_dict:
                    num_users = path_dict["UE_locations"].shape[0]
                else:
                    raise ValueError("UE_locations key is required to infer number of users for rsrp_train_mse.")
                path_dict["rsrp_train_mse"] = [self.rsrp_train_mse_target] * num_users

        # Clean each dictionary in the list
        cleaned_data = [self._clean_single_path(path_dict) for path_dict in data_list]

        # Find all keys present in any cleaned dictionary
        all_keys = set()
        for d in cleaned_data:
            all_keys.update(d.keys())
        all_keys = list(all_keys)

        # For missing keys in any dict, fill with default values (zeros or empty arrays)
        for d in cleaned_data:
            for key in all_keys:
                if key not in d:
                    if key == "rsrp_train_mse":
                        if "UE_locations" in d:
                            num_users = d["UE_locations"].shape[0]
                        else:
                            num_users = 0
                        d[key] = np.array([self.rsrp_train_mse_target] * num_users).tolist()
                    # elif key == "UE_locations":
                    #     d[key] = np.zeros((0,))  # fallback
                    # else:
                    #     # Try to infer shape from other dicts
                    #     for ref_d in cleaned_data:
                    #         if key in ref_d:
                    #             shape = np.shape(ref_d[key])
                    #             d[key] = np.zeros(shape)
                    #             break

        # Merge all dictionaries
        merged_paths = {
            key: np.concatenate([path_dict[key] for path_dict in cleaned_data], axis=0)
            for key in all_keys
        }

        return merged_paths

    def _clean_single_path(self, path_dict):
        """
        Clean a single path dictionary.

        Args:
            path_dict (dict): Path dictionary to clean

        Returns:
            dict: Cleaned path dictionary
        """
        # Ensure rsrp_train_mse exists
        if "rsrp_train_mse" not in path_dict:
            if "UE_locations" in path_dict:
                num_users = path_dict["UE_locations"].shape[0]
            else:
                raise ValueError("UE_locations key is required to infer number of users for rsrp_train_mse.")
            path_dict["rsrp_train_mse"] = [self.rsrp_train_mse_target] * num_users

        # Clean low SNR paths
        path_dict = self._clean_low_snrs(path_dict)

        # Clean negative eigenvalues
        path_dict = self._remove_bad_negative_eigenvalues(path_dict)

        # Convert remaining negative eigenvalues to small positive values
        path_dict["Rs"] = self._convert_negative_eigenvalues_zero(path_dict["Rs"])

        return path_dict

    def _clean_low_snrs(self, path_dict):
        """Remove paths with SNR below threshold."""
        peak_snrs = np.array(path_dict["peak_snr"])
        indices = np.where(peak_snrs > self.snr_threshold)[0].tolist()

        return self._update_path_dictionary(path_dict, indices)

    def _remove_bad_negative_eigenvalues(self, path_dict):
        """Remove paths with eigenvalues below threshold."""
        Rs = path_dict["Rs"]
        num_users, L, d, d = Rs.shape

        indices_good_paths = []
        for n in range(num_users):
            min_eigs = [np.min(np.linalg.eigh(path_dict["Rs"][n][ell])[0])
                        for ell in range(L)]
            if np.min(min_eigs) >= self.eigenvalue_threshold:
                indices_good_paths.append(n)

        return self._update_path_dictionary(path_dict, indices_good_paths)

    def _convert_negative_eigenvalues_zero(self, Rs, set_value=1e-11):
        """Convert negative eigenvalues to small positive values."""
        num_users, L, d, d = Rs.shape
        Rs_reconst = []

        for n in range(num_users):
            Rs_reconst_n = []
            for ell in range(L):
                eigvals, eigvectors = np.linalg.eigh(Rs[n][ell])
                eigvals[eigvals < 0] = set_value
                Rs_reconst_n.append(eigvectors @ np.diag(eigvals) @ eigvectors.T.conj())
            Rs_reconst.append(np.array(Rs_reconst_n))

        return np.array(Rs_reconst)

    def _update_path_dictionary(self, path_dict, keep_indices):
        """Update dictionary keeping only specified indices."""
        updated_dict = {}
        for key in path_dict.keys():
            if key in ["channels", "ant_orientations"]:
                updated_dict[key] = np.vstack([
                    path_dict[key][idx * self.num_panels:(idx + 1) * self.num_panels]
                    for idx in keep_indices
                ])
            else:
                updated_dict[key] = np.array([path_dict[key][idx] for idx in keep_indices])

        return updated_dict

    @staticmethod
    def bring_polar_angles_back(path_dict,path_angle_keys=["path_aoa","path_aod"]):
        """Convert polar angles back to cartesian coordinates and convert back to polar coordinates to get the correct range."""

        for path_key in path_angle_keys:

            path_angles = path_dict[path_key]
            num_user, L, _ = path_angles.shape

            path_angles_correct_range = []
            for ue in range(num_user):
                cart = polar2cartesian(np.hstack([np.ones((L, 1)), path_angles[ue]]))
                path_angle_back = cartesian2polar(cart)[:, 1:]
                path_angles_correct_range.append(path_angle_back)

            path_dict[path_key] = np.array(path_angles_correct_range)

        return path_dict
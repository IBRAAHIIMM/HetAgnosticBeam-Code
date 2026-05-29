import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from typing import Dict, List, Tuple, Optional, Union


class PathDataPreprocessor:
    """
    A class for preparing data before neural network training.
    Handles data splitting and normalization.
    """

    def __init__(self,
                 test_size: float = 0.2,
                 val_size: float = 0.2,
                 random_state: int = 42,
                 num_panels: int = 3,
                 x_range: float = 100.0,
                 y_range: float = 100.0):
        """
        Initialize the data preparator.

        Args:
            test_size (float): Proportion of data to use for testing
            val_size (float): Proportion of remaining data to use for validation
            random_state (int): Random seed for reproducibility
            num_panels (int): Number of panels per user (for special key handling)
            x_range (float): Range for x-coordinate normalization (UE_locations[:, 0] / x_range)
            y_range (float): Range for y-coordinate normalization (UE_locations[:, 1] / y_range)
        """
        self.test_size = test_size
        self.val_size = val_size
        self.random_state = random_state
        self.num_panels = num_panels
        self.x_range = x_range
        self.y_range = y_range

        # Normalization parameters (will be set by determine_normalizations)
        self.normalization_params = {}
        self.scalers = {}

    def split_data(self, path_dict: Dict[str, np.ndarray]) -> Tuple[Dict, Dict, Dict]:
        """
        Split the path_dict into train, test, and validation dictionaries.

        Args:
            path_dict (dict): Input path dictionary

        Returns:
            tuple: (train_path_dict, test_path_dict, val_path_dict)
        """
        # Get the number of users from UE_locations key
        if "UE_locations" not in path_dict:
            raise ValueError("UE_locations key is required to determine number of users")

        num_users = path_dict["UE_locations"].shape[0]

        # Create indices for splitting
        indices = np.arange(num_users)

        # First split: separate test set
        train_val_indices, test_indices = train_test_split(
            indices,
            test_size=self.test_size,
            random_state=self.random_state
        )

        # Second split: separate validation set from remaining data
        train_indices, val_indices = train_test_split(
            train_val_indices,
            test_size=self.val_size,
            random_state=self.random_state
        )

        # Create the split dictionaries
        train_path_dict = self._update_path_dictionary(path_dict, train_indices)
        test_path_dict = self._update_path_dictionary(path_dict, test_indices)
        val_path_dict = self._update_path_dictionary(path_dict, val_indices)

        return train_path_dict, test_path_dict, val_path_dict

    def _update_path_dictionary(self, path_dict: Dict[str, np.ndarray],
                                keep_indices: List[int]) -> Dict[str, np.ndarray]:
        """
        Update dictionary keeping only specified indices.

        Args:
            path_dict (dict): Original path dictionary
            keep_indices (list): Indices to keep

        Returns:
            dict: Updated path dictionary with only specified indices
        """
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

    def determine_normalizations(self,
                                 keys_to_normalize: List[str],
                                 normalization_types: Optional[Dict[str, str]] = None) -> None:
        """
        Determine normalization parameters for specified keys.

        Args:
            keys_to_normalize (list): List of keys to normalize
            normalization_types (dict, optional): Dictionary mapping keys to normalization types.
                Supported types: 'standard', 'minmax', 'robust', 'l2_max_per_user' (for Rs_formatted).
                Note: UE_locations uses deterministic normalization regardless of specified type.
        """
        if normalization_types is None:
            normalization_types = {key: 'standard' for key in keys_to_normalize}

        self.normalization_params = {}
        self.scalers = {}

        for key in keys_to_normalize:
            if key == "UE_locations":
                # Special deterministic normalization for UE_locations
                self.normalization_params[key] = {
                    'type': 'deterministic',
                    'fitted': False,
                    'x_range': self.x_range,
                    'y_range': self.y_range
                }
                # No scaler needed for deterministic normalization
            elif key == "Rs_formatted":
                # Special L2 norm-based normalization for Rs_formatted
                norm_type = normalization_types.get(key, 'l2_max_per_user')
                if norm_type == 'l2_max_per_user':
                    self.normalization_params[key] = {
                        'type': 'l2_max_per_user',
                        'fitted': False
                    }
                else:
                    # Fall back to standard sklearn scaler for other types
                    if norm_type == 'standard':
                        self.scalers[key] = StandardScaler()
                    elif norm_type == 'minmax':
                        self.scalers[key] = MinMaxScaler()
                    elif norm_type == 'robust':
                        self.scalers[key] = RobustScaler()
                    else:
                        raise ValueError(f"Unsupported normalization type for Rs_formatted: {norm_type}")

                    self.normalization_params[key] = {
                        'type': norm_type,
                        'fitted': False
                    }
            else:
                # Use sklearn scalers for other keys
                norm_type = normalization_types.get(key, 'standard')

                if norm_type == 'standard':
                    self.scalers[key] = StandardScaler()
                elif norm_type == 'minmax':
                    self.scalers[key] = MinMaxScaler()
                elif norm_type == 'robust':
                    self.scalers[key] = RobustScaler()
                else:
                    raise ValueError(f"Unsupported normalization type: {norm_type}")

                self.normalization_params[key] = {
                    'type': norm_type,
                    'fitted': False
                }

    def fit_normalizations(self, train_data: Dict[str, np.ndarray]) -> None:
        """
        Fit normalization scalers using ONLY training data to prevent data leakage.
        For UE_locations, uses deterministic normalization (no fitting needed).
        For Rs_formatted with l2_max_per_user, stores max norms per user.

        Args:
            train_data (dict): Training data dictionary (used for fitting scalers)
        """
        for key in self.normalization_params.keys():
            if key == "UE_locations":
                # UE_locations uses deterministic normalization - no fitting needed
                self.normalization_params[key]['fitted'] = True
                self.normalization_params[key]['original_shape'] = train_data[key].shape
            elif key == "Rs_formatted" and self.normalization_params[key]['type'] == 'l2_max_per_user':
                # Store max L2 norms for each user in training data
                data = train_data[key]
                if len(data.shape) != 3:
                    raise ValueError(f"Rs_formatted should have shape (num_users, L, dtrans), got {data.shape}")

                # Calculate L2 norms for each user's L vectors
                l2_norms = np.linalg.norm(data, axis=2)  # Shape: (num_users, L)
                max_norms_per_user = np.max(l2_norms, axis=1)  # Shape: (num_users,)

                self.normalization_params[key]['fitted'] = True
                self.normalization_params[key]['original_shape'] = data.shape
                self.normalization_params[key]['max_norms_per_user'] = max_norms_per_user
                self.normalization_params[key]['global_max_norm'] = np.max(max_norms_per_user)

            elif key in train_data and key in self.scalers:
                # Use sklearn scalers for other keys
                scaler = self.scalers[key]
                data = train_data[key]
                original_shape = data.shape

                if len(original_shape) > 2:
                    # Flatten for fitting, then reshape back
                    data_reshaped = data.reshape(original_shape[0], -1)
                    scaler.fit(data_reshaped)
                else:
                    scaler.fit(data)

                self.normalization_params[key]['fitted'] = True
                self.normalization_params[key]['original_shape'] = original_shape

    def normalize_data(self, data_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Apply normalization to data dictionary using pre-fitted scalers.
        This method can be used on train, test, or validation data.
        For UE_locations, applies deterministic normalization: x/x_range, y/y_range.
        For Rs_formatted with l2_max_per_user, applies L2 norm-based normalization.

        Args:
            data_dict (dict): Data dictionary to normalize

        Returns:
            dict: Normalized data dictionary
        """
        normalized_dict = {}

        for key, value in data_dict.items():
            if key == "UE_locations" and self.normalization_params.get(key, {}).get('fitted', False):
                # Special deterministic normalization for UE_locations
                normalized_locations = value.copy()
                normalized_locations[:, 0] = value[:, 0] / self.x_range  # x coordinate
                normalized_locations[:, 1] = value[:, 1] / self.y_range  # y coordinate
                # Keep z coordinate unchanged (if it exists)
                normalized_dict[key] = normalized_locations

            elif key == "Rs_formatted" and self.normalization_params.get(key, {}).get('fitted', False):
                norm_type = self.normalization_params[key]['type']

                if norm_type == 'l2_max_per_user':
                    # Apply L2 norm-based normalization
                    normalized_dict[key] = self._normalize_rs_formatted_l2_max(value, key)
                else:
                    # Use sklearn scalers for other types
                    scaler = self.scalers[key]
                    original_shape = self.normalization_params[key]['original_shape']

                    if len(original_shape) > 2:
                        # Reshape, normalize, then reshape back
                        value_reshaped = value.reshape(original_shape[0], -1)
                        normalized_reshaped = scaler.transform(value_reshaped)
                        normalized_dict[key] = normalized_reshaped.reshape(original_shape)
                    else:
                        normalized_dict[key] = scaler.transform(value)

            elif key in self.scalers and self.normalization_params.get(key, {}).get('fitted', False):
                # Use sklearn scalers for other keys
                scaler = self.scalers[key]
                original_shape = self.normalization_params[key]['original_shape']

                if len(original_shape) > 2:
                    # Reshape, normalize, then reshape back
                    value_reshaped = value.reshape(original_shape[0], -1)
                    normalized_reshaped = scaler.transform(value_reshaped)
                    normalized_dict[key] = normalized_reshaped.reshape(original_shape)
                else:
                    normalized_dict[key] = scaler.transform(value)
            else:
                # Keep original if not in normalization list or not fitted
                normalized_dict[key] = value

        return normalized_dict

    def _normalize_rs_formatted_l2_max(self, data: np.ndarray, key: str) -> np.ndarray:
        """
        Apply L2 norm-based normalization to Rs_formatted data.

        Args:
            data (np.ndarray): Input data with shape (num_users, L, dtrans)
            key (str): Key name for accessing normalization parameters

        Returns:
            np.ndarray: Normalized data with same shape
        """
        if len(data.shape) != 3:
            raise ValueError(f"Rs_formatted should have shape (num_users, L, dtrans), got {data.shape}")

        num_users, L, dtrans = data.shape
        normalized_data = data.copy()

        # Calculate L2 norms for each user's L vectors
        l2_norms = np.linalg.norm(data, axis=2)  # Shape: (num_users, L)

        # For each user, scale all L vectors by the max norm for that user
        for user_idx in range(num_users):
            max_norm = np.max(l2_norms[user_idx])
            if max_norm > 0:  # Avoid division by zero
                normalized_data[user_idx] = data[user_idx] / max_norm

        return normalized_data

    def inverse_normalize_data(self, data_dict: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """
        Inverse transform normalized data back to original scale.
        For UE_locations, applies inverse deterministic normalization: x*x_range, y*y_range.
        For Rs_formatted with l2_max_per_user, applies inverse L2 norm-based normalization.

        Args:
            data_dict (dict): Normalized data dictionary

        Returns:
            dict: Inverse normalized data dictionary
        """
        inverse_normalized_dict = {}

        for key, value in data_dict.items():
            if key == "UE_locations" and self.normalization_params.get(key, {}).get('fitted', False):
                # Special inverse deterministic normalization for UE_locations
                inverse_locations = value.copy()
                inverse_locations[:, 0] = value[:, 0] * self.x_range  # x coordinate
                inverse_locations[:, 1] = value[:, 1] * self.y_range  # y coordinate
                # Keep z coordinate unchanged (if it exists)
                inverse_normalized_dict[key] = inverse_locations

            elif key == "Rs_formatted" and self.normalization_params.get(key, {}).get('fitted', False):
                norm_type = self.normalization_params[key]['type']

                if norm_type == 'l2_max_per_user':
                    # Apply inverse L2 norm-based normalization
                    inverse_normalized_dict[key] = self._inverse_normalize_rs_formatted_l2_max(value, key)
                else:
                    # Use sklearn scalers for other types
                    scaler = self.scalers[key]
                    original_shape = self.normalization_params[key]['original_shape']

                    if len(original_shape) > 2:
                        # Reshape, inverse transform, then reshape back
                        value_reshaped = value.reshape(original_shape[0], -1)
                        inverse_reshaped = scaler.inverse_transform(value_reshaped)
                        inverse_normalized_dict[key] = inverse_reshaped.reshape(original_shape)
                    else:
                        inverse_normalized_dict[key] = scaler.inverse_transform(value)

            elif key in self.scalers and self.normalization_params.get(key, {}).get('fitted', False):
                # Use sklearn scalers for other keys
                scaler = self.scalers[key]
                original_shape = self.normalization_params[key]['original_shape']

                if len(original_shape) > 2:
                    # Reshape, inverse transform, then reshape back
                    value_reshaped = value.reshape(original_shape[0], -1)
                    inverse_reshaped = scaler.inverse_transform(value_reshaped)
                    inverse_normalized_dict[key] = inverse_reshaped.reshape(original_shape)
                else:
                    inverse_normalized_dict[key] = scaler.inverse_transform(value)
            else:
                # Keep original if not in normalization list or not fitted
                inverse_normalized_dict[key] = value

        return inverse_normalized_dict

    def _inverse_normalize_rs_formatted_l2_max(self, data: np.ndarray, key: str) -> np.ndarray:
        """
        Apply inverse L2 norm-based normalization to Rs_formatted data.

        Args:
            data (np.ndarray): Normalized data with shape (num_users, L, dtrans)
            key (str): Key name for accessing normalization parameters

        Returns:
            np.ndarray: Inverse normalized data with same shape
        """
        if len(data.shape) != 3:
            raise ValueError(f"Rs_formatted should have shape (num_users, L, dtrans), got {data.shape}")

        num_users, L, dtrans = data.shape
        inverse_normalized_data = data.copy()

        # Get the max norms that were used for normalization
        max_norms_per_user = self.normalization_params[key]['max_norms_per_user']

        # For each user, scale back by the max norm for that user
        for user_idx in range(num_users):
            max_norm = max_norms_per_user[user_idx]
            inverse_normalized_data[user_idx] = data[user_idx] * max_norm

        return inverse_normalized_data

    def prepare_data(self,
                     path_dict: Dict[str, np.ndarray],
                     keys_to_normalize: List[str],
                     normalization_types: Optional[Dict[str, str]] = None) -> Tuple[Dict, Dict, Dict]:
        """
        Complete data preparation pipeline: split and normalize data.
        IMPORTANT: Normalization is fitted on training data only to prevent data leakage.

        Args:
            path_dict (dict): Input path dictionary
            keys_to_normalize (list): Keys to normalize
            normalization_types (dict, optional): Normalization types for each key

        Returns:
            tuple: (train_data, test_data, val_data) - all normalized using training-based parameters
        """
        # Step 1: Split the data first
        train_data, test_data, val_data = self.split_data(path_dict)

        # Step 2: Determine normalization types and create scalers
        self.determine_normalizations(keys_to_normalize, normalization_types)

        # Step 3: Fit normalizations using ONLY training data
        self.fit_normalizations(train_data)

        # Step 4: Apply normalizations to all splits using the fitted parameters
        train_data_normalized = self.normalize_data(train_data)
        test_data_normalized = self.normalize_data(test_data)
        val_data_normalized = self.normalize_data(val_data)

        return train_data_normalized, test_data_normalized, val_data_normalized


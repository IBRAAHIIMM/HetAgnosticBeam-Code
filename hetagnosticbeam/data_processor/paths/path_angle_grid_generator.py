import numpy as np
from sklearn.cluster import KMeans
from .utils import FibonacciAngleGrid


class PathAngleGridGenerator:
    """
    A class for structuring path angles (AOA and AOD) using different grid methods.
    Supports fixed Fibonacci grid, data-driven KMeans clustering, and no structure option.
    """

    def __init__(self, method='fibonacci', num_clusters=8, num_fibonacci_points=1000):
        """
        Initialize the path angle structurer.

        Args:
            method (str): 'fibonacci', 'kmeans', or 'no_structure' for grid generation method
            num_clusters (int): Number of cluster centers for quantization
            num_fibonacci_points (int): Number of points for Fibonacci sphere generation
        """
        self.method = method
        self.num_clusters = num_clusters
        self.num_fibonacci_points = num_fibonacci_points
        self.grid_centers = None
        self.grid_az_el = None

    def fit(self, aoa_data=None, aod_data=None):
        """
        Fit the structurer to data or generate fixed grid.

        Args:
            aoa_data (np.ndarray): AOA data of shape (N, L, 2) with [azimuth, elevation]
            aod_data (np.ndarray): AOD data of shape (N, L, 2) with [azimuth, elevation]
        """
        if self.method == 'fibonacci':
            self._generate_fibonacci_grid()
        elif self.method == 'kmeans':
            if aoa_data is None or aod_data is None:
                raise ValueError("AOA and AOD data required for KMeans method")
            self._generate_kmeans_grid(aoa_data, aod_data)
        elif self.method == 'no_structure':
            # No grid needed for no_structure method
            pass
        else:
            raise ValueError(f"Unknown method: {self.method}. Use 'fibonacci', 'kmeans', or 'no_structure'")

    def _generate_fibonacci_grid(self):
        """Generate fixed grid using Fibonacci sphere method."""
        fib_grid = FibonacciAngleGrid(
            num_points=self.num_fibonacci_points,
            num_clusters=self.num_clusters
        )
        self.grid_az_el = fib_grid.get_angular_grid()
        self.grid_centers = fib_grid.get_cartesian_centers()

    def _generate_kmeans_grid(self, aoa_data, aod_data):
        """Generate data-driven grid using KMeans clustering."""
        # Reshape data from (N, L, 2) to (N*L, 2) for clustering
        aoa_reshaped = aoa_data.reshape(-1, 2)
        aod_reshaped = aod_data.reshape(-1, 2)

        # Combine AOA and AOD data
        combined_data = np.vstack([aoa_reshaped, aod_reshaped])

        # Convert to cartesian coordinates for clustering
        cartesian_data = self._angles_to_cartesian(combined_data)

        # Perform KMeans clustering
        kmeans = KMeans(n_clusters=self.num_clusters, random_state=42)
        cluster_labels = kmeans.fit_predict(cartesian_data)

        # Get cluster centers and normalize them
        self.grid_centers = kmeans.cluster_centers_
        self.grid_centers = self.grid_centers / np.linalg.norm(self.grid_centers, axis=1)[:, np.newaxis]

        # Convert centers back to angles
        self.grid_az_el = self._cartesian_to_angles(self.grid_centers)

    def structure_angles(self, aoa_data, aod_data):
        """
        Structure AOA and AOD angles to the nearest grid points.

        Args:
            aoa_data (np.ndarray): AOA data of shape (N, L, 2) with [azimuth, elevation]
            aod_data (np.ndarray): AOD data of shape (N, L, 2) with [azimuth, elevation]

        Returns:
            tuple: (structured_aoa, structured_aod, aoa_indices, aod_indices)
        """
        if self.method == 'no_structure':
            # Return original angles without any structuring
            original_shape = aoa_data.shape
            aoa_indices = np.full(original_shape[:2], None, dtype=object)  # (N, L)
            aod_indices = np.full(original_shape[:2], None, dtype=object)  # (N, L)
            return aoa_data.copy(), aod_data.copy(), aoa_indices, aod_indices

        if self.grid_centers is None:
            raise ValueError("Grid not initialized. Call fit() first.")

        # Store original shapes
        original_shape = aoa_data.shape

        # Reshape data from (N, L, 2) to (N*L, 2) for processing
        aoa_reshaped = aoa_data.reshape(-1, 2)
        aod_reshaped = aod_data.reshape(-1, 2)

        # Convert angles to cartesian coordinates
        aoa_cartesian = self._angles_to_cartesian(aoa_reshaped)
        aod_cartesian = self._angles_to_cartesian(aod_reshaped)

        # Find nearest grid points
        aoa_indices = self._find_nearest_grid_points(aoa_cartesian)
        aod_indices = self._find_nearest_grid_points(aod_cartesian)

        # Get structured angles
        structured_aoa = self.grid_az_el[aoa_indices]
        structured_aod = self.grid_az_el[aod_indices]

        # Reshape back to original shape (N, L, 2)
        structured_aoa = structured_aoa.reshape(original_shape)
        structured_aod = structured_aod.reshape(original_shape)
        aoa_indices = aoa_indices.reshape(original_shape[:2])  # (N, L)
        aod_indices = aod_indices.reshape(original_shape[:2])  # (N, L)

        return structured_aoa, structured_aod, aoa_indices, aod_indices

    def _angles_to_cartesian(self, angles):
        """
        Convert azimuth-elevation angles to cartesian coordinates.

        Args:
            angles (np.ndarray): Shape (N, 2) with [azimuth, elevation] in radians

        Returns:
            np.ndarray: Shape (N, 3) with [x, y, z] coordinates
        """
        azimuth, elevation = angles[:, 0], angles[:, 1]

        x = np.sin(elevation) * np.cos(azimuth)
        y = np.sin(elevation) * np.sin(azimuth)
        z = np.cos(elevation)

        return np.column_stack((x, y, z))

    def _cartesian_to_angles(self, cartesian):
        """
        Convert cartesian coordinates to azimuth-elevation angles.

        Args:
            cartesian (np.ndarray): Shape (N, 3) with [x, y, z] coordinates

        Returns:
            np.ndarray: Shape (N, 2) with [azimuth, elevation] in radians
        """
        x, y, z = cartesian[:, 0], cartesian[:, 1], cartesian[:, 2]

        azimuth = np.arctan2(y, x)
        r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
        elevation = np.arccos(z / r)

        return np.column_stack((azimuth, elevation))

    def _find_nearest_grid_points(self, cartesian_points):
        """
        Find the nearest grid points using chordal distance.

        Args:
            cartesian_points (np.ndarray): Shape (N, 3) with cartesian coordinates

        Returns:
            np.ndarray: Indices of nearest grid points
        """
        # Compute chordal distances
        distances = 2 - 2 * np.dot(cartesian_points, self.grid_centers.T)
        return np.argmin(distances, axis=1)

    def assign_angles_to_grid(self, angles):
        """
        Assign continuous azimuth-elevation angles to the nearest grid centers.

        Args:
            angles (np.ndarray): Array with final dimension [azimuth, elevation] in radians

        Returns:
            np.ndarray: Grid-center indices with shape matching angles.shape[:-1]
        """
        if self.method == 'no_structure':
            raise ValueError("No grid exists for 'no_structure' method")

        if self.grid_centers is None:
            raise ValueError("Grid not initialized. Call fit() first.")

        angles = np.asarray(angles)
        if angles.shape[-1] != 2:
            raise ValueError("angles must have final dimension of size 2: [azimuth, elevation]")

        flat_angles = angles.reshape(-1, 2)
        cartesian_points = self._angles_to_cartesian(flat_angles)
        return self._find_nearest_grid_points(cartesian_points).reshape(angles.shape[:-1])

    def assign_cartesian_to_grid(self, cartesian_points):
        """
        Assign cartesian unit-sphere points to the nearest grid centers.

        Args:
            cartesian_points (np.ndarray): Array with final dimension [x, y, z]

        Returns:
            np.ndarray: Grid-center indices with shape matching cartesian_points.shape[:-1]
        """
        if self.method == 'no_structure':
            raise ValueError("No grid exists for 'no_structure' method")

        if self.grid_centers is None:
            raise ValueError("Grid not initialized. Call fit() first.")

        cartesian_points = np.asarray(cartesian_points)
        if cartesian_points.shape[-1] != 3:
            raise ValueError("cartesian_points must have final dimension of size 3: [x, y, z]")

        flat_points = cartesian_points.reshape(-1, 3)
        norms = np.linalg.norm(flat_points, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("cartesian_points contains zero-length vectors")

        normalized_points = flat_points / norms
        return self._find_nearest_grid_points(normalized_points).reshape(cartesian_points.shape[:-1])

    def get_fibonacci_region_samples(self, num_points=None):
        """
        Generate dense sphere samples and assign each sample to the nearest grid center.

        This is useful for visualizing the approximate Voronoi regions induced by
        the angle grid on a unit sphere.

        Args:
            num_points (int): Number of Fibonacci sphere samples to generate. If None,
                uses self.num_fibonacci_points.

        Returns:
            tuple: (points, labels) where points has shape (num_points, 3) and labels
                has shape (num_points,).
        """
        if self.method == 'no_structure':
            raise ValueError("No grid exists for 'no_structure' method")

        if self.grid_centers is None:
            raise ValueError("Grid not initialized. Call fit() first.")

        num_points = self.num_fibonacci_points if num_points is None else num_points
        points = FibonacciAngleGrid.fibonacci_sphere(samples=num_points)
        labels = self.assign_cartesian_to_grid(points)
        return points, labels

    def get_grid_centers(self):
        """Get the grid center coordinates."""
        return self.grid_centers

    def get_grid_angles(self):
        """Get the grid center angles."""
        return self.grid_az_el

    def get_num_clusters(self):
        """Get the number of clusters/grid points."""
        return self.num_clusters

    def plot_grid(self, show_angles=True):
        """
        Plot the grid centers in 3D and optionally in azimuth-elevation view.

        Args:
            show_angles (bool): If True, also show azimuth-elevation plot
        """
        if self.method == 'no_structure':
            print("No grid to plot for 'no_structure' method")
            return

        if self.grid_centers is None:
            raise ValueError("Grid not initialized. Call fit() first.")

        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d import Axes3D

        fig = plt.figure(figsize=(15, 6))

        # 3D plot
        ax1 = fig.add_subplot(121, projection='3d')
        ax1.scatter(self.grid_centers[:, 0], self.grid_centers[:, 1], self.grid_centers[:, 2],
                    s=100, c='red', marker='*', label='Grid Centers')

        # Draw lines from origin to centers
        for center in self.grid_centers:
            ax1.plot([0, center[0]], [0, center[1]], [0, center[2]], 'b-', alpha=0.5)

        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_title(f'{self.method.capitalize()} Grid Centers (3D)')
        ax1.legend()

        if show_angles:
            # Azimuth-elevation plot
            ax2 = fig.add_subplot(122)
            ax2.scatter(self.grid_az_el[:, 0], self.grid_az_el[:, 1],
                        s=100, c='red', marker='*', label='Grid Centers')
            ax2.set_xlabel('Azimuth (radians)')
            ax2.set_ylabel('Elevation (radians)')
            ax2.set_title(f'{self.method.capitalize()} Grid Centers (Az-El)')
            ax2.grid(True)
            ax2.legend()

        plt.tight_layout()
        plt.show()


    def get_predicted_angles(self, pred_aoa_indices, pred_aod_indices):
        """
        Convert predicted AoA and AoD indices to actual azimuth and elevation angles.

        Args:
            pred_aoa_indices: (num_users, L) - Predicted AoA indices from the model
            pred_aod_indices: (num_users, L) - Predicted AoD indices from the model

        Returns:
            pred_aoa_angles: (num_users, L, 2) - Predicted AoA angles [azimuth, elevation]
            pred_aod_angles: (num_users, L, 2) - Predicted AoD angles [azimuth, elevation]
            valid_mask: (num_users, L) - Boolean mask indicating valid predictions (not -1)
        """
        num_users, L = pred_aoa_indices.shape
        grid_size = self.num_clusters

        # Initialize output arrays
        pred_aoa_angles = np.zeros((num_users, L, 2))
        pred_aod_angles = np.zeros((num_users, L, 2))
        valid_mask = np.zeros((num_users, L), dtype=bool)

        # Squeeze the last dimension from indices
        aoa_indices = pred_aoa_indices
        aod_indices = pred_aod_indices
        for user_idx in range(num_users):
            for path_idx in range(L):
                aoa_idx = aoa_indices[user_idx, path_idx]
                aod_idx = aod_indices[user_idx, path_idx]

                # Check if indices are valid (not -1 and within grid bounds)
                if (aoa_idx >= 0 and aoa_idx < grid_size and
                        aod_idx >= 0 and aod_idx < grid_size):
                    # Get the corresponding angles from the grid
                    pred_aoa_angles[user_idx, path_idx] = self.grid_az_el[int(aoa_idx)]
                    pred_aod_angles[user_idx, path_idx] = self.grid_az_el[int(aod_idx)]
                    valid_mask[user_idx, path_idx] = True

        return pred_aoa_angles, pred_aod_angles, valid_mask

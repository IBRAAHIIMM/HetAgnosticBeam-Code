import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
from sklearn.cluster import KMeans

class FibonacciAngleGrid:
    """
    Class to generate and manage cluster centers for quantizing the angle grid
    on a (semi)sphere using the Fibonacci method and KMeans clustering.
    """

    def __init__(self, num_points=1000, num_clusters=8):
        """
        Initialize the grid generator.

        Args:
            num_points: Number of points to generate on the Fibonacci sphere.
            num_clusters: Number of clusters (quantization points).
        """
        self.num_points = num_points
        self.num_clusters = num_clusters
        self.points = None
        self.centers = None
        self.labels = None
        self.az_el = None
        self._generate_grid()

    @staticmethod
    def fibonacci_sphere(samples=1000):
        """
        Generate points evenly distributed on a unit sphere using the Fibonacci method.

        Args:
            samples: Number of points to generate

        Returns:
            numpy array of shape (samples, 3) with [x, y, z] coordinates
        """
        points = []
        phi = np.pi * (3. - np.sqrt(5.))  # golden angle in radians

        for i in range(samples):
            y = 1 - (i / float(samples - 1)) * 2  # y goes from 1 to -1
            radius = np.sqrt(1 - y * y)  # radius at y

            theta = phi * i  # golden angle increment

            x = np.cos(theta) * radius
            z = np.sin(theta) * radius

            points.append([x, y, z])

        return np.array(points)

    @staticmethod
    def cartesian_to_angles(points):
        """
        Convert 3D cartesian coordinates to azimuth and elevation angles.

        Elevation: angle from +z to the vector
        Azimuth: angle from +x to +y in the xy-plane

        Args:
            points: numpy array of shape (N, 3) with [x, y, z] coordinates

        Returns:
            numpy array of shape (N, 2) with [azimuth, elevation] in radians
        """
        x, y, z = points[:, 0], points[:, 1], points[:, 2]
        azimuth = np.arctan2(y, x)
        r = np.sqrt(x**2 + y**2 + z**2)
        elevation = np.arccos(z / r)
        return np.column_stack((azimuth, elevation))

    @staticmethod
    def generate_cluster_centers(num_clusters, points):
        """
        Generate cluster centers from a set of points using K-means clustering.

        Args:
            num_clusters: Number of clusters to create
            points: numpy array of points on the unit sphere

        Returns:
            tuple of (normalized cluster centers, cluster labels for each point)
        """
        kmeans = KMeans(n_clusters=num_clusters, random_state=0).fit(points)
        labels = kmeans.labels_
        centers = kmeans.cluster_centers_
        centers_normalized = centers / np.linalg.norm(centers, axis=1)[:, np.newaxis]
        return centers_normalized, labels

    def _generate_grid(self):
        """
        Generate the Fibonacci sphere points, cluster centers, and their angles.
        """
        self.points = self.fibonacci_sphere(self.num_points)
        self.centers, self.labels = self.generate_cluster_centers(self.num_clusters, self.points)
        self.az_el = self.cartesian_to_angles(self.centers)

    def get_angular_grid(self):
        """
        Get the azimuth and elevation angles for the cluster centers.

        Returns:
            numpy array of shape (num_clusters, 2) with [azimuth, elevation] in radians
        """
        return self.az_el

    def get_cartesian_centers(self):
        """
        Get the cartesian coordinates of the cluster centers.

        Returns:
            numpy array of shape (num_clusters, 3)
        """
        return self.centers

    def get_point_labels(self):
        """
        Get the cluster label for each point on the sphere.

        Returns:
            numpy array of shape (num_points,)
        """
        return self.labels

    def plot(self, show_angles=True):
        """
        Plot the sphere points and cluster centers in 3D, with points colored by cluster.
        Optionally, also plot the azimuth-elevation view.

        Args:
            show_angles: If True, also plot the azimuth-elevation view.
        """
        fig = plt.figure(figsize=(15, 6))
        ax1 = fig.add_subplot(121, projection='3d')

        num_clusters = len(self.centers)
        colors = plt.cm.tab10(np.linspace(0, 1, max(10, num_clusters)))

        # Plot points colored by cluster
        for i in range(num_clusters):
            cluster_points = self.points[self.labels == i]
            ax1.scatter(cluster_points[:, 0], cluster_points[:, 1], cluster_points[:, 2],
                        s=2, alpha=0.5, color=colors[i], label=f'Cluster {i+1}')

        # Plot centers
        ax1.scatter(self.centers[:, 0], self.centers[:, 1], self.centers[:, 2],
                    s=80, alpha=1.0, color='black', marker='*')

        # Plot lines from origin to centers
        for i, center in enumerate(self.centers):
            ax1.plot([0, center[0]], [0, center[1]], [0, center[2]], '-',
                     color=colors[i], alpha=0.7, linewidth=2)

        ax1.set_xlabel('X')
        ax1.set_ylabel('Y')
        ax1.set_zlabel('Z')
        ax1.set_title('3D Cluster Centers')

        if show_angles:
            ax2 = fig.add_subplot(122)
            az_el_points = self.cartesian_to_angles(self.points)
            for i in range(num_clusters):
                cluster_points = az_el_points[self.labels == i]
                ax2.scatter(cluster_points[:, 0], cluster_points[:, 1],
                            s=2, alpha=0.5, color=colors[i])
            ax2.scatter(self.az_el[:, 0], self.az_el[:, 1], s=80, alpha=1.0,
                        color='black', marker='*')
            ax2.set_xlabel('Azimuth (radians)')
            ax2.set_ylabel('Elevation (radians)')
            ax2.set_title('Azimuth-Elevation View')
            ax2.grid(True)

        plt.tight_layout()
        plt.show()

    def print_cluster_angles(self):
        """
        Print the azimuth and elevation angles of the cluster centers.
        """
        print("Cluster centers (azimuth, elevation) in radians:")
        for i, (az, el) in enumerate(self.az_el):
            print(f"Cluster {i+1}: Azimuth = {az:.4f}, Elevation = {el:.4f}")

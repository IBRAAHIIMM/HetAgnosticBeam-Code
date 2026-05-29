import numpy as np
from scipy.spatial import Voronoi, KDTree
from sklearn.cluster import KMeans
from ...beam_signal.utils import generate_received_powers_corrected,estimate_rssi_rsrp_snr,dBm_to_linear,dB_to_linear

from tqdm import tqdm
import matplotlib.pyplot as plt

def calculate_beamforming_weights(array_size, steering_angle):
    """
    Calculate beamforming weights for a uniform planar array (UPA) in the YZ-plane.

    Args:
        array_size: Tuple of (M, N) representing the M×N uniform planar array (M rows, N columns)
        steering_angle: Tuple of (steering_azimuth, steering_elevation) in radians

    Returns:
        Complex numpy array of shape (M, N) containing the beamforming weights
    """
    M, N = array_size  # M elements in Y-axis, N elements in Z-axis
    steering_az, steering_el = steering_angle

    # Element spacing (in wavelengths)
    d = 0.5

    # Convert steering angle to directional cosines in YZ-plane array coordinates
    # X is normal to array, Y and Z form the array plane
    u = np.sin(steering_el)  # X-direction cosine (normal to YZ-plane)
    v = np.cos(steering_el) * np.cos(steering_az)  # Y-direction cosine
    w = np.cos(steering_el) * np.sin(steering_az)  # Z-direction cosine

    # Create weight matrix
    weights = np.zeros((N, M), dtype=complex)

    # Calculate weights for each element
    for m in range(M):  # Y-axis
        for n in range(N):  # Z-axis
            # Calculate phase shift for this element
            # Phase = -2π * (element position) · (direction cosines)
            phase = -2 * np.pi * d * (m * v + n * w)

            # Weights have unit amplitude and appropriate phase
            weights[n, m] = np.exp(1j * phase)

    # Normalize weights to have unit energy
    weights = weights / np.sqrt(M * N)

    return weights


def generate_hierarchical_beamforming_weights(codebook):
    """
    Generate beamforming weights for all beams in the hierarchical codebook.

    Args:
        codebook: Hierarchical codebook structure

    Returns:
        Updated codebook with beamforming weights added
    """
    M, N = codebook['array_size']

    # Add weights to each level of the hierarchy
    for level in codebook['hierarchy']:
        # Get steering angles for this level
        centers_az_el = codebook['hierarchy'][level]['centers_az_el']

        # Calculate beamforming weights for each steering angle
        weights = []
        for az_el in centers_az_el:
            weight_matrix = calculate_beamforming_weights(codebook['array_size'], az_el)
            weights.append(weight_matrix)

        # Add weights to the codebook
        codebook['hierarchy'][level]['beamforming_weights'] = weights

    return codebook


def plot_beamforming_weights(weights, array_size, title="Beamforming Weights"):
    """
    Visualize the beamforming weights for a specific beam.

    Args:
        weights: Complex weight matrix of shape (M, N)
        array_size: Tuple of (M, N) representing the array dimensions
        title: Plot title
    """
    M, N = array_size

    # Extract amplitude and phase
    amplitude = np.abs(weights)
    phase = np.angle(weights)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Plot amplitude
    im1 = ax1.imshow(amplitude, cmap='viridis', interpolation='nearest')
    ax1.set_title(f"Amplitude")
    ax1.set_xlabel("Z-axis element index")
    ax1.set_ylabel("Y-axis element index")
    plt.colorbar(im1, ax=ax1)

    # Plot phase
    im2 = ax2.imshow(phase, cmap='twilight', interpolation='nearest', vmin=-np.pi, vmax=np.pi)
    ax2.set_title(f"Phase (radians)")
    ax2.set_xlabel("Z-axis element index")
    ax2.set_ylabel("Y-axis element index")
    plt.colorbar(im2, ax=ax2)

    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def save_beamforming_codebook(codebook, filename_prefix="beam_codebook"):
    """
    Save the hierarchical beamforming codebook to files in a structured format.

    Args:
        codebook: Hierarchical codebook with beamforming weights
        filename_prefix: Prefix for the output files
    """
    # Create header file with metadata
    header_file = f"{filename_prefix}_header.txt"
    with open(header_file, "w") as f:
        M, N = codebook['array_size']
        f.write(f"Uniform Planar Array Hierarchical Beamforming Codebook\n")
        f.write(f"Array size: {M}x{N} (Y-axis × Z-axis)\n")
        f.write(f"Number of levels: {len(codebook['hierarchy'])}\n\n")

        # Write information about each level
        for level in codebook['hierarchy']:
            num_beams = len(codebook['hierarchy'][level]['centers_az_el'])
            f.write(f"Level {level}: {num_beams} beams\n")

            # Write beam directions
            f.write("  Beam directions (azimuth, elevation in degrees):\n")
            for i, (az, el) in enumerate(codebook['hierarchy'][level]['centers_az_el']):
                az_deg = np.degrees(az)
                el_deg = np.degrees(el)
                f.write(f"    Beam {i}: Az = {az_deg:.2f}°, El = {el_deg:.2f}°\n")

            # Write parent-child relationships if not level 0
            if level > 0:
                f.write("  Parent-child relationships:\n")
                parent_map = codebook['hierarchy'][level]['parent_map']
                for child, parent in parent_map.items():
                    if child < num_beams:
                        f.write(f"    Beam {child} (Level {level}) ← Beam {parent} (Level {level - 1})\n")

            f.write("\n")

    # Create a binary file with all the beamforming weights
    weights_file = f"{filename_prefix}_weights.npz"
    weights_dict = {}

    for level in codebook['hierarchy']:
        for i, weights in enumerate(codebook['hierarchy'][level]['beamforming_weights']):
            weights_dict[f"L{level}_B{i}"] = weights

    np.savez(weights_file, **weights_dict)

    return header_file, weights_file


def export_codebook(codebook, filename="codebook.npz"):
    """
    Export the hierarchical codebook to a file.
    """
    # Prepare data for export
    export_data = {
        'array_size': codebook['array_size'],
        'points': codebook['points']
    }

    # Export hierarchical structure
    for level in codebook['hierarchy']:
        # Export center coordinates
        export_data[f'L{level}_centers_cart'] = codebook['hierarchy'][level]['centers_cart']
        export_data[f'L{level}_centers_az_el'] = codebook['hierarchy'][level]['centers_az_el']

        # Export parent-child relationships
        if level > 0:
            parent_map = codebook['hierarchy'][level]['parent_map']
            # Convert dictionary to arrays for easier storage
            child_indices = np.array(list(parent_map.keys()))
            parent_indices = np.array([parent_map[k] for k in child_indices])
            export_data[f'L{level}_child_indices'] = child_indices
            export_data[f'L{level}_parent_indices'] = parent_indices

    # Save to file
    np.savez(filename, **export_data)
    print(f"Codebook exported to {filename}")

    return filename


def import_codebook(filename="codebook.npz"):
    """
    Import a hierarchical codebook from a file.
    """
    # Load data from file
    data = np.load(filename, allow_pickle=True)

    # Initialize codebook structure
    codebook = {
        'points': data['points'],
        'array_size': tuple(data['array_size']),
        'hierarchy': {}
    }

    # Find the number of levels
    level_keys = [k for k in data.keys() if k.startswith('L') and 'centers_cart' in k]
    levels = [int(k.split('_')[0][1:]) for k in level_keys]
    max_level = max(levels)

    # Reconstruct hierarchy
    for level in range(max_level + 1):
        codebook['hierarchy'][level] = {}

        # Read center coordinates
        codebook['hierarchy'][level]['centers_cart'] = data[f'L{level}_centers_cart']
        codebook['hierarchy'][level]['centers_az_el'] = data[f'L{level}_centers_az_el']

        # Read parent-child relationships
        if level > 0:
            child_indices = data[f'L{level}_child_indices']
            parent_indices = data[f'L{level}_parent_indices']
            parent_map = {int(child): int(parent) for child, parent in zip(child_indices, parent_indices)}
            codebook['hierarchy'][level]['parent_map'] = parent_map
        else:
            codebook['hierarchy'][level]['parent_map'] = {}

        # Reconstruct clusters (approximate)
        # This is a simplification since we didn't store the full cluster information
        if level == 0:
            # For root level, all points belong to the first cluster
            codebook['hierarchy'][level]['clusters'] = [list(range(len(codebook['points'])))]
        else:
            # For other levels, assign points based on closest center
            centers = codebook['hierarchy'][level]['centers_cart']
            tree = KDTree(centers)
            _, indices = tree.query(codebook['points'])

            # Group points by cluster
            clusters = [[] for _ in range(len(centers))]
            for i, idx in enumerate(indices):
                clusters[idx].append(i)

            codebook['hierarchy'][level]['clusters'] = clusters

    print(f"Codebook imported from {filename}")
    return codebook


def calculate_array_factor(array_size, steering_angles, sample_angles=None, normalized=True):
    """
    Calculate the array factor for a uniform planar array (UPA) in the YZ-plane.

    Args:
        array_size: Tuple of (M, N) representing the M×N uniform planar array
        steering_angles: Tuple of (steering_azimuth, steering_elevation) in radians
        sample_angles: Optional array of (azimuth, elevation) pairs to calculate AF at
        normalized: Whether to normalize the output

    Returns:
        If sample_angles is None, returns the array factor function.
        Otherwise, returns the array factor values at the sample_angles.
    """
    M, N = array_size
    steering_az, steering_el = steering_angles

    # Element spacing (in wavelengths)
    d = 0.5

    # Calculate array factor for given angles
    def af_function(azimuth, elevation):
        # Convert to directional cosines for YZ-plane array
        u = np.sin(elevation)  # X-direction cosine (normal to YZ-plane)
        v = np.cos(elevation) * np.cos(azimuth)  # Y-direction cosine
        w = np.cos(elevation) * np.sin(azimuth)  # Z-direction cosine

        # Steering direction cosines
        u_steer = np.sin(steering_el)
        v_steer = np.cos(steering_el) * np.cos(steering_az)
        w_steer = np.cos(steering_el) * np.sin(steering_az)

        # Phase differences (for Y and Z dimensions)
        psi_y = 2 * np.pi * d * (v - v_steer)
        psi_z = 2 * np.pi * d * (w - w_steer)

        # Array factor calculation (sum over Y and Z dimensions)
        af_y = np.sum([np.exp(1j * m * psi_y) for m in range(M)])
        af_z = np.sum([np.exp(1j * n * psi_z) for n in range(N)])

        af = af_y * af_z

        # Normalize if requested
        if normalized:
            af = af / (M * N)

        return np.abs(af)

    if sample_angles is None:
        return af_function

    # Calculate AF at sample angles
    results = []
    for az, el in sample_angles:
        results.append(af_function(az, el))

    return np.array(results)


def fibonacci_sphere(samples=1000, hemisphere=False):
    """
    Generate points on a Fibonacci sphere.

    Args:
        samples: Number of points to generate
        hemisphere: If True, generate points on the positive X hemisphere only (for YZ-plane array)
    """
    points = []
    phi = np.pi * (3. - np.sqrt(5.))  # golden angle in radians

    for i in range(samples):
        # For full sphere: y goes from 1 to -1
        # For hemisphere: y goes from 1 to 0 (or adjust accordingly for desired hemisphere)
        if hemisphere:
            y = 1 - (i / float(samples - 1))  # y goes from 1 to 0
            if y < 0:
                continue
        else:
            y = 1 - (i / float(samples - 1)) * 2  # y goes from 1 to -1

        radius = np.sqrt(1 - y * y)  # radius at y

        theta = phi * i  # golden angle increment

        x = np.cos(theta) * radius
        z = np.sin(theta) * radius

        # For YZ-plane array, rotate so x becomes principal direction
        # (x,y,z) -> (y,z,x)
        points.append([y, z, x])

    return np.array(points)


def cartesian_to_spherical(points):
    """
    Convert cartesian coordinates to spherical (azimuth, elevation).
    For an array in YZ-plane (X is the normal direction).
    """
    x, y, z = points[:, 0], points[:, 1], points[:, 2]

    # Calculate azimuth and elevation for array in YZ-plane
    # Azimuth is angle in YZ-plane (between Y-axis and projection)
    # Elevation is angle from YZ-plane towards X-axis
    r_yz = np.sqrt(y ** 2 + z ** 2)

    # Calculate azimuth (0 to 2π) - angle in YZ-plane
    azimuth = np.arctan2(z, y)  # Range: -π to π
    azimuth = np.where(azimuth < 0, azimuth + 2 * np.pi, azimuth)  # Convert to 0 to 2π

    # Calculate elevation (-π/2 to π/2) - angle from YZ-plane towards X-axis
    elevation = np.arctan2(x, r_yz)  # Range: -π/2 to π/2

    return np.column_stack((azimuth, elevation))


def spherical_to_cartesian(az_el):
    """
    Convert spherical coordinates (azimuth, elevation) to cartesian.
    For an array in YZ-plane (X is the normal direction).
    """
    azimuth, elevation = az_el[:, 0], az_el[:, 1]

    # Calculate cartesian coordinates for array in YZ-plane
    # X points normal to array (out from YZ-plane)
    # Y and Z form the plane of the array
    x = np.sin(elevation)  # X is determined by elevation from YZ-plane
    y = np.cos(elevation) * np.cos(azimuth)  # Y-component in YZ-plane
    z = np.cos(elevation) * np.sin(azimuth)  # Z-component in YZ-plane

    return np.column_stack((x, y, z))


def create_hierarchical_codebook(total_points=1000, levels=2, clusters_per_level=4, array_size=(8, 8), hemisphere=True):
    """
    Create a hierarchical beam codebook with multiple levels.

    Args:
        total_points: Number of points on the Fibonacci sphere
        levels: Number of hierarchical levels
        clusters_per_level: Number of clusters per parent beam
        array_size: Tuple of (M, N) representing the M×N uniform planar array
        hemisphere: If True, only consider the positive X hemisphere (for YZ-plane array)

    Returns:
        Dictionary containing the hierarchical codebook information
    """
    # Generate points on a Fibonacci sphere (adapted for YZ-plane array)
    points = fibonacci_sphere(total_points, hemisphere)

    # Initialize codebook structure
    codebook = {
        'points': points,
        'array_size': array_size,
        'hierarchy': {}
    }

    # Create level 0 (root) with a single cluster center pointing in X+ direction
    codebook['hierarchy'][0] = {
        'centers_cart': np.array([[1, 0, 0]]),  # X+ is the broadside direction for YZ-plane array
        'centers_az_el': np.array([[0, np.pi / 2]]),  # Azimuth=0, Elevation=90° in YZ-plane coordinates
        'clusters': [list(range(len(points)))],  # All points belong to this cluster
        'parent_map': {}  # No parents at level 0
    }

    # Create subsequent levels
    for level in range(1, levels + 1):
        centers_cart = []
        centers_az_el = []
        clusters = []
        parent_map = {}

        # For each parent cluster in the previous level
        for parent_idx, parent_cluster in enumerate(codebook['hierarchy'][level - 1]['clusters']):
            if len(parent_cluster) < clusters_per_level:
                continue  # Skip if not enough points to create new clusters

            # Get points in this parent cluster
            cluster_points = points[parent_cluster]

            # Apply KMeans to create sub-clusters
            kmeans = KMeans(n_clusters=min(clusters_per_level, len(parent_cluster)),
                            random_state=0).fit(cluster_points)

            # Store information for each new cluster
            for i in range(kmeans.n_clusters):
                # Find points in this cluster
                cluster_indices = [parent_cluster[j] for j in range(len(parent_cluster))
                                   if kmeans.labels_[j] == i]

                if not cluster_indices:
                    continue

                # Store original indices of points in this cluster
                clusters.append(cluster_indices)

                # Store parent mapping
                child_idx = len(centers_cart)
                parent_map[child_idx] = parent_idx

                # Add cluster center (normalized to unit sphere)
                center = kmeans.cluster_centers_[i]
                center = center / np.linalg.norm(center)
                centers_cart.append(center)

        # Convert cluster centers to azimuth-elevation
        centers_cart = np.array(centers_cart)
        centers_az_el = cartesian_to_spherical(centers_cart)

        # Store information for this level
        codebook['hierarchy'][level] = {
            'centers_cart': centers_cart,
            'centers_az_el': centers_az_el,
            'clusters': clusters,
            'parent_map': parent_map
        }

    return codebook


def plot_hierarchical_codebook(codebook, levels_to_plot=None):
    """
    Plot the hierarchical codebook.

    Args:
        codebook: Hierarchical codebook
        levels_to_plot: List of levels to plot. If None, plots all levels.
    """
    # Extract array dimensions
    M, N = codebook.get('array_size', (8, 8))
    if levels_to_plot is None:
        levels_to_plot = list(codebook['hierarchy'].keys())

    fig = plt.figure(figsize=(15, 10))

    # 3D plot of points and cluster centers
    ax1 = fig.add_subplot(121, projection='3d')
    ax1.scatter(codebook['points'][:, 0], codebook['points'][:, 1], codebook['points'][:, 2],
                s=1, alpha=0.3, color='gray')

    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    for level in levels_to_plot:
        centers = codebook['hierarchy'][level]['centers_cart']
        # Size decreases as level increases (higher levels = smaller beams)
        size = 100 * (0.5 ** level)
        label = f'Level {level}'
        ax1.scatter(centers[:, 0], centers[:, 1], centers[:, 2],
                    s=size, alpha=0.8, color=colors[level % 10], label=label)

    # Draw parent-child relationships
    for level in levels_to_plot:
        if level == 0:
            continue  # Skip root level

        centers = codebook['hierarchy'][level]['centers_cart']
        parent_map = codebook['hierarchy'][level]['parent_map']
        parent_centers = codebook['hierarchy'][level - 1]['centers_cart']

        for child_idx, parent_idx in parent_map.items():
            if child_idx < len(centers) and parent_idx < len(parent_centers):
                child = centers[child_idx]
                parent = parent_centers[parent_idx]
                ax1.plot([parent[0], child[0]],
                         [parent[1], child[1]],
                         [parent[2], child[2]],
                         'k-', alpha=0.3)

    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.set_title(f'3D Hierarchical Codebook ({M}×{N} UPA)')
    ax1.legend()

    # 2D plot of azimuth and elevation
    ax2 = fig.add_subplot(122)
    for level in levels_to_plot:
        az_el = codebook['hierarchy'][level]['centers_az_el']
        size = 100 * (0.5 ** level)
        label = f'Level {level}'
        ax2.scatter(az_el[:, 0], az_el[:, 1], s=size, alpha=0.8, color=colors[level % 10], label=label)

    ax2.set_xlabel('Azimuth (rad)')
    ax2.set_ylabel('Elevation (rad)')
    ax2.set_title(f'Azimuth-Elevation View of Hierarchical Codebook ({M}×{N} UPA)')
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()
    plt.show()


def visualize_beam_patterns(codebook, level, parent_idx=None):
    """
    Visualize beam patterns from a specific level or for a specific parent.

    Args:
        codebook: Hierarchical codebook
        level: Level to visualize
        parent_idx: If provided, only show beams that are children of this parent
    """
    # Extract array size
    M, N = codebook.get('array_size', (8, 8))
    fig = plt.figure(figsize=(12, 10))
    ax = fig.add_subplot(111, projection='3d')

    # Get all centers at this level
    centers = codebook['hierarchy'][level]['centers_cart']
    parent_map = codebook['hierarchy'][level]['parent_map']

    # Filter by parent if specified
    plot_indices = list(range(len(centers)))
    if parent_idx is not None and level > 0:
        plot_indices = [i for i, p in parent_map.items() if p == parent_idx and i < len(centers)]

    # Plot unit sphere for reference
    u = np.linspace(0, 2 * np.pi, 100)
    v = np.linspace(0, np.pi, 100)
    x = 0.98 * np.outer(np.cos(u), np.sin(v))
    y = 0.98 * np.outer(np.sin(u), np.sin(v))
    z = 0.98 * np.outer(np.ones(np.size(u)), np.cos(v))
    ax.plot_surface(x, y, z, color='gray', alpha=0.1)

    # Plot beam patterns
    colors = plt.cm.hsv(np.linspace(0, 1, len(plot_indices)))
    for i, idx in enumerate(plot_indices):
        if idx >= len(centers):
            continue

        center = centers[idx]

        # Get points in this cluster
        cluster_points = codebook['points'][codebook['hierarchy'][level]['clusters'][idx]]

        # Plot cluster center
        ax.scatter(center[0], center[1], center[2], s=100, color=colors[i],
                   label=f'Beam {idx}', edgecolor='k')

        # Plot beam cone (approximated)
        theta = np.linspace(0, 2 * np.pi, 30)
        # Approximate beam width based on level and array size
        # For UPA, the beamwidth is inversely proportional to array dimensions
        # Higher level = narrower beam with more array elements effectively used
        # Level 0 uses a fraction of the array, higher levels use more elements
        effective_array_factor = (level + 1) / codebook['hierarchy'].keys().__len__()
        min_array_dim = min(M, N)
        beam_width = np.pi / (2 * min_array_dim * effective_array_factor)

        # Create cone points
        cone_x = []
        cone_y = []
        cone_z = []

        for t in theta:
            # Create a circle perpendicular to the beam direction
            # at a distance determined by the beam width
            circle_radius = np.sin(beam_width)
            # Calculate basis vectors perpendicular to center
            if abs(center[2]) < 0.9:  # Avoid numerical issues near poles
                perp1 = np.cross(center, [0, 0, 1])
            else:
                perp1 = np.cross(center, [1, 0, 0])
            perp1 = perp1 / np.linalg.norm(perp1)
            perp2 = np.cross(center, perp1)
            perp2 = perp2 / np.linalg.norm(perp2)

            # Point on circle
            point = center * np.cos(beam_width) + circle_radius * (perp1 * np.cos(t) + perp2 * np.sin(t))
            cone_x.append(point[0])
            cone_y.append(point[1])
            cone_z.append(point[2])

        cone_x.append(cone_x[0])  # Close the loop
        cone_y.append(cone_y[0])
        cone_z.append(cone_z[0])

        ax.plot(cone_x, cone_y, cone_z, color=colors[i], alpha=0.5)

        # Connect center to cone
        for j in range(0, len(cone_x) - 1, 5):  # Draw fewer lines for clarity
            ax.plot([center[0], cone_x[j]], [center[1], cone_y[j]], [center[2], cone_z[j]],
                    color=colors[i], alpha=0.3)

    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(f'Beam Patterns at Level {level} ({M}×{N} UPA)' +
                 (f' (Parent {parent_idx})' if parent_idx is not None else ''))
    ax.legend()

    plt.tight_layout()
    plt.show()


def get_child_beamformers(codebook, parent_level, parent_beam_idx):
    """
    Get all child beamformers for a specific parent beam.

    Args:
        codebook: The hierarchical codebook
        parent_level: The level of the parent beam
        parent_beam_idx: The index of the parent beam at its level

    Returns:
        List of (level, beam_idx, beamforming_weights) tuples for all child beams
    """
    # Check if there's a next level
    child_level = parent_level + 1
    if child_level not in codebook['hierarchy']:
        print(f"Parent beam at level {parent_level}, index {parent_beam_idx} has no children (no next level exists)")
        return []

    # Get the parent map from the next level
    parent_map = codebook['hierarchy'][child_level]['parent_map']

    # Find all children that point to this parent
    child_indices = [child_idx for child_idx, parent_idx in parent_map.items()
                     if parent_idx == parent_beam_idx]

    # Get the beamforming weights for each child
    child_beamformers = []
    for child_idx in child_indices:
        if child_idx < len(codebook['hierarchy'][child_level]['beamforming_weights']):
            child_weights = codebook['hierarchy'][child_level]['beamforming_weights'][child_idx]
            # child_beamformers.append((child_level, child_idx, child_weights))
            child_beamformers.append((child_weights))
    return np.array(child_beamformers)

def spectral_efficiency(rx_SNR):

    num_users = rx_SNR.shape[0]
    SE = []
    for idx in range(num_users):
        rx_SNR_over_freq = rx_SNR[idx].flatten()
        SE.append(np.sum(np.log2(1+rx_SNR_over_freq)))
    return SE


def select_hierarchical_beams_with_fixed_tx(channels, F, codebook, num_panels=3,Nry=3,Nrz=3,Pt_per_sc_dBm=-6.000000000000001,Pn_per_sc_dBm=-107.97940008672037):

    M_BS = F.shape[1]
    num_users = int(channels.shape[0] / num_panels)

    # Step 1: Fix best TX beam for each user (over all panels and deepest RX beams)
    print("Selecting best TX beam per user...")

    W_rx_deepest = generate_hierarchical_beamforming_weights(codebook)
    # print(codebook['hierarchy'][2].keys())
    W_rx_deepest = np.array(W_rx_deepest['hierarchy'][2]['beamforming_weights'])

    W_rx_deepest = np.reshape(W_rx_deepest, [W_rx_deepest.shape[0], Nrz * Nry], order="F").T

    M_UE_deepest = W_rx_deepest.shape[1]

    # received_powers_deepest, _ = generate_received_powers_corrected(
    #     channels, W_rx_deepest, F,
    #     Pt_per_sc_dBm=Pt_per_sc_dBm,
    #     Pn_per_sc_dBm=Pn_per_sc_dBm
    # )  # Shape: (num_users * num_panels, M_BS * M_UE_deepest)
    estimated_metrics = estimate_rssi_rsrp_snr(channels,F,W_rx_deepest,Pt_per_sc_dBm,Pn_per_sc_dBm)
    received_powers_deepest = dBm_to_linear(estimated_metrics['rsrp_est_dBm']) #linear scale

    best_tx_beam_indices = np.zeros(num_users, dtype=int)
    for ue_idx in range(num_users):
        # Take all panels of the user
        user_powers = received_powers_deepest[ue_idx * num_panels:(ue_idx + 1) * num_panels] # shape num_panels, M_BS x M_UE_deepest
        best_beam_panel_pair = np.argmax(user_powers)
        best_beampair_idx = best_beam_panel_pair % (M_BS * M_UE_deepest)
        best_tx_beam_indices[ue_idx] = best_beampair_idx % M_BS
        
        
    # ---- Level 0: Parent RX beam selection using fixed TX beam ----
    best_parent_beams = np.zeros((num_users * num_panels,), dtype=int)

    for ue_idx in range(num_users):
        tx_beam_idx = best_tx_beam_indices[ue_idx]
        tx_beam = F[tx_beam_idx:tx_beam_idx + 1].reshape(-1, 1)

        W_rx_lvl0 = get_child_beamformers(codebook, parent_level=0, parent_beam_idx=0)
        W_rx_lvl0 = np.reshape(W_rx_lvl0, [W_rx_lvl0.shape[0], Nry * Nrz], order="F").T
        M_UE_lvl0 = W_rx_lvl0.shape[1]

        user_channels = channels[ue_idx * num_panels:(ue_idx + 1) * num_panels]
        # received_powers_lvl0, _ = generate_received_powers_corrected(
        #     user_channels, W_rx_lvl0, tx_beam,
        #     Pt_per_sc_dBm=Pt_per_sc_dBm,
        #     Pn_per_sc_dBm=Pn_per_sc_dBm
        # )  # Shape: (num_panels, M_UE_lvl0)
        estimated_metrics = estimate_rssi_rsrp_snr(user_channels,F=tx_beam,W=W_rx_lvl0,Pt_dBm=Pt_per_sc_dBm,Pn_dBm=Pn_per_sc_dBm)
        received_powers_lvl0 = dBm_to_linear(estimated_metrics['rsrp_est_dBm']) #linear scale

        best_parent_beams[ue_idx * num_panels:(ue_idx + 1) * num_panels] = np.argmax(received_powers_lvl0, axis=1)

    M_UE_lvl1 = M_UE_lvl0
    # ---- Level 1: Child RX beam selection per panel using fixed TX beam ----
    final_best_panel_indices = np.zeros((num_users,), dtype=int)
    final_best_beam_indices = np.zeros((num_users,), dtype=int)
    rx_power_best = []
    rx_SNR_best = []

    for ue_idx in tqdm(range(num_users), "Selecting RX child beams"):
        tx_beam_idx = best_tx_beam_indices[ue_idx]
        tx_beam = F[tx_beam_idx:tx_beam_idx + 1].reshape(-1, 1)

        user_channels = channels[ue_idx * num_panels:(ue_idx + 1) * num_panels]
        panel_powers = []
        panel_SNRs = []

        for panel_idx in range(num_panels):
            parent_beam_idx = best_parent_beams[ue_idx * num_panels + panel_idx]
            W_rx_child = get_child_beamformers(codebook, parent_level=1, parent_beam_idx=parent_beam_idx)
            W_rx_child = np.reshape(W_rx_child, [W_rx_child.shape[0], Nry * Nrz], order="F").T

            # received_powers_lvl1, received_SNR_lvl1 = generate_received_powers_corrected(
            #     user_channels[panel_idx:panel_idx + 1],
            #     W_rx_child,
            #     tx_beam,
            #     Pt_per_sc_dBm=Pt_per_sc_dBm,
            #     Pn_per_sc_dBm=Pn_per_sc_dBm
            # )

            estimated_metrics = estimate_rssi_rsrp_snr(user_channels[panel_idx:panel_idx + 1],F=tx_beam,W=W_rx_child,Pt_dBm=Pt_per_sc_dBm,Pn_dBm=Pn_per_sc_dBm)
            received_powers_lvl1 = dBm_to_linear(estimated_metrics['rsrp_est_dBm']) #linear scale
            received_SNR_lvl1 = dB_to_linear(estimated_metrics['snr_est_dB']) # linear scale
            panel_powers.append(received_powers_lvl1)
            panel_SNRs.append(received_SNR_lvl1)

        panel_powers = np.vstack(panel_powers)  # Shape: (num_panels, M_UE_lvl1)
        best_beam_flat_idx = np.argmax(panel_powers)
        best_panel_idx = best_beam_flat_idx // M_UE_lvl1
        best_rx_beam_idx = best_beam_flat_idx % M_UE_lvl1

        final_best_panel_indices[ue_idx] = best_panel_idx
        final_best_beam_indices[ue_idx] = best_rx_beam_idx

        rx_SNR_best.append(panel_SNRs[best_panel_idx][:, :, best_rx_beam_idx])
        rx_power_best.append(np.max(panel_powers))

    return final_best_panel_indices, final_best_beam_indices, rx_SNR_best, rx_power_best, best_tx_beam_indices


def evaluate_beam_selection_hierarchical_single(
        channels, F,Nry=3,Nrz=3,num_panels=3,Pt_per_sc_dBm=-6.000000000000001,Pn_per_sc_dBm=-107.97940008672037,levels=2,total_points=10000):
    """ : int, optional

    Evaluate beam selection with hierarchical search for a single configuration.

    Parameters:
    ----------
    channels : dict
        Channel data for the current seed and antenna index.
    F : float
        Parameter for fixed Tx configuration relevant to beam selection.
    levels    Number of levels in the hierarchical codebook (default: 3).
    total_points: the number of points in the fibonacci grid to group

    Returns:
    -------
    results : dict
        Dictionary containing spectral efficiency (SE), best RX power, and best RX SNR.
    """
    # Create hierarchical codebook
    codebook = create_hierarchical_codebook(
        total_points=total_points,
        levels=levels,
        clusters_per_level=Nry,
        array_size=(Nry,Nrz),
        hemisphere=True  # Limit to the positive X hemisphere
    )

    # Generate hierarchical beamforming weights
    codebook = generate_hierarchical_beamforming_weights(codebook)

    # Perform hierarchical beam selection
    _, _, rx_SNR_best, rx_power_best, _ = select_hierarchical_beams_with_fixed_tx(channels,F,codebook,num_panels=num_panels,Nry=Nry,Nrz=Nrz,
                                                                                  Pt_per_sc_dBm=Pt_per_sc_dBm,Pn_per_sc_dBm=Pn_per_sc_dBm)

    # Compute spectral efficiency
    SE_best_hier = spectral_efficiency(np.array(rx_SNR_best))

    # Return results
    return {
        "SE": SE_best_hier,
        "best_rx_power": rx_power_best,
        "best_rx_SNR": rx_SNR_best
    }

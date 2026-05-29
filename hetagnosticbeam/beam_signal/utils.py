"""
Beam signal processing utilities.

This module provides functions for beamforming, steering vector calculations,
and signal processing in wireless communication systems.
"""

import numpy as np
import matplotlib.pyplot as plt
from .estimation_utils import _generate_csi_rs, _generate_ssb, _channel_estimation, _calculate_true_rsrp, _calculate_true_rssi, _calculate_true_snr, _calculate_rsrp, _calculate_rssi, _calculate_effective_snr





def linear_to_dB(x):
    return 10*np.log10(np.maximum(x,1e-15))
def dB_to_linear(x):
    return 10**(x/10)

def linear_to_dBm(x):
    return 10*np.log10(np.maximum(x,1e-15))+30
def dBm_to_linear(x):
    return 10**((x-30)/10)
    

def estimate_rssi_rsrp_snr(H, F, W, Pt_dBm, Pn_dBm, 
                           signal_type='SSB', 
                           pilot_density=0.1):
    """
    Main function to calculate true and estimated values for RSSI, RSRP, and SNR.
    
    This function performs channel estimation using LS method and calculates
    both true (from channel matrix) and estimated (from pilot signals) metrics.
    
    Args:
        H: Channel matrix (N_users, Nr, Nt, 1, K)
        F: TX beamforming matrix (Nt, M_BS)
        W: RX beamforming matrix (Nr, M_UE)
        Pt_dBm: Transmit power in dBm
        Pn_dBm: Noise power in dBm
        signal_type: 'CSI_RS' or 'SSB' (default: 'CSI_RS')
        pilot_density: Density of CSI-RS pilots (0.0 to 1.0), ignored for SSB (default: 0.1)
    
    Returns:
        results: Dictionary containing:
            - 'rssi_true_dBm': True RSSI in dBm (N_users, M_UE, M_BS)
            - 'rssi_est_dBm': Estimated RSSI in dBm (N_users, M_UE, M_BS)
            - 'rsrp_true_dBm': True RSRP in dBm (N_users, M_UE, M_BS)
            - 'rsrp_est_dBm': Estimated RSRP in dBm (N_users, M_UE, M_BS)
            - 'snr_true_dB': True SNR in dB (N_users, M_UE, M_BS)
            - 'snr_est_dB': Estimated SNR in dB (N_users, M_UE, M_BS)
            - 'pilot_overhead': Pilot overhead ratio (alpha)
            - 'signal_type': Signal type used ('CSI_RS' or 'SSB')
    """
    N_users, Nr, Nt, _, K = H.shape
    M_BS, M_UE = F.shape[1], W.shape[1]

    # Convert power to linear scale (Watts)
    Pt_linear = 10**((Pt_dBm - 30) / 10)
    Pn_linear = 10**((Pn_dBm - 30) / 10)
    
    # Generate reference signals
    if signal_type == 'CSI_RS':
        positions, ref_sequence = _generate_csi_rs(K, density=pilot_density)
    else:  # SSB
        positions, ref_sequence = _generate_ssb(K)
    
    # Channel estimation using LS method
    H_est, h_eff_true, y_ref, alpha = _channel_estimation(
        H, F, W, positions, ref_sequence, Pt_linear, Pn_linear)
    
    # Calculate true metrics from channel matrix
    rsrp_true_dBm, _ = _calculate_true_rsrp(H, F, W, Pt_linear)
    rssi_true_dBm = _calculate_true_rssi(H, F, W, Pt_linear, Pn_linear)
    snr_true_dB = _calculate_true_snr(H, F, W, Pt_linear, Pn_linear)
    
    # Calculate estimated metrics from channel estimates
    rsrp_est_dBm = _calculate_rsrp(H_est, Pt_linear)
    rssi_est_dBm = _calculate_rssi(y_ref, Pt_linear)
    snr_est_dB = _calculate_effective_snr(H_est, Pt_linear, Pn_linear)
    
    results = {
        'rssi_true_dBm': rssi_true_dBm,
        'rssi_est_dBm': rssi_est_dBm,
        'rsrp_true_dBm': rsrp_true_dBm,
        'rsrp_est_dBm': rsrp_est_dBm,
        'snr_true_dB': snr_true_dB,
        'snr_est_dB': snr_est_dB,
        'pilot_overhead': alpha,
        'signal_type': signal_type
    }

    for key in results.keys():
        try:
            shape = results[key].shape
            if(len(shape) == 4):
                results[key] = results[key].reshape(shape[0],shape[1],M_UE*M_BS)
            elif(len(shape) == 3):
                results[key] = results[key].reshape(shape[0],M_UE*M_BS)
        except:
            pass
    return results



def gen_angle_limited_codebook(Ny, Nz, azimuth_range=(-60, 60), elevation_range=(30, 150), 
                                 azimuth_samples=16, elevation_samples=8, d=0.5):
    """
    Generate a beamforming codebook matrix for a UPA.
    
    Parameters:
    - Ny, Nz: Array dimensions (number of elements in y and z directions)
    - azimuth_range: Tuple of (min_azimuth, max_azimuth) in degrees
    - elevation_range: Tuple of (min_elevation, max_elevation) in degrees  
    - azimuth_samples: Number of azimuth beams
    - elevation_samples: Number of elevation beams
    - d: Element spacing in wavelengths
    
    Returns:
    - codebook: Matrix of size (Ny*Nz, azimuth_samples*elevation_samples)
                Each column is a beamforming vector
    """
    
    
    # Convert degrees to radians
    az_min, az_max = np.deg2rad(azimuth_range)
    el_min, el_max = np.deg2rad(elevation_range)
    
    # Generate azimuth and elevation grids
    azimuth_angles = np.linspace(az_min, az_max, azimuth_samples*2+1)[1:-1:2]
    elevation_angles = np.linspace(el_min, el_max, elevation_samples*2+1)[1:-1:2]
    
    # Total number of beams
    total_beams = azimuth_samples * elevation_samples
    Nt = Ny * Nz
    
    # Initialize codebook matrix
    codebook = np.zeros((Nt, total_beams), dtype=np.complex128)
    
    # Generate all steering vectors
    beam_idx = 0
    for el_angle in elevation_angles:
        for az_angle in azimuth_angles:
            # Convert from azimuth/elevation to spherical coordinates (theta, phi)
            # In your convention: theta is polar angle (0 to π), phi is azimuth (-π/2 to π/2)
            
            # Convert elevation angle to polar angle
            # theta = np.pi/2 - (el_angle - np.pi/2)  # Convert elevation to polar angle
            # phi = az_angle - np.pi  # Convert azimuth to range [-π/2, π/2]
            
            # # Ensure phi is in valid range
            # if phi < -np.pi/2:
            #     phi += 2*np.pi
            # elif phi > np.pi/2:
            #     phi -= 2*np.pi

            theta = el_angle
            phi = az_angle
            
            # Generate steering vector for this direction
            steering_vec = steering_vector(theta, phi, Ny, Nz, d)
            
            # Normalize the steering vector
            if np.linalg.norm(steering_vec) > 0:
                steering_vec = steering_vec / np.linalg.norm(steering_vec)
            
            # Store in codebook
            codebook[:, beam_idx] = steering_vec
            beam_idx += 1
    
    # return codebook, azimuth_angles, elevation_angles
    return codebook

def visualize_codebook_patterns(Ny, Nz, codebook, az_angles, el_angles, d=0.5, 
                               resolution=2, save_plots=False):
    """
    Visualize the radiation patterns of beamforming codebook.
    
    Parameters:
    - Ny, Nz: Array dimensions
    - codebook: Beamforming codebook matrix
    - az_angles, el_angles: Arrays of azimuth (-π/2 to π/2) and elevation (0 to π) angles
    - d: Element spacing in wavelengths
    - resolution: Angular resolution for visualization in degrees
    - save_plots: Whether to save plots as files
    """
    
    
    def compute_beam_pattern(beam_weights, theta_range, phi_range, Ny, Nz, d):
        """Compute radiation pattern for given beam weights"""
        theta_grid, phi_grid = np.meshgrid(theta_range, phi_range, indexing='ij')
        pattern = np.zeros_like(theta_grid, dtype=np.complex128)
        
        for i, theta in enumerate(theta_range):
            for j, phi in enumerate(phi_range):
                # Get steering vector for this direction
                sv = steering_vector(theta, phi, Ny, Nz, d)
                # Compute beam pattern (complex response)
                pattern[i, j] = np.dot(beam_weights.conj().T, sv)
        
        return np.abs(pattern)**2  # Power pattern
    
    # Define visualization grid
    theta_vis = np.arange(0, 181, resolution) * np.pi / 180    # 0 to π (elevation)
    phi_vis = np.arange(-90, 91, resolution) * np.pi / 180     # -π/2 to π/2 (azimuth)
    
    # Convert to degrees for plotting
    elevation_vis_deg = theta_vis * 180 / np.pi  # 0 to 180 degrees
    azimuth_vis_deg = phi_vis * 180 / np.pi      # -90 to 90 degrees
    
    print("Computing radiation patterns...")
    
    # Visualize composite pattern (all beams)
    print("Computing composite pattern...")
    composite_pattern = np.zeros((len(theta_vis), len(phi_vis)))
    
    for beam_idx in range(codebook.shape[1]):
        beam_weights = codebook[:, beam_idx]
        pattern = compute_beam_pattern(beam_weights, theta_vis, phi_vis, Ny, Nz, d)
        composite_pattern += pattern
    
    # Convert to dB scale
    composite_pattern_db = 10 * np.log10(np.maximum(composite_pattern, 1e-10))
    
    # Create the main composite plot
    plt.figure(figsize=(15, 10))
    
    # Plot composite pattern
    plt.subplot(2, 3, 1)
    im1 = plt.imshow(composite_pattern_db, 
                     extent=[azimuth_vis_deg[0], azimuth_vis_deg[-1], 
                            elevation_vis_deg[-1], elevation_vis_deg[0]], 
                     aspect='auto', cmap='jet', 
                     vmin=composite_pattern_db.max() - 30)
    plt.colorbar(im1, label='Power (dB)')
    plt.xlabel('Azimuth φ (degrees)')
    plt.ylabel('Elevation θ (degrees)')
    plt.title('Composite Radiation Pattern (All Beams)')
    
    # Add grid lines for the codebook beam directions
    for az in np.rad2deg(az_angles):
        plt.axvline(x=az, color='white', linestyle='--', alpha=0.5, linewidth=0.5)
    for el in np.rad2deg(el_angles):
        plt.axhline(y=el, color='white', linestyle='--', alpha=0.5, linewidth=0.5)
    
    plt.xlim(azimuth_vis_deg[0], azimuth_vis_deg[-1])
    plt.ylim(elevation_vis_deg[-1], elevation_vis_deg[0])
    
    # Plot individual beam examples
    beam_indices = [0, len(az_angles)//2, len(az_angles)-1, 
                   len(az_angles), len(az_angles) + len(az_angles)//2]  # Different beams
    
    for idx, beam_idx in enumerate(beam_indices):
        if beam_idx >= codebook.shape[1]:
            continue
            
        plt.subplot(2, 3, idx + 2)
        
        beam_weights = codebook[:, beam_idx]
        pattern = compute_beam_pattern(beam_weights, theta_vis, phi_vis, Ny, Nz, d)
        pattern_db = 10 * np.log10(np.maximum(pattern, 1e-10))
        
        im = plt.imshow(pattern_db, 
                       extent=[azimuth_vis_deg[0], azimuth_vis_deg[-1], 
                              elevation_vis_deg[-1], elevation_vis_deg[0]], 
                       aspect='auto', cmap='jet',
                       vmin=pattern_db.max() - 30)
        plt.colorbar(im, label='Power (dB)')
        plt.xlabel('Azimuth φ (degrees)')
        plt.ylabel('Elevation θ (degrees)')
        
        # Calculate beam direction
        az_idx = beam_idx % len(az_angles)
        el_idx = beam_idx // len(az_angles)
        beam_az = np.rad2deg(az_angles[az_idx])
        beam_el = np.rad2deg(el_angles[el_idx])
        
        plt.title(f'Beam {beam_idx}: φ={beam_az:.0f}°, θ={beam_el:.0f}°')
        
        # Mark beam direction
        plt.plot(beam_az, beam_el, 'w*', markersize=10, markeredgecolor='black')
        
        plt.xlim(azimuth_vis_deg[0], azimuth_vis_deg[-1])
        plt.ylim(elevation_vis_deg[-1], elevation_vis_deg[0])
    
    plt.tight_layout()
    if save_plots:
        plt.savefig('codebook_radiation_patterns.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Create a detailed view of the codebook coverage
    plt.figure(figsize=(12, 8))
    
    # Plot beam pointing directions
    beam_az_deg = []
    beam_el_deg = []
    
    for beam_idx in range(codebook.shape[1]):
        az_idx = beam_idx % len(az_angles)
        el_idx = beam_idx // len(az_angles)
        az_deg = np.rad2deg(az_angles[az_idx])
        el_deg = np.rad2deg(el_angles[el_idx])
        
        beam_az_deg.append(az_deg)
        beam_el_deg.append(el_deg)
    
    # Plot the codebook beam directions
    plt.scatter(beam_az_deg, beam_el_deg, c='red', s=50, alpha=0.7, 
               edgecolors='black', linewidth=0.5)
    
    # Add grid
    plt.grid(True, alpha=0.3)
    plt.xlabel('Azimuth φ (degrees)')
    plt.ylabel('Elevation θ (degrees)')
    plt.title(f'Codebook Beam Directions\n({len(az_angles)} × {len(el_angles)} = {codebook.shape[1]} beams)')
    
    # Set axis limits to show the valid range
    plt.xlim(-95, 95)
    plt.ylim(-5, 185)
    
    # Add coordinate system labels
    plt.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    plt.axhline(y=90, color='black', linestyle='-', alpha=0.3)
    plt.axhline(y=180, color='black', linestyle='-', alpha=0.3)
    plt.axvline(x=-90, color='black', linestyle='-', alpha=0.3)
    plt.axvline(x=0, color='black', linestyle='-', alpha=0.3)
    plt.axvline(x=90, color='black', linestyle='-', alpha=0.3)
    
    # Add text annotations for coordinate system
    plt.text(-85, 175, 'θ=180°', fontsize=10, alpha=0.7)
    plt.text(-85, 85, 'θ=90°', fontsize=10, alpha=0.7)
    plt.text(-85, -2, 'θ=0°', fontsize=10, alpha=0.7)
    plt.text(-85, 170, 'φ=-90°', fontsize=10, alpha=0.7, rotation=90)
    plt.text(85, 170, 'φ=90°', fontsize=10, alpha=0.7, rotation=90)
    
    # Add annotations for some beams
    for i, (az, el) in enumerate(zip(beam_az_deg[::4], beam_el_deg[::4])):
        plt.annotate(f'{i*4}', (az, el), xytext=(5, 5), textcoords='offset points', 
                    fontsize=8, alpha=0.7)
    
    if save_plots:
        plt.savefig('codebook_beam_directions.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return composite_pattern_db


def steering_vector(theta, phi, Ny, Nz, d=0.5):
    """Create a steering vector for a UPA"""
    Nt = Ny * Nz
    
    # Vectorized calculations
    indices = np.arange(Nt)
    ny_indices = indices // Nz
    nz_indices = indices % Nz
    
    # Convert indices to physical positions
    # Assuming array is centered at origin
    y_positions = (ny_indices - (Ny-1)/2) * d
    z_positions = -1*(nz_indices - (Nz-1)/2) * d
    
    # Phase calculation
    phases = 2 * np.pi / 1.0 * (  # assuming wavelength = 1
        y_positions * np.sin(phi) * np.sin(theta) + 
        z_positions * np.cos(theta)
    )
    
    # Set the values in the steering vector
    a = np.exp(1j * phases)
    
    if not (-np.pi/2 <= phi <= np.pi/2) or not (0 <= theta <= np.pi):
        return np.zeros_like(a, dtype=a.dtype)
    
    return a


def gen_DFT_codebook(Ny, Nz):
    """
    Returns the DFT codebook for a UPA with size Ny by Nz antenna elements.
    Assumes no oversampling, i.e. one beam per antenna
    :param Ny: Number of azimuth-beamforming antenna elements
    :param Nz: number of elevation-beamforming antenna elements
    :return: the codebook corresponding to DFT beams for the UPA.
    """
    # generate DFT codebooks of size [Ny*Nz, Nt] from DFT codebooks. This code can be easily
    # expanded for oversampled codebooks in the future
    Nt = Ny * Nz
    eye_y = np.eye(Ny)
    eye_z = np.eye(Nz)

    DFT_y = np.fft.fft(eye_y) / np.sqrt(Ny)
    DFT_z = np.fft.fft(eye_z) / np.sqrt(Nz)

    all_codebook = np.zeros((Nz * Ny, Ny, Nz), dtype=np.complex64)
    for i in range(Ny):
        for j in range(Nz):
            all_codebook[i * Nz + j, :, :] = DFT_y[:, i:i + 1] @ DFT_z[j:j + 1, :]

    all_codebook = all_codebook.reshape(Ny * Nz, Nt)
    return all_codebook

def reshape_precoder(F, Nx, Ny):
    """
    Assume rows of F are different precoders and each precoder corresponds to increasing numbers of antenna elements.
    :param F:
    :param Nx:
    :param Ny:
    :return:
    """
    F = np.transpose(F.reshape([F.shape[0], Ny, Nx]), (0, 2, 1))
    return F


def generate_received_powers_corrected(channel_data, W, F, Pt_per_sc_dBm, Pn_per_sc_dBm):
    N_UE, Nr, Nt, T, K = channel_data.shape
    M_UE, M_BS = W.shape[1], F.shape[1]

    # print("M_UE, M_BS", M_UE,M_BS,F.shape)

    # noise power in dBm to linear scale
    Pn_per_sc = (10 ** (Pn_per_sc_dBm / 10)) / 1000

    Pt_per_sc = (10 ** (Pt_per_sc_dBm / 10)) / 1000

    # n = np.random.normal(0, np.sqrt(noise_power), [Nr, 1])

    # create matrix to store the received powers
    received_power = np.zeros((K, N_UE, M_BS * M_UE))

    received_SNR = np.zeros((K, N_UE, M_BS * M_UE))

    """The indexing of the beamformers and combiners are done in a way that
     beamformer index i = column_beam_pair_index % Nt
     combiner index j = column_beam_pair_index // Nt"""

    """Do not forget to uncomment if you would like to use the UPA codebooks"""
    for k in range(K):
        n = np.sqrt(1 / 2) * (
                np.random.normal(0, 1, [N_UE, Nr, M_BS]) + 1j * np.random.normal(0, 1, [N_UE, Nr, M_BS]))
        # pow_for_carrier = np.transpose(np.conjugate(W))@ Channel data[:, :, :, 0, i_carrier]@F + np.tile((np.conjugate(np.transpose(W)) @ n), [N_UE, 1, Nt])
        signal_part = np.transpose(np.conjugate(W)) @ channel_data[:, :, :, 0, k] @ F
        noise_part = np.conjugate(np.transpose(W)) @ n

        # print("signal part shape", signal_part.shape)
        # print("noise part shape", noise_part.shape)
        received_signal = np.sqrt(Pt_per_sc) * signal_part + np.sqrt(Pn_per_sc) * noise_part

        # print(received_signal.shape)
        received_power[k, :, :] = np.abs(received_signal.reshape(N_UE, M_BS * M_UE)) ** 2

        snr_not_reshaped = Pt_per_sc * np.abs(signal_part) ** 2 / (
                    Pn_per_sc * np.ones_like(noise_part, dtype=received_SNR.dtype))
        received_SNR[k, :, :] = snr_not_reshaped.reshape(N_UE, M_BS * M_UE)
        # signal_power += np.abs(signal_part.reshape(N_UE, Nr * Nt)) ** 2
        # noise_power += np.abs(noise_part.reshape(N_UE, Nr * Nt)) ** 2

    """Do not forget to uncomment if you would like to use the DMA codebooks"""
    # for k in range(K):
    #     n = np.sqrt(noise_power / 2) * (
    #                 np.random.normal(0, 1, [N_UE, Nr, M_BS]) + 1j * np.random.normal(0, 1, [N_UE, Nr, M_BS]))
    #     print("noise shape",n.shape)
    #     # pow_for_carrier = np.transpose(np.conjugate(W))@ Channel data[:, :, :, 0, i_carrier]@F + np.tile((np.conjugate(np.transpose(W)) @ n), [N_UE, 1, Nt])
    #     signal_part = np.transpose(np.conjugate(W[:, k, :])) @ Channel data[:, :, :, 0, k] @ F[:, k, :]
    #     noise_part = np.conjugate(np.transpose(W[:, k, :])) @ n
    #     print("signal part shape", signal_part.shape)
    #     print("noise part shape", noise_part.shape)
    #     received_signal = signal_part + noise_part
    #
    #     received_power[k, :, :] = np.abs(received_signal.reshape(N_UE, M_BS * M_UE)) ** 2
    #     # signal_power += np.abs(signal_part.reshape(N_UE, Nr * Nt)) ** 2
    #     # noise_power += np.abs(noise_part.reshape(N_UE, Nr * Nt)) ** 2

    # noise_power /= K
    # signal_power /= K
    # fingerprint_B = np.mean(fingerprint_A, axis=0).reshape(1, Nr * Nt)

    # signal_power = received_power - noise_power
    # signal_power[signal_power <= 0] = 10 ** -15
    # signal_power_dBm = 10*np.log10(signal_power/1000)
    # noise_power_dBm = 10*np.log10(noise_power/1000)
    # SNR = signal_power / noise_power

    received_power = np.squeeze(np.sum(received_power, axis=0))

    return received_power, received_SNR
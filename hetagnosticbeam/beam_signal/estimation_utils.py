"""
Utility functions for channel estimation and signal quality metrics calculation.

This module provides functions for:
- Generating reference signals (Zadoff-Chu, CSI-RS, SSB)
- Channel estimation using Least Squares (LS) method
- Calculating RSSI, RSRP, and SNR metrics (both true and estimated)
"""

import numpy as np


def _generate_zadoff_chu(length, root=1):
    """
    Generate Zadoff-Chu sequence.
    
    Args:
        length: Length of the sequence
        root: Root index of the Zadoff-Chu sequence (default: 1)
    
    Returns:
        Zadoff-Chu sequence as complex numpy array
    """
    if length % 2 == 0:
        n = np.arange(length)
        return np.exp(-1j * np.pi * root * n * (n + 1) / length)
    else:
        n = np.arange(length)
        return np.exp(-1j * np.pi * root * n**2 / length)


def _generate_csi_rs(K, density=0.1):
    """
    Generate CSI-RS pattern - sparse frequency domain.
    
    Args:
        K: Total number of subcarriers
        density: Density of CSI-RS pilots (0.0 to 1.0)
    
    Returns:
        positions: Pilot subcarrier positions
        sequence: Zadoff-Chu sequence for pilots
    """
    positions = np.random.choice(K, int(K * density), replace=False)
    sequence = _generate_zadoff_chu(len(positions))
    return positions, sequence


def _generate_ssb(K, density=0.8):
    """
    Generate SSB pattern with configurable density.
    
    Args:
        K: Total number of subcarriers
        density: Density of SSB pattern (default: 0.8)
    
    Returns:
        positions: Pilot subcarrier positions
        sequence: Zadoff-Chu sequence for pilots
    """
    center = K // 2
    
    if K >= 125:
        # Standard SSS pattern
        half_span = 62
    else:
        # Adaptive pattern based on density
        total_used = int(density * K)
        half_span = total_used // 2
    
    positions = np.arange(center - half_span, center + half_span + 1)
    positions = positions[(positions >= 0) & (positions < K)]
    
    sequence = _generate_zadoff_chu(len(positions))
    return positions, sequence


def _channel_estimation(H, F, W, positions, ref_sequence, 
                         Pt_linear, Pn_linear):
    """
    Channel estimation using Least Squares (LS) method.
    
    System model: y = Ah + v
    where:
        y: received signal (N_pilots,)
        A: diagonal matrix with training sequences scaled by tx power (N_pilots × N_pilots)
        h: effective channel per pilot subcarrier (N_pilots,)
        v: noise (N_pilots,)
    
    LS solution: h_est = pinv(A) @ y = (A^H A)^(-1) A^H y
    where A^H is the conjugate transpose (Hermitian transpose).
    
    For diagonal A = diag(√Pt × x_k):
        h_est[k] = (x_k* × y_k) / (√Pt × |x_k|²)
    
    Args:
        H: Channel matrix (N_users, Nr, Nt, 1, K)
        F: TX beamforming matrix (Nt, M_BS)
        W: RX beamforming matrix (Nr, M_UE)
        positions: Pilot subcarrier positions
        ref_sequence: Reference sequence (Zadoff-Chu) for pilots
        Pt_linear: Transmit power in linear scale (Watts)
        Pn_linear: Noise power in linear scale (Watts)
    
    Returns:
        H_est: Estimated channel coefficients (N_users, M_UE, M_BS, N_pilots)
        h_eff_true: True effective channel (for validation)
        y_ref: Received signal
        alpha: Pilot overhead
    """
    N_users, Nr, Nt, _, K = H.shape
    M_BS = F.shape[1]
    M_UE = W.shape[1]
    N_pilots = len(positions)
    
    # Extract relevant subcarriers for all users
    H_sub = H[:, :, :, 0, positions]  # Shape: (N_users, Nr, Nt, N_pilots)
    
    # Compute beamformed channel: h_eff = W^H @ H @ F
    HF = np.einsum('untk,tb->unbk', H_sub, F)  # (N_users, Nr, M_BS, N_pilots)
    h_eff_true = np.einsum('rm,urbk->umbk', W.conj(), HF)  # (N_users, M_UE, M_BS, N_pilots)
    
    # Generate noise (thermal noise only)
    noise_shape = h_eff_true.shape
    noise = np.sqrt(Pn_linear/2) * (
        np.random.randn(*noise_shape) + 1j*np.random.randn(*noise_shape))
    
    # Create diagonal matrix A: A[k,k] = sqrt(Pt) * ref_sequence[k]
    pilot_power = np.sqrt(Pt_linear)
    A_diag = pilot_power * ref_sequence  # Shape: (N_pilots,)
    
    # Create A as diagonal matrix (N_pilots × N_pilots)
    A = np.diag(A_diag)
    
    # Compute pseudoinverse of A
    A_pinv = np.linalg.pinv(A)  # Shape: (N_pilots, N_pilots)
    
    # Received signal: y = Ah + v
    # For each (user, UE_beam, BS_beam) combination, we have y vector of length N_pilots
    ref_broadcast = ref_sequence[np.newaxis, np.newaxis, np.newaxis, :]
    y_ref = pilot_power * h_eff_true * ref_broadcast + noise  # (N_users, M_UE, M_BS, N_pilots)
    
    # Apply LS estimation: h_est = pinv(A) @ y
    # Reshape y_ref to (N_users * M_UE * M_BS, N_pilots) for batch processing
    y_reshaped = y_ref.reshape(-1, N_pilots)  # Shape: (N_users * M_UE * M_BS, N_pilots)
    
    # Apply pseudoinverse: h_est = A_pinv @ y (for each row)
    h_est_reshaped = (A_pinv @ y_reshaped.T).T  # Shape: (N_users * M_UE * M_BS, N_pilots)
    
    # Reshape back to original shape
    H_est = h_est_reshaped.reshape(N_users, M_UE, M_BS, N_pilots)
    
    # Calculate pilot overhead
    alpha = N_pilots / K
    
    return H_est, h_eff_true, y_ref, alpha


def _calculate_rssi(y_ref, Pt_linear):
    """
    Calculate RSSI - total received power including signal + noise + interference.
    
    Args:
        y_ref: Received signal (includes signal + noise)
        Pt_linear: Transmit power in linear scale
    
    Returns:
        rssi_dBm: RSSI in dBm
    """
    # Total received power (signal + noise + interference)
    total_power = np.mean(np.abs(y_ref)**2, axis=-1)
    
    # Convert to dBm
    rssi_dBm = 10 * np.log10(np.maximum(total_power, 1e-15)) + 30  # +30 to convert W to mW
    
    return rssi_dBm


def _calculate_true_snr(H, F, W, Pt_linear, Pn_linear):
    """
    Calculate true SNR directly from channel matrix (without estimation error).
    
    Definition:
        SNR_true = (Signal Power) / (Noise Power)
        where Signal Power = mean(|h_eff|^2) * Pt over all K subcarriers
        and h_eff = W^H @ H @ F is the beamformed channel
    
    Args:
        H: Channel matrix (N_users, Nr, Nt, 1, K)
        F: TX beamforming matrix (Nt, M_BS)
        W: RX beamforming matrix (Nr, M_UE)
        Pt_linear: Transmit power in linear scale (Watts)
        Pn_linear: Noise power in linear scale (Watts)
    
    Returns:
        snr_true_dB: True SNR in dB (clamped to minimum -150 dB to avoid -inf)
    """
    N_users, Nr, Nt, _, K = H.shape
    M_BS, M_UE = F.shape[1], W.shape[1]
    
    # Calculate true beamformed channel for all subcarriers
    H_full = H[:, :, :, 0, :]  # Shape: (N_users, Nr, Nt, K)
    
    # Apply beamforming: h_eff = W^H @ H @ F
    HF_full = np.einsum('untk,tb->unbk', H_full, F)  # (N_users, Nr, M_BS, K)
    h_eff_full = np.einsum('rm,urbk->umbk', W.conj(), HF_full)  # (N_users, M_UE, M_BS, K)
    
    h_eff_full = np.transpose(h_eff_full, (3, 0, 1, 2)) # (K, N_users, M_UE, M_BS)

    # Signal power = |h_eff|^2 * Pt per subcarrier
    signal_power = np.abs(h_eff_full)**2 * Pt_linear
    
    # True SNR = Signal Power / Noise Power per subcarrier
    snr_true_linear = signal_power / Pn_linear

    # Clamp to avoid log10(0) = -inf, but use smaller floor to allow very negative SNR
    snr_true_dB = 10 * np.log10(np.maximum(snr_true_linear, 1e-15))  # -150 dB floor
    
    return snr_true_dB


def _calculate_rsrp(H_est, Pt_linear):
    """
    RSRP calculation from channel estimates.
    
    Args:
        H_est: Estimated channel coefficients (N_users, M_UE, M_BS, N_pilots)
        Pt_linear: Transmit power in linear scale (Watts)
    
    Returns:
        rsrp_dBm: RSRP in dBm
    """
    # Average channel power over pilot subcarriers
    channel_power = np.mean(np.abs(H_est)**2, axis=-1)
    
    # RSRP = channel_power * transmit_power
    rsrp_linear = channel_power * Pt_linear
    
    # Convert to dBm
    rsrp_dBm = 10 * np.log10(np.maximum(rsrp_linear, 1e-15)) + 30  # +30 to convert W to mW
    
    return rsrp_dBm


def _calculate_effective_snr(H_est, Pt_linear, Pn_linear):
    """
    Calculate effective SNR from channel estimates using LS estimation.
    
    Since we're using LS estimation, the effective SNR is:
    SNR_eff = (|H_est|^2 * Pt) / Pn
    
    Args:
        H_est: Estimated channel coefficients (N_users, M_UE, M_BS, N_pilots)
        Pt_linear: Transmit power in linear scale (Watts)
        Pn_linear: Noise power in linear scale (Watts)
    
    Returns:
        snr_eff_dB: Effective SNR in dB (clamped to minimum -150 dB to avoid -inf)
    """
    # Signal power from channel estimates (averaged over pilot subcarriers)
    signal_power = np.abs(H_est)**2 * Pt_linear
    
    # Effective SNR = Signal Power / Noise Power
    snr_eff_linear = signal_power / Pn_linear
    
    # transpose to (N_users, M_UE, M_BS, K)
    snr_eff_linear = np.transpose(snr_eff_linear, (3, 0, 1, 2)) # (K, N_users, M_UE, M_BS)

    # Convert to dB
    # Use smaller floor (1e-15 = -150 dB) to allow very negative SNR values
    snr_eff_dB = 10 * np.log10(np.maximum(snr_eff_linear, 1e-15))
    
    return snr_eff_dB


def _calculate_true_rsrp(H, F, W, Pt_linear):
    """
    Calculate true RSRP directly from channel matrix for verification.
    
    Args:
        H: Channel matrix (N_users, Nr, Nt, 1, K)
        F: TX beamforming matrix (Nt, M_BS)
        W: RX beamforming matrix (Nr, M_UE)
        Pt_linear: Transmit power in linear scale (Watts)
    
    Returns:
        rsrp_true_dBm: True RSRP in dBm
        h_eff_full: True effective channel for all subcarriers
    """
    N_users, Nr, Nt, _, K = H.shape
    M_BS, M_UE = F.shape[1], W.shape[1]
    
    # Calculate true beamformed channel for all subcarriers
    H_full = H[:, :, :, 0, :]  # Shape: (N_users, Nr, Nt, K)
    
    # Apply beamforming: h_eff = W^H @ H @ F
    HF_full = np.einsum('untk,tb->unbk', H_full, F)  # (N_users, Nr, M_BS, K)
    h_eff_full = np.einsum('rm,urbk->umbk', W.conj(), HF_full)  # (N_users, M_UE, M_BS, K)
    
    # True RSRP = mean(|h_eff|^2) * Pt over all subcarriers
    channel_power_true = np.mean(np.abs(h_eff_full)**2, axis=-1)  # Average over K subcarriers
    rsrp_true_linear = channel_power_true * Pt_linear
    rsrp_true_dBm = 10 * np.log10(np.maximum(rsrp_true_linear, 1e-15)) + 30
    
    return rsrp_true_dBm, h_eff_full


def _calculate_true_rssi(H, F, W, Pt_linear, Pn_linear):
    """
    Calculate true RSSI directly from channel matrix.
    
    True RSSI includes signal power + noise power.
    
    Args:
        H: Channel matrix (N_users, Nr, Nt, 1, K)
        F: TX beamforming matrix (Nt, M_BS)
        W: RX beamforming matrix (Nr, M_UE)
        Pt_linear: Transmit power in linear scale (Watts)
        Pn_linear: Noise power in linear scale (Watts)
    
    Returns:
        rssi_true_dBm: True RSSI in dBm
    """
    # Calculate true signal power
    rsrp_true_dBm, _ = _calculate_true_rsrp(H, F, W, Pt_linear)
    rsrp_true_linear = 10**((rsrp_true_dBm - 30) / 10)  # Convert dBm to Watts
    
    # RSSI = signal power + noise power
    rssi_true_linear = rsrp_true_linear + Pn_linear
    rssi_true_dBm = 10 * np.log10(np.maximum(rssi_true_linear, 1e-15)) + 30
    
    return rssi_true_dBm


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


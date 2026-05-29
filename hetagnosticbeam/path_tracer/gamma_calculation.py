"""
Gamma calculation for beam optimization.

This module provides functions for calculating gamma parameters used in
beam selection and optimization algorithms.
"""

import numpy as np
from typing import Union, Tuple, Optional
from .coordinate_utils import global2local
from ..beam_signal.utils import steering_vector


def calculate_gamma_paths_beams_optimized(F, W, ant_het_tx, ant_het_rx, path_aod, path_aoa, Nry, Nrz, dy, dz, Nty, Ntz):
    """
    Optimized version of calculate_gamma_paths_beams without using JIT
    
    Parameters:
    -----------
    F: array of shape (Nty*Ntz,M_BS) - TX beamforming vectors
    W: array of shape (Nry*Nrz,M_UE) - RX beamforming vectors
    ant_het_tx: [theta, phi, alpha, beta, gamma, slant, pattern] for TX
    ant_het_rx: [theta, phi, alpha, beta, gamma, slant, pattern] for RX
    path_aod: array of shape (num_paths, 2) with [phi, theta] for each path
    path_aoa: array of shape (num_paths, 2) with [phi, theta] for each path
    
    Returns:
    --------
    gamma_gains: array of shape (M_BS*M_UE, num_paths)
    """
    L = path_aoa.shape[0]  # number of paths
    M_BS = F.shape[1]
    M_UE = W.shape[1]
    M_per_panel = M_BS * M_UE
    
    gamma_gains = np.zeros((M_per_panel, L))
    
    # Extract parameters
    [_, _, alpha_tx, beta_tx, gamma_tx, slant_tx, pattern_tx] = ant_het_tx
    [_, _, alpha_rx, beta_rx, gamma_rx, slant_rx, pattern_rx] = ant_het_rx
    
    # Pre-compute all steering vectors for paths
    a_rx = np.zeros((Nry*Nrz,L), dtype=np.complex128)
    a_tx = np.zeros((Nty*Ntz,L), dtype=np.complex128)
    
    for l in range(L):
        phi_aoa, theta_aoa = path_aoa[l]
        phi_aod, theta_aod = path_aod[l]
        
        # Compute local angles for RX
        _, phi_prime_rx, theta_prime_rx = global2local(np.array([[1.0, phi_aoa, theta_aoa]]), alpha_rx, beta_rx, gamma_rx).T # unpacks N,3 matrix to 3 (N,) arrays
        a_rx[:,l] = steering_vector(theta_prime_rx, phi_prime_rx, Nry, Nrz, dy)
        
        # Compute local angles for TX
        _, phi_prime_tx, theta_prime_tx = global2local(np.array([[1.0, phi_aod, theta_aod]]), alpha_tx, beta_tx, gamma_tx).T # unpacks N,3 matrix to 3 (N,) arrays
        a_tx[:,l] = steering_vector(theta_prime_tx, phi_prime_tx, Nty, Ntz, dy)

    # Compute gamma gains using matrix operations
    for l in range(L):
        # RX beamforming gains
        gamma_rx = np.abs(np.dot(np.conjugate(W).T, a_rx[:,l]))
        
        # TX beamforming gains
        gamma_tx = np.abs(np.dot(np.conjugate(F).T, a_tx[:,l]))
        
        # Compute all combinations using outer product
        outer_product = np.outer(gamma_rx, gamma_tx)
        
        # Reshape to fit the output array structure (M_UE*M_BS)
        gamma_gains[:, l] = outer_product.reshape(-1)
    
    return gamma_gains


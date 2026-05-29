"""
Path tracing utility functions.

This module provides utility functions for path tracing, antenna patterns,
and RSRP calculations.
"""

import numpy as np
from typing import Union, Tuple, Optional
from .coordinate_utils import global2local, theta_hat, phi_hat,R,T
from .gamma_calculation import calculate_gamma_paths_beams_optimized
from ..sionna_offline import directional_dipole_pattern,dipole_pattern,tr38901_pattern,iso_pattern


#CHECK IF THE CROSS AND COL PATTERN IS PLACED CORRECTLY

def antenna_pattern(theta,phi,slant,pattern,polarization_model=1):    
    """
    """

    if(pattern == "dipole"):
        ant_pat = dipole_pattern(theta,phi,slant,polarization_model=polarization_model) #c_theta, c_phi
    elif(pattern == "tr38901"):
        ant_pat = tr38901_pattern(theta,phi,slant,polarization_model=polarization_model) #c_theta, c_phi
    elif(pattern == "directional_dipole"):
        ant_pat = directional_dipole_pattern(theta,phi,slant,polarization_model=polarization_model) #c_theta, c_phi
    else:
        ant_pat = iso_pattern(theta,phi,slant,polarization_model=polarization_model) #c_theta, c_phi

    c_theta, c_phi = ant_pat[0].numpy(),ant_pat[1].numpy()

    c_theta = c_theta.reshape((-1,1))
    c_phi = c_phi.reshape((-1,1))
    
    return np.hstack([c_theta,c_phi])


def g_prime_antenna(theta,phi,slant,pattern,alpha,beta,gamma,polarization_model=1):
    """
    
    :param theta: 
    :param phi: 
    :param alpha: 
    :param beta: 
    :param gamma: 
    :return: (2x1) pattern, first element is cross pol, second element is co-pol
    """
    
    global_polar = np.array([[1,phi,theta]]) #unit vector
    local_polar = global2local(global_polar,alpha,beta,gamma)
    _,phi_prime,theta_prime = local_polar[:,0],local_polar[:,1],local_polar[:,2]
    
    return antenna_pattern(theta_prime,phi_prime,slant,pattern,polarization_model=polarization_model)

def calculate_g_vector(theta,phi,alpha,beta,gamma,slant,pattern,polarization_model=1):

    #calculate g'
    g_prime = g_prime_antenna(theta,phi,slant,pattern,alpha,beta,gamma,polarization_model=polarization_model)

    if(g_prime.shape == (1,2)):
        g_prime = g_prime.reshape((-1,1))

    #calculate the T matrix for transformation of pattern into global
    T_matrix = T(theta,phi,alpha,beta,gamma)

    #calculate g
    g = T_matrix@g_prime
    
    return g

def calculate_b_vector(ant_het_tx,ant_het_rx):
    """ 
        :params ant_het_rx: list of [theta,phi,alpha,beta,gamma,slant,pattern] for rx
        :params ant_het_tx: list of [theta,phi,alpha,beta,gamma,slant,pattern] for tx 
        returns (4,1) b vector
    """

    [theta_rx,phi_rx,alpha_rx,beta_rx,gamma_rx,slant_rx,pattern_rx] = ant_het_rx
    [theta_tx,phi_tx,alpha_tx,beta_tx,gamma_tx,slant_tx,pattern_tx] = ant_het_tx

    g_vector_rx = calculate_g_vector(theta_rx,phi_rx,alpha_rx,beta_rx,gamma_rx,slant_rx,pattern_rx)
    g_vector_tx = calculate_g_vector(theta_tx,phi_tx,alpha_tx,beta_tx,gamma_tx,slant_tx,pattern_tx)

    b_vector = np.kron(g_vector_rx,g_vector_tx)
    return b_vector

def create_spherical_uniform_grid(N_phi,N_theta):

    global_phi_grid = np.linspace(-np.pi, np.pi, N_phi+1)
    global_theta_grid = np.linspace(0,2*np.pi, N_theta+1)
    
    global_phi_center = (global_phi_grid[0:-1]+global_phi_grid[1:])/2
    global_theta_center = (global_theta_grid[0:-1]+global_theta_grid[1:])/2

    thetas,phis = np.meshgrid(global_theta_center,global_phi_center)
    center_angles = np.hstack([thetas.reshape((-1,1)),phis.reshape((-1,1))])

    return center_angles

def create_paths(path_grid_tx,path_grid_rx):
    """
        :params path_grid_tx : ndarray of (N_grid_tx,2) azimuth and elevation grid in radians
        :params path_grid_rx : similar to tx
        returns: cartesian product of two grids returns (N_grid_tx*N_grid_rx,2) shape array for AoD and AoA,
        [AoA_path,AoD_path]
    """
    N_grid_tx = path_grid_tx.shape[0]
    N_grid_rx = path_grid_rx.shape[0]

    AoA_path = []
    AoD_path = []
    for i in range(N_grid_tx):
        AoD_path.append(np.tile(path_grid_tx[i:i+1],[N_grid_rx,1]))
        AoA_path.append(path_grid_rx)

    return np.vstack(AoD_path),np.vstack(AoA_path)
    
def calculate_b_vector_paths(het_tx,het_rx,path_aod,path_aoa):

    L = path_aoa.shape[0] # num of paths in the grid
    b_vectors = []
    for ell in range(L):
        phi_aoa,theta_aoa = path_aoa[ell]
        phi_aod,theta_aod = path_aod[ell]

        #change the aoa for rx [theta,phi,alpha,beta,gamma,slant,pattern] = het_rx
        het_rx[0],het_rx[1] =  theta_aoa,phi_aoa
        het_tx[0],het_tx[1] =  theta_aod,phi_aod
        
        b_vec = calculate_b_vector(het_tx,het_rx).reshape(1,-1)
        b_vectors.append(b_vec)
    return np.vstack(b_vectors)

    
# def calculate_gamma_paths_beams(F,W,ant_het_tx,ant_het_rx,path_aod,path_aoa,Nry,Nrz,dy,dz,Nty,Ntz):

    
#     L = path_aoa.shape[0]
#     M_BS,M_UE = F.shape[0],W.shape[0]
#     M_per_panel = M_BS*M_UE

    
#     gammas_gains = np.zeros((M_per_panel,L))


#     [_,_,alpha_rx,beta_rx,gamma_rx,slant_rx,pattern_rx] = ant_het_rx
#     [_,_,alpha_tx,beta_tx,gamma_tx,slant_tx,pattern_tx] = ant_het_tx
    
#     """Just make sure that the indexing here for gains matches with the received power calculation"""
#     for l in range(L):
#         for idx_w in range(W.shape[0]):
#             w = W[idx_w].reshape(-1,1)
#             for idx_f in range(F.shape[0]):
#                 f = F[idx_f].reshape(-1,1)
            

#                 phi_aoa,theta_aoa = path_aoa[l]
#                 phi_aod,theta_aod = path_aod[l]
                
#                 gamma_gain_rx =  calculate_gamma(theta_aoa,phi_aoa,alpha_rx,beta_rx,gamma_rx,slant_rx,pattern_rx,Nry,Nrz,dy,dz,w)
#                 gamma_gain_tx = calculate_gamma(theta_aod,phi_aod,alpha_tx,beta_tx,gamma_tx,slant_tx,pattern_tx,Nty,Ntz,dy,dz,f)
    
#                 gammas_gains[idx_w*M_BS+idx_f,l] = gamma_gain_rx*gamma_gain_tx
#     return gammas_gains
# rx_grid = create_spherical_grid(10,10)
    
# def B(theta,phi,psi,pattern,alpha,beta,gamma):
    
#     G_ant = G_antenna(theta,phi,psi,pattern,alpha,beta,gamma)
#     if(G_ant.shape == (1,2)):
#         G_ant = G_ant.T

#     # Q = gram_matrix(psi)
#     T_trans = T(theta,phi,alpha,beta,gamma)
    
#     return T_trans@G_ant



# ant_het_rx = [0, 0, alpha_rx, beta_rx, gamma_rx, slant_rx, pattern_rx]
# ant_het_tx = [0,0,alpha_tx,beta_tx,]


# ant_het_rx = [0, 0, alpha_rx, beta_rx, gamma_rx, slant_rx, pattern_rx]
# ant_het_tx = [0,0,alpha_tx,beta_tx,]

    
def calculate_RSRP(Rs, path_aod, path_aoa, ant_orient_panels, ant_het_tx, ant_het_rx,
                   F_orig, W_orig, Nry, Nrz, dy, dz, Nty, Ntz):
    """
    Calculate the Reference Signal Received Power (RSRP) across multiple panels,
    considering the orientations of panels and antenna array characteristics.

    Parameters:
    ----------
    Rs : np.ndarray of shape (L, d, d)
        Spatial correlation matrices (or channel covariance matrices) for each path.
    path_aod : np.ndarray of shape (L, 2)
        Angle of departure for each ray/path (azimuth, elevation).
    path_aoa : np.ndarray of shape (L, 2)
        Angle of arrival for each ray/path (azimuth, elevation).
    ant_orient_panels : np.ndarray of shape (num_panels, 3)
        Orientation of each panel in Euler angles (yaw, pitch, roll) or (alpha, beta, gamma).
    ant_het_tx : list of [theta,phi,alpha,beta,gamma,slant,pattern] for tx 
        Transmit antenna configuration/geometry (e.g., aperture, spacing, polarization).
    ant_het_rx : list of [theta,phi,alpha,beta,gamma,slant,pattern] for rx
        Receive antenna configuration/geometry. This is modified per panel orientation.
    F_orig : np.ndarray
        Beamforming matrix
    W_orig : np.ndarray
        Combining matrix at the receiver.
    Nry, Nrz : int
        Number of antenna elements along y and z at the receiver.
    dy, dz : float
        Element spacing along y and z axes at the receiver.
    Nty, Ntz : int
        Number of antenna elements along y and z at the transmitter.
        
    Returns:
    -------
    pred_y : np.ndarray
        Predicted RSRP (or power metric) for each beam across panels.
    gamma_gains_panels : np.ndarray
        Gain terms (beam-path gains) for each panel and beam.
    b_vectors_every_panel_and_beam : np.ndarray
        Steering vector matrix for all paths and panels.
    """

    num_panels = ant_orient_panels.shape[0]
    L = Rs.shape[0]  # Number of paths

    b_vectors_panels = []         # Will store steering vectors per panel
    gamma_gains_panels = []       # Will store gain terms per panel

    for idx_panel in range(num_panels):
        # Extract panel orientation
        alpha_rx, beta_rx, gamma_rx = ant_orient_panels[idx_panel]

        # Update receiver orientation for this panel
        ant_het_rx[2], ant_het_rx[3], ant_het_rx[4] = alpha_rx, beta_rx, gamma_rx

        # Compute steering vectors for all paths based on updated antenna config
        b_vectors = calculate_b_vector_paths(ant_het_tx, ant_het_rx, path_aod, path_aoa)
        b_vectors = np.expand_dims(b_vectors, axis=1)  # Add beam dimension
        b_vectors_panels.append(b_vectors)

        # Compute beam-path gains for current panel
        gamma_gains = calculate_gamma_paths_beams_optimized(
            F_orig, W_orig, ant_het_tx, ant_het_rx, path_aod, path_aoa,
            Nry, Nrz, dy, dz, Nty, Ntz
        )
        gamma_gains_panels.append(gamma_gains)

    # Concatenate across panels: b_vectors -> (L, num_panels, N), gamma_gains -> (L*num_panels, num_beams)
    b_vectors_panels = np.concatenate(b_vectors_panels, axis=1)
    gamma_gains_panels = np.concatenate(gamma_gains_panels, axis=0)

    # Repeat b_vectors across beams to match gamma_gains shape
    repeats = int(gamma_gains_panels.shape[0] / num_panels)
    b_vectors_every_panel_and_beam = np.repeat(b_vectors_panels, repeats=repeats, axis=1)

    # Compute predicted RSRP using a weighted sum of the real part of the beamformed signal power
    pred_y = np.sum([
        gamma_gains_panels[:, ell] * np.einsum('ij,mi,mj->m',
                                               Rs[ell],
                                               b_vectors_every_panel_and_beam[ell, :],
                                               b_vectors_every_panel_and_beam[ell, :].conj()).real
        for ell in range(L)
    ], axis=0)

    return pred_y, gamma_gains_panels, b_vectors_every_panel_and_beam

"""
Path Tracing Module

This module provides utilities for path tracing, coordinate transformations,
antenna pattern calculations, and beam selection in wireless communication systems.
"""

# Import coordinate transformation utilities
from .coordinate_utils import (
    polar2cartesian,
    cartesian2polar,
    Rx,
    Ry,
    Rz,
    R,
    global2local,
    local2global,
    theta_hat,
    phi_hat,
    r_hat,
    gram_matrix,
    T
)

# Import gamma calculation functions
from .gamma_calculation import (
    calculate_gamma_paths_beams_optimized
)

# Import core path tracing functions
from .core import (
    trace_paths,
    optimize_paths,
    array_to_list_paths,
    list_paths_to_array
)

# Import utility functions
from .utils import (
    T,
    antenna_pattern,
    g_prime_antenna,
    calculate_g_vector,
    calculate_b_vector,
    create_spherical_uniform_grid,
    create_paths,
    calculate_b_vector_paths,
    calculate_RSRP
)

# Define what gets exported when using "from path_tracing import *"
__all__ = [
    
    # Coordinate transformations
    'polar2cartesian',
    'cartesian2polar',
    'Rx',
    'Ry',
    'Rz',
    'R',
    'global2local',
    'local2global',
    'theta_hat',
    'phi_hat',
    'r_hat',
    'gram_matrix',
    'T',
    
    # Gamma calculations
    'calculate_gamma_paths_beams_optimized',
    
    # Core path tracing functions
    'trace_paths',
    'optimize_paths',
    'array_to_list_paths',
    'list_paths_to_array',
    
    # Utility functions
    'T',
    'antenna_pattern',
    'g_prime_antenna',
    'calculate_g_vector',
    'calculate_b_vector',
    'create_spherical_uniform_grid',
    'create_paths',
    'calculate_b_vector_paths',
    'calculate_RSRP',
] 
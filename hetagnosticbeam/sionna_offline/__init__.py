"""
Sionna offline utilities module.

This module provides offline utilities and constants from the Sionna library
for wireless communication simulations.
"""

from .sionna_imports import (
    # Constants
    PI,
    SPEED_OF_LIGHT,
    H,
    DIELECTRIC_PERMITTIVITY_VACUUM,
    ALPHA_MAX,
    BOLTZMANN_CONSTANT,
    
    # Antenna pattern functions
    polarization_model_1,
    polarization_model_2,
    iso_pattern,
    dipole_pattern,
    directional_dipole_pattern,
    hw_dipole_pattern,
    tr38901_pattern,
    
    # Channel-specific functions
    insert_dims,
    expand_to_rank,
    subcarrier_frequencies,
    cir_to_ofdm_channel,
)

__all__ = [
    # Constants
    'PI',
    'SPEED_OF_LIGHT',
    'H',
    'DIELECTRIC_PERMITTIVITY_VACUUM',
    'ALPHA_MAX',
    'BOLTZMANN_CONSTANT',
    
    # Antenna pattern functions
    'polarization_model_1',
    'polarization_model_2',
    'iso_pattern',
    'dipole_pattern',
    'directional_dipole_pattern',
    'hw_dipole_pattern',
    'tr38901_pattern',
    
    # Channel-specific functions
    'insert_dims',
    'expand_to_rank',
    'subcarrier_frequencies',
    'cir_to_ofdm_channel',
] 
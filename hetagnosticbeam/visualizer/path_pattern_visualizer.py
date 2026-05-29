import numpy as np
import matplotlib.pyplot as plt
from typing import List, Tuple, Dict, Any, Optional, Union
from tqdm import tqdm
import os


# Import required modules (assuming they exist)
from beampanel_selector.static_pred_paths.beam_selector import StaticHetAgnosticBeamSelector

from ..path_tracer.utils import calculate_RSRP
from ..beam_signal.utils import gen_DFT_codebook



class PathPatternVisualizer:
    """
    Beam Pattern Analyzer for validating traced paths through beam pattern analysis.
    """

    def __init__(self, config):
        """
        Initialize the Beam Pattern Analyzer.

        Args:
            config: Configuration object containing antenna parameters
        """
        self.config = config
        self.n_panels = getattr(config, 'num_orient', 3)

    def generate_steering_vectors(self,
                                  azimuth_angles: np.ndarray,
                                  elevation_angles: np.ndarray,
                                  Nry: int,
                                  Nrz: int,
                                  dy: float,
                                  dz: float,
                                  wavelength: float = 0.01) -> np.ndarray:
        """
        Generate steering vectors for given azimuth and elevation angles.

        Args:
            azimuth_angles: Array of azimuth angles in radians
            elevation_angles: Array of elevation angles in radians
            Nry: Number of antenna elements in y-direction
            Nrz: Number of antenna elements in z-direction
            dy: Antenna spacing in y-direction (in wavelengths)
            dz: Antenna spacing in z-direction (in wavelengths)
            wavelength: Wavelength in meters (default: 0.01 for 30 GHz)

        Returns:
            np.ndarray: Steering vectors of shape (num_angles, Nry*Nrz)
        """
        num_angles = len(azimuth_angles)
        steering_vectors = np.zeros((num_angles, Nry * Nrz), dtype=np.complex128)

        for i, (az, el) in enumerate(zip(azimuth_angles, elevation_angles)):
            # Calculate direction cosines
            u = np.sin(el) * np.cos(az)  # x-direction
            v = np.sin(el) * np.sin(az)  # y-direction
            w = np.cos(el)  # z-direction

            # Generate steering vector for UPA
            steering_vector = np.zeros((Nry, Nrz), dtype=np.complex128)

            for ny in range(Nry):
                for nz in range(Nrz):
                    # Phase shift for each antenna element
                    phase = 2 * np.pi * (ny * dy * v + nz * dz * w)
                    steering_vector[ny, nz] = np.exp(1j * phase)

            # Flatten the steering vector
            steering_vectors[i] = steering_vector.flatten()

        return steering_vectors

    def calculate_beamformed_channel_gain(self,
                                          channel: np.ndarray,
                                          F_beam: np.ndarray,
                                          W_steering_vectors: np.ndarray) -> np.ndarray:
        """
        Calculate beamformed channel gain for given steering vectors.

        Args:
            channel: Channel matrix of shape (num_panels, Nr, Nt, 1, K) where:
                    num_panels = number of panels
                    Nr = Nry*Nrz (number of receive antennas)
                    Nt = Nty*Ntz (number of transmit antennas)
                    K = number of OFDM subcarriers
            F_beam: Transmit beamforming vector (fixed)
            W_steering_vectors: Receive steering vectors of shape (num_angles, Nr)

        Returns:
            np.ndarray: Beamformed channel gains of shape (num_panels, num_angles)
        """
        num_panels, num_angles = channel.shape[0], W_steering_vectors.shape[0]
        channel_gains = np.zeros((num_panels, num_angles), dtype=np.float64)

        # Remove the dimension with size 1: (num_panels, Nr, Nt, 1, K) -> (num_panels, Nr, Nt, K)
        channel = np.squeeze(channel)

        # Get dimensions
        _, Nr, Nt, K = channel.shape

        # Calculate beamformed channel gain for each panel
        for panel_idx in range(num_panels):
            panel_channel = channel[panel_idx]  # Shape: (Nr, Nt, K)

            # Apply transmit beamforming for each subcarrier
            # H_F shape: (Nr, K)
            H_F = np.zeros((Nr, K), dtype=np.complex128)
            for k in range(K):
                H_F[:, k:k+1] = panel_channel[:, :, k] @ F_beam

            # Calculate receive beamforming for each steering vector
            for i in range(num_angles):
                W_H = W_steering_vectors[i].conj()  # Hermitian of steering vector

                # Calculate beamformed channel for each subcarrier
                beamformed_channels = np.zeros(K, dtype=np.complex128)
                for k in range(K):
                    beamformed_channels[k] = W_H @ H_F[:, k]

                # Sum over all frequencies
                channel_gains[panel_idx, i] = np.sum(np.abs(beamformed_channels) ** 2)

        return channel_gains

    def calculate_RSRP_with_steering_vectors(self,
                                             Rs: np.ndarray,
                                             path_aod: np.ndarray,
                                             path_aoa: np.ndarray,
                                             ant_orient_panels: np.ndarray,
                                             F_beam: np.ndarray,
                                             W_steering_vectors: np.ndarray,
                                             ant_het_tx: List,
                                             ant_het_rx: List,
                                             Nry: int,
                                             Nrz: int,
                                             dy: float,
                                             dz: float,
                                             Nty: int,
                                             Ntz: int) -> Tuple[np.ndarray, List, List]:
        """
        Calculate RSRP using steering vectors instead of DFT codebooks.

        Args:
            Rs: Spatial correlation matrix
            path_aod: Path AoD angles
            path_aoa: Path AoA angles
            ant_orient_panels: Antenna orientations for panels
            F_beam: Fixed transmit beamforming vector
            W_steering_vectors: Receive steering vectors
            ant_het_tx: Transmit antenna configuration
            ant_het_rx: Receive antenna configuration
            Nry, Nrz, dy, dz, Nty, Ntz: Antenna parameters

        Returns:
            Tuple[np.ndarray, List, List]: RSRP predictions, gamma gains, b vectors
        """
        # This is a simplified version - in practice, you would need to modify
        # the calculate_RSRP function to accept custom steering vectors
        # For now, we'll use the original function and then extract the relevant parts

        # Use a single DFT beam for F_orig (fixed)
        F_orig = F_beam.reshape(-1, 1)  # Make it a column vector

        # Use steering vectors for W_orig
        W_orig = W_steering_vectors.T  # Transpose to get (Nry*Nrz, num_angles)

        # Call the original calculate_RSRP function
        # Note: This might need modification depending on the actual implementation
        RSRP_train_pred, gamma_gains_panels, b_vectors_every_panel_and_beam = calculate_RSRP(
            Rs=Rs,
            path_aod=path_aod,
            path_aoa=path_aoa,
            ant_orient_panels=ant_orient_panels,
            ant_het_tx=ant_het_tx,
            ant_het_rx=ant_het_rx,
            F_orig=F_orig,
            W_orig=W_orig,
            Nry=Nry,
            Nrz=Nrz,
            dy=dy,
            dz=dz,
            Nty=Nty,
            Ntz=Ntz
        )

        return RSRP_train_pred, gamma_gains_panels, b_vectors_every_panel_and_beam

    def analyze_beam_patterns_for_user(self,
                                       pred_Rs: np.ndarray,
                                       pred_aod_angles: np.ndarray,
                                       pred_aoa_angles: np.ndarray,
                                       ant_orient_panels: np.ndarray,
                                       channel: np.ndarray,
                                       azimuth_range: Tuple[float, float] = (-np.pi, np.pi),
                                       elevation_fixed: float = np.pi/2,
                                       num_azimuth_points: int = 360,
                                       tx_beam_idx:int=15) -> Dict[str, Any]:
        """
        Analyze beam patterns for a specific user.

        Args:
            user_idx: Index of the user to analyze
            pred_Rs: Predicted spatial correlation matrices
            pred_aod_angles: Predicted AoD angles
            pred_aoa_angles: Predicted AoA angles
            ant_orient_panels: Antenna orientations for panels
            channel: Channel matrix for the user
            azimuth_range: Range of azimuth angles to analyze
            elevation_fixed: Fixed elevation angle for azimuth cut
            num_azimuth_points: Number of azimuth points to sample

        Returns:
            Dict[str, Any]: Analysis results containing RSRP and channel gains
        """
        # Generate azimuth angles for analysis
        azimuth_angles = np.linspace(azimuth_range[0], azimuth_range[1], num_azimuth_points)
        elevation_angles = np.full_like(azimuth_angles, elevation_fixed)

        # Generate steering vectors
        W_steering_vectors = self.generate_steering_vectors(
            azimuth_angles, elevation_angles,
            self.config.Nry, self.config.Nrz,
            self.config.dy, self.config.dz
        )

        # Generate fixed transmit beam (use first DFT beam)
        F_orig = gen_DFT_codebook(self.config.Nty, self.config.Ntz)
        F_beam = F_orig[:, tx_beam_idx:tx_beam_idx+1]  # Use first beam

        # Get antenna configurations
        ant_het_tx = self._get_ant_het_tx()
        ant_het_rx = self._get_ant_het_rx()
        try:
            # Calculate RSRP for all panels at once
            RSRP_pred, gamma_gains, b_vectors = self.calculate_RSRP_with_steering_vectors(
                Rs=pred_Rs,
                path_aod=pred_aod_angles,
                path_aoa=pred_aoa_angles,
                ant_orient_panels=ant_orient_panels,
                F_beam=F_beam,
                W_steering_vectors=W_steering_vectors,
                ant_het_tx=ant_het_tx,
                ant_het_rx=ant_het_rx,
                Nry=self.config.Nry,
                Nrz=self.config.Nrz,
                dy=self.config.dy,
                dz=self.config.dz,
                Nty=self.config.Nty,
                Ntz=self.config.Ntz
            )

            RSRP_pred = RSRP_pred.reshape((self.config.num_orient, -1))

            # Extract RSRP for each panel from the output
            RSRP_results = []
            for panel_idx in range(self.n_panels):
                RSRP_results.append(RSRP_pred[panel_idx].flatten())

        except Exception as e:
            # print(f"Error calculating RSRP for user {user_idx}: {str(e)}")
            # Return zeros for all panels if there's an error
            RSRP_results = [np.zeros(num_azimuth_points) for _ in range(self.n_panels)]

        # Calculate beamformed channel gain for all panels
        channel_gains_all_panels = self.calculate_beamformed_channel_gain(
            channel, F_beam, W_steering_vectors
        )

        # Extract channel gains for each panel
        channel_gains_per_panel = []
        for panel_idx in range(self.n_panels):
            channel_gains_per_panel.append(channel_gains_all_panels[panel_idx])

        return {
            'azimuth_angles': azimuth_angles,
            'elevation_angles': elevation_angles,
            'RSRP_panels': RSRP_results,
            'channel_gains_panels': channel_gains_per_panel,
            'steering_vectors': W_steering_vectors,
            'F_beam': F_beam
        }

    def analyze_beam_patterns_all_users(self,
                                        pred_Rs: np.ndarray,
                                        pred_aod_angles: np.ndarray,
                                        pred_aoa_angles: np.ndarray,
                                        ant_orient_panels: np.ndarray,
                                        channels: np.ndarray,
                                        azimuth_range: Tuple[float, float] = (-np.pi, np.pi),
                                        elevation_fixed: float = np.pi/2,
                                        num_azimuth_points: int = 360,
                                        tx_beam_idx:int = 35) -> List[Dict[str, Any]]:
        """
        Analyze beam patterns for all users.

        Args:
            pred_Rs: Predicted spatial correlation matrices for all users
            pred_aod_angles: Predicted AoD angles for all users
            pred_aoa_angles: Predicted AoA angles for all users
            ant_orient_panels: Antenna orientations for all panels
            channels: Channel matrices for all users
            azimuth_range: Range of azimuth angles to analyze
            elevation_fixed: Fixed elevation angle for azimuth cut
            num_azimuth_points: Number of azimuth points to sample

        Returns:
            List[Dict[str, Any]]: Analysis results for all users
        """
        num_users = pred_Rs.shape[0]
        results = []

        for user_idx in tqdm(range(num_users), desc="Analyzing beam patterns", unit="user"):
            try:
                user_result = self.analyze_beam_patterns_for_user(
                    pred_Rs=pred_Rs[user_idx],
                    pred_aod_angles=pred_aod_angles[user_idx],
                    pred_aoa_angles=pred_aoa_angles[user_idx],
                    ant_orient_panels=ant_orient_panels[user_idx*self.config.num_orient:(user_idx+1)*self.config.num_orient],
                    channel=channels[user_idx*self.config.num_orient:(user_idx+1)*self.config.num_orient],
                    azimuth_range=azimuth_range,
                    elevation_fixed=elevation_fixed,
                    num_azimuth_points=num_azimuth_points,
                    tx_beam_idx=tx_beam_idx
                )
                results.append(user_result)

            except Exception as e:
                print(f"Error analyzing user {user_idx}: {str(e)}")
                results.append(None)

        return results

    def plot_beam_patterns(self,
                           analysis_results: List[Dict[str, Any]],
                           user_indices: Optional[List[int]] = None,
                           save_path: Optional[str] = None,
                           show_plots: bool = True,
                           normalize_across_panels: bool = False) -> None:
        """
        Plot beam patterns for selected users.

        Args:
            analysis_results: Results from analyze_beam_patterns_all_users
            user_indices: List of user indices to plot (None for all)
            save_path: Path to save plots (None for no saving)
            show_plots: Whether to display plots
            normalize_across_panels: If True, normalize to the global peak across all panels; else per panel
        """
        if user_indices is None:
            user_indices = list(range(len(analysis_results)))

        for user_idx in user_indices:
            if user_idx >= len(analysis_results) or analysis_results[user_idx] is None:
                continue

            result = analysis_results[user_idx]
            azimuth_angles = result['azimuth_angles']
            RSRP_panels = result['RSRP_panels']
            channel_gains_panels = result['channel_gains_panels']

            # Compute normalization factors
            if normalize_across_panels:
                global_rsrp_max = np.max([np.max(np.abs(r)) for r in RSRP_panels])
                global_ch_max = np.max([np.max(np.abs(c)) for c in channel_gains_panels])
            else:
                global_rsrp_max = None
                global_ch_max = None

            # Create subplots for each panel (cartesian and polar)
            fig, axes = plt.subplots(2, self.n_panels, figsize=(5 * self.n_panels, 10),
                                    subplot_kw={"projection": None})
            if self.n_panels == 1:
                axes = np.array([[axes[0]], [axes[1]]])

            for panel_idx in range(self.n_panels):
                # --- Cartesian Plot ---
                ax = axes[0, panel_idx]
                if normalize_across_panels:
                    RSRP_normalized = RSRP_panels[panel_idx] / (global_rsrp_max + 1e-16)
                    channel_normalized = channel_gains_panels[panel_idx] / (global_ch_max + 1e-16)
                else:
                    rsrp_max = np.max(np.abs(RSRP_panels[panel_idx]))
                    ch_max = np.max(np.abs(channel_gains_panels[panel_idx]))
                    if rsrp_max > 1e-16:
                        RSRP_normalized = RSRP_panels[panel_idx] / rsrp_max
                    else:
                        RSRP_normalized = np.zeros_like(RSRP_panels[panel_idx])
                    if ch_max > 1e-16:
                        channel_normalized = channel_gains_panels[panel_idx] / ch_max
                    else:
                        channel_normalized = np.zeros_like(channel_gains_panels[panel_idx])

                RSRP_dB = 10 * np.log10(RSRP_normalized)
                channel_dB = 10 * np.log10(channel_normalized)

                ax.plot(np.degrees(azimuth_angles), RSRP_dB, 'b-', label='RSRP (Path-based)')
                ax.plot(np.degrees(azimuth_angles), channel_dB, 'r--', label='Channel Gain')
                ax.set_xlabel('Azimuth Angle (degrees)')
                ax.set_ylabel('Normalized power (dB)')
                ax.grid(True)
                ax.legend()
                ax.set_ylim([-30, 5])

                # --- Polar Plot ---
                axp = plt.subplot2grid((2, self.n_panels), (1, panel_idx), polar=True, fig=fig)
                axp.plot(azimuth_angles, RSRP_normalized, 'b-', label='RSRP (Path-based)')
                axp.plot(azimuth_angles, channel_normalized, 'r--', label='Channel Gain')
                axp.set_theta_zero_location('N')
                axp.set_theta_direction(-1)
                axp.set_rticks([0.25, 0.5, 0.75, 1.0])
                axp.set_rlabel_position(135)
                axp.legend()

            plt.tight_layout()

            if save_path:
                plt.savefig(f"{save_path}_user_{user_idx}.png", dpi=300, bbox_inches='tight')

            if show_plots:
                plt.show()
            else:
                plt.close()

    def _get_ant_het_tx(self) -> List:
        """Get transmit antenna configuration."""
        alpha_tx, beta_tx, gamma_tx = self.config.tx_orient
        return [0, 0, alpha_tx, beta_tx, gamma_tx, self.config.tx_slant, self.config.tx_pattern]

    def _get_ant_het_rx(self) -> List:
        """Get receive antenna configuration."""
        return [0, 0, 0, 0, 0, self.config.rx_slant, self.config.rx_pattern]

    def save_panel_plots_separately(self, analysis_result: Dict[str, Any], user_idx: int, save_dir: str = '.', prefix: str = '', normalize_across_panels: bool = False):
        """
        Save each panel's cartesian and polar plot as separate PDF files.
        Args:
            analysis_result: Single result dict from analyze_beam_patterns_for_user
            user_idx: User index
            save_dir: Directory to save PDFs
            prefix: Optional prefix for filenames
            normalize_across_panels: If True, normalize to the global peak across all panels; else per panel
        """
        import os
        os.makedirs(save_dir, exist_ok=True)
        azimuth_angles = analysis_result['azimuth_angles']
        RSRP_panels = analysis_result['RSRP_panels']
        channel_gains_panels = analysis_result['channel_gains_panels']
        n_panels = len(RSRP_panels)
        # Compute normalization factors
        if normalize_across_panels:
            global_rsrp_max = np.max([np.max(np.abs(r)) for r in RSRP_panels])
            global_ch_max = np.max([np.max(np.abs(c)) for c in channel_gains_panels])
        else:
            global_rsrp_max = None
            global_ch_max = None
        for panel_idx in range(n_panels):
            # --- Normalization ---
            if normalize_across_panels:
                RSRP_normalized = RSRP_panels[panel_idx] / (global_rsrp_max + 1e-16)
                channel_normalized = channel_gains_panels[panel_idx] / (global_ch_max + 1e-16)
            else:
                rsrp_max = np.max(np.abs(RSRP_panels[panel_idx]))
                ch_max = np.max(np.abs(channel_gains_panels[panel_idx]))
                if rsrp_max > 1e-16:
                    RSRP_normalized = RSRP_panels[panel_idx] / rsrp_max
                else:
                    RSRP_normalized = np.zeros_like(RSRP_panels[panel_idx])
                if ch_max > 1e-16:
                    channel_normalized = channel_gains_panels[panel_idx] / ch_max
                else:
                    channel_normalized = np.zeros_like(channel_gains_panels[panel_idx])
            RSRP_dB = 10 * np.log10(RSRP_normalized + 1e-10)
            channel_dB = 10 * np.log10(channel_normalized + 1e-10)
            # --- Cartesian Plot ---
            fig_cart, ax_cart = plt.subplots(figsize=(6, 4))
            ax_cart.plot(np.degrees(azimuth_angles), RSRP_dB, 'b-', label='Traced paths')
            ax_cart.plot(np.degrees(azimuth_angles), channel_dB, 'r--', label='CSI')
            ax_cart.set_xlabel('Azimuth Angle (degrees)')
            ax_cart.set_ylabel('Normalized power (dB)')
            ax_cart.grid(True)
            ax_cart.legend()
            ax_cart.set_ylim([-30, 5])
            cartesian_path = os.path.join(save_dir, f'{prefix}user_{user_idx}_panel_{panel_idx}_cartesian.pdf')
            fig_cart.tight_layout()
            fig_cart.savefig(cartesian_path, bbox_inches='tight')
            plt.close(fig_cart)
            # --- Polar Plot ---
            fig_polar = plt.figure(figsize=(6, 6))
            axp = fig_polar.add_subplot(111, polar=True)
            axp.plot(azimuth_angles, RSRP_normalized, 'b-', label='Traced paths')
            axp.plot(azimuth_angles, channel_normalized, 'r--', label='CSI')
            axp.set_theta_zero_location('N')
            axp.set_theta_direction(-1)
            axp.set_rticks([0.25, 0.5, 0.75, 1.0])
            axp.set_rlabel_position(135)
            axp.legend()
            fig_polar.tight_layout()
            fig_polar.savefig(os.path.join(save_dir, f'{prefix}user_{user_idx}_panel_{panel_idx}_polar.pdf'), bbox_inches='tight')
            plt.close(fig_polar)

    def plot_bs_azimuth_cut_with_traced_paths(self, channels: np.ndarray, ant_orient_panels: np.ndarray, panel_idx: int, ue_beam_idx: int, config, Rs, path_aod, path_aoa, elevation_fixed: float = np.pi/2, num_azimuth_points: int = 360, save_path: str = None, show_title: bool = True):
        """
        For a fixed UE beam and panel, produce an azimuth cut for the BS (transmit) at a given elevation, plotting both CSI and traced path RSRP.
        Args:
            channels: Channel matrices for all panels, shape (num_panels, Nr, Nt, 1, K) or (num_panels, Nr, Nt, K)
            ant_orient_panels: Antenna orientations for all panels (num_panels, ...)
            panel_idx: Panel index (for labeling)
            ue_beam_idx: Index of the UE DFT beam to use
            config: Configuration object (for antenna sizes)
            Rs: Path spatial correlation matrix for the user (all panels)
            path_aod: Path AoD angles for the user (all panels)
            path_aoa: Path AoA angles for the user (all panels)
            elevation_fixed: Elevation angle for the azimuth cut
            num_azimuth_points: Number of azimuth points
            save_path: Path to save the plot as PDF (if not None)
            show_title: If True, show plot titles; if False, omit them.
        """
        # Generate DFT codebook for UE (receiver)
        W_ue = gen_DFT_codebook(config.Nry, config.Nrz)  # Shape: (Nr, num_ue_beams)
        ue_beam = W_ue[:, ue_beam_idx:ue_beam_idx+1]  # Shape: (Nr, 1)
        # Generate azimuth angles for BS
        azimuth_angles = np.linspace(-np.pi, np.pi, num_azimuth_points)
        elevation_angles = np.full_like(azimuth_angles, elevation_fixed)
        # Generate steering vectors for BS (transmitter)
        F_steering_vectors = self.generate_steering_vectors(
            azimuth_angles, elevation_angles,
            config.Nty, config.Ntz,
            config.dy, config.dz
        )  # Shape: (num_azimuth_points, Nt)
        # Prepare channel for selected panel
        channel = np.squeeze(channels[panel_idx])  # (Nr, Nt, K)
        Nr, Nt, K = channel.shape
        num_panels = channels.shape[0]
        # For each azimuth, calculate the beamformed gain and RSRP for all panels, then index the desired panel
        gains = np.zeros(num_azimuth_points, dtype=np.float64)
        rsrp_vals = np.zeros(num_azimuth_points, dtype=np.float64)
        for i in range(num_azimuth_points):
            F_vec = F_steering_vectors[i].reshape(Nt, 1)  # (Nt, 1)
            # --- CSI-based gain (for selected panel) ---
            gain_sum = 0.0
            for k in range(K):
                H = channel[:, :, k]  # (Nr, Nt)
                gain = np.abs(ue_beam.conj().T @ H @ F_vec)**2  # scalar
                gain_sum += gain.squeeze()
            gains[i] = gain_sum
            # --- Traced path RSRP (for all panels, then index) ---
            # Use F_vec as F_orig, ue_beam as W_orig
            rsrp_all_panels, _, _ = calculate_RSRP(
                Rs=Rs,
                path_aod=path_aod,
                path_aoa=path_aoa,
                ant_orient_panels=ant_orient_panels,
                ant_het_tx=self._get_ant_het_tx(),
                ant_het_rx=self._get_ant_het_rx(),
                F_orig=F_vec,
                W_orig=ue_beam,
                Nry=config.Nry,
                Nrz=config.Nrz,
                dy=config.dy,
                dz=config.dz,
                Nty=config.Nty,
                Ntz=config.Ntz
            )
            # rsrp_all_panels shape: (num_panels,) or (num_panels, 1)
            rsrp_panel = rsrp_all_panels[panel_idx]
            rsrp_vals[i] = rsrp_panel.squeeze() if hasattr(rsrp_panel, 'squeeze') else rsrp_panel
        # Normalize
        if np.max(gains) > 1e-16:
            gains_norm = gains / np.max(gains)
        else:
            gains_norm = np.zeros_like(gains)
        if np.max(rsrp_vals) > 1e-16:
            rsrp_norm = rsrp_vals / np.max(rsrp_vals)
        else:
            rsrp_norm = np.zeros_like(rsrp_vals)
        # Plot
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(np.degrees(azimuth_angles), 10 * np.log10(rsrp_norm + 1e-10), 'b-', label='Traced paths')
        ax.plot(np.degrees(azimuth_angles), 10 * np.log10(gains_norm + 1e-10), 'r--', label='CSI')
        ax.set_xlabel('BS Azimuth Angle (degrees)')
        ax.set_ylabel('Normalized power (dB)')
        if show_title:
            ax.set_title(f'Panel {panel_idx}, UE Beam {ue_beam_idx}, Elevation {np.degrees(elevation_fixed):.1f}°')
        ax.grid(True)
        ax.legend()
        ax.set_ylim([-30, 5])
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, bbox_inches='tight')
        plt.close(fig)
        # Polar plot
        figp = plt.figure(figsize=(6, 6))
        axp = figp.add_subplot(111, polar=True)
        axp.plot(azimuth_angles, rsrp_norm, 'b-', label='Traced paths')
        axp.plot(azimuth_angles, gains_norm, 'r--', label='CSI')
        if show_title:
            axp.set_title(f'Panel {panel_idx}, UE Beam {ue_beam_idx}, Elevation {np.degrees(elevation_fixed):.1f}° (Polar)', va='bottom')
        axp.set_theta_zero_location('N')
        axp.set_theta_direction(-1)
        axp.set_rticks([0.25, 0.5, 0.75, 1.0])
        axp.set_rlabel_position(135)
        axp.legend()
        figp.tight_layout()
        if save_path:
            polar_path = save_path.replace('.pdf', '_polar.pdf')
            figp.savefig(polar_path, bbox_inches='tight')
        plt.close(figp)


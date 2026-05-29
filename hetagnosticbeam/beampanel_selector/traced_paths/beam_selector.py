import numpy as np
from tqdm import tqdm

from ..base_selector.beam_selector import BaseBeamSelector
from ...config.beam_selection import HetBeamPredictorConfig
from ...beam_signal.utils import generate_received_powers_corrected, gen_DFT_codebook,reshape_precoder,gen_angle_limited_codebook,estimate_rssi_rsrp_snr,dBm_to_linear,dB_to_linear
from ...path_tracer.utils import calculate_RSRP


# Import beam selection utility functions (assuming they exist)
from ..base_selector.utils import (
    decouple_via_best_beampair_custom,
    evaluate_beam_selection
)


class TracedPathsBeamSelector(BaseBeamSelector):
    """
    Static Heterogeneous Agnostic Beam Selector that uses path prediction for beam selection.
    """

    def __init__(self,
                 config: HetBeamPredictorConfig,
                 train_data: dict = None,
                 test_data: dict = None,
                 val_data: dict = None):
        """
        Initialize the StaticHetAgnosticBeamSelector.

        Args:
            config: Configuration object containing all parameters
            train_data: Training data
            test_data: Test data
            val_data: Validation data   
        """
        self.config = config
        self.train_data = train_data
        self.test_data = test_data
        self.val_data = val_data

        # Beam selection parameters
        self.n_panels = config.num_orient
        self.panel_sel_app = "order"

    def fit(self, *args, **kwargs):
        raise NotImplementedError("GenieAidedBeamSelector does not support saving.")


    def evaluate(self,*args, **kwargs):
        """
        Evaluate the beam selection performance on test data.

        Args:
            *args, **kwargs: Additional arguments

        Returns:
            dict: Evaluation results containing SE, best_rx_power, best_rx_SNR
        """
        print("Evaluating beam selection performance...")

        # Calculate true RSRP from path data
        path_RSRP, _, _ = self.calculate_RSRP_path_all_users(
            pred_Rs=self.test_data["Rs"],
            pred_aod_angles=self.test_data["path_aod"],
            pred_aoa_angles=self.test_data["path_aoa"],
            ant_orient_panels=self.test_data["ant_orientations"]
        )

        # Generate received powers from channels
        # rx_powers, rx_SNRs = generate_received_powers_corrected(
        #     self.test_data['channels'],
        #     self._get_W_orig(),
        #     self._get_F_orig(),
        #     Pt_per_sc_dBm=self.config.Pt_per_sc_dBm,
        #     Pn_per_sc_dBm=self.config.Pn_per_sc_dBm
        # )

        estimated_metrics = estimate_rssi_rsrp_snr(self.test_data['channels'],F=self._get_F_orig(),W=self._get_W_orig(),
                                Pt_dBm=self.config.Pt_per_sc_dBm,Pn_dBm=self.config.Pn_per_sc_dBm)
        rx_powers = dBm_to_linear(estimated_metrics['rsrp_est_dBm']) #linear scale
        rx_SNRs = dB_to_linear(estimated_metrics['snr_est_dB']) # linear scale

        # Decouple beam and user measurements using imported function
        rx_powers_BS, rx_powers_UE, rx_SNR_BS, rx_SNR_UE = decouple_via_best_beampair_custom(
            rx_powers, rx_SNRs, M_BS=self.config.M_BS, M_UE=self.config.M_UE
        )

        path_rx_powers_BS, path_rx_powers_UE, _, _ = decouple_via_best_beampair_custom(
            path_RSRP, rx_SNRs, M_BS=self.config.M_BS, M_UE=self.config.M_UE
        )

        results_path = evaluate_beam_selection(
            path_rx_powers_UE, rx_powers_UE, rx_SNR_UE, self.config.M_UE*self.config.num_orient, M_UE=self.config.M_UE,
            no_of_panels=self.n_panels, panel_sel_app=self.panel_sel_app
        )

        return results_path

    def calculate_RSRP_path_all_users(self, pred_Rs, pred_aod_angles, pred_aoa_angles, ant_orient_panels):
        """Calculate RSRP measurements for all users using predicted path information."""
        num_users = pred_Rs.shape[0]

        # Initialize output arrays
        RSRP_predictions = []
        gamma_gains_all = []
        b_vectors_all = []

        # Get antenna configurations
        ant_het_tx = self._get_ant_het_tx()
        ant_het_rx = self._get_ant_het_rx()
        F_orig = self._get_F_orig()
        W_orig = self._get_W_orig()

        # Loop over all users
        for i in tqdm(range(num_users), desc="Calculating RSRP for users", unit="user"):
            try:
                RSRP_train_pred, gamma_gains_panels, b_vectors_every_panel_and_beam = calculate_RSRP(
                    Rs=pred_Rs[i],
                    path_aod=pred_aod_angles[i],
                    path_aoa=pred_aoa_angles[i],
                    ant_orient_panels=ant_orient_panels[i * self.n_panels:(i + 1) * self.n_panels],
                    ant_het_tx=ant_het_tx,
                    ant_het_rx=ant_het_rx,
                    F_orig=F_orig,
                    W_orig=W_orig,
                    Nry=self.config.Nry,
                    Nrz=self.config.Nrz,
                    dy=self.config.dy,
                    dz=self.config.dz,
                    Nty=self.config.Nty,
                    Ntz=self.config.Ntz
                )

                RSRP_predictions.append(RSRP_train_pred.reshape((self.n_panels, -1)))
                gamma_gains_all.append(gamma_gains_panels)
                b_vectors_all.append(b_vectors_every_panel_and_beam)

            except Exception as e:
                print(f"Error calculating RSRP for user {i}: {str(e)}")
                RSRP_predictions.append(np.nan)
                gamma_gains_all.append(None)
                b_vectors_all.append(None)

        return np.vstack(RSRP_predictions), gamma_gains_all, b_vectors_all

    def _get_ant_het_tx(self):
        """Get transmit antenna configuration."""
        alpha_tx, beta_tx, gamma_tx = self.config.tx_orient
        return [0, 0, alpha_tx, beta_tx, gamma_tx, self.config.tx_slant, self.config.tx_pattern]

    def _get_ant_het_rx(self):
        """Get receive antenna configuration."""
        return [0, 0, 0, 0, 0, self.config.rx_slant, self.config.rx_pattern]

    def _get_W_orig(self):
        """Get receive beamforming matrix using imported function."""
        if self.config.ue_codebook == "dft":
            W_orig = gen_DFT_codebook(self.config.Nry,self.config.Nrz)
        elif self.config.ue_codebook == "angle_limited":
            W_orig = gen_angle_limited_codebook(self.config.Nry,self.config.Nrz,azimuth_range=(-60, 60),elevation_range=(30, 150),azimuth_samples=self.config.Nry,elevation_samples=self.config.Nrz)

        return W_orig
        # return reshape_precoder(W_orig, self.config.Nry, self.config.Nrz)

    def _get_F_orig(self):
        """Get transmit beamforming matrix using imported function."""
        F_orig = gen_DFT_codebook(self.config.Nty, self.config.Ntz)
        return F_orig
        # return reshape_precoder(F_orig, self.config.Nty, self.config.Ntz)

    def save(self, filepath, *args, **kwargs):
        raise NotImplementedError("GenieAidedBeamSelector does not support saving.")

    def load(self, filepath, *args, **kwargs):
        raise NotImplementedError("GenieAidedBeamSelector does not support loading.")


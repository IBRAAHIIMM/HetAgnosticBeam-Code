from ..base_selector.beam_selector import BaseBeamSelector
from ...config.beam_selection import HetBeamPredictorConfig
from ...beam_signal.utils import gen_DFT_codebook,generate_received_powers_corrected,gen_angle_limited_codebook,estimate_rssi_rsrp_snr,dBm_to_linear,dB_to_linear
from ..base_selector.utils import decouple_via_best_beampair_custom,evaluate_beam_selection



class GenieAidedBeamSelector(BaseBeamSelector):
    """
    Genie-aided beam selector that uses ground truth for evaluation.
    Only the evaluate method is implemented; fit, save, and load are not required.
    """

    def __init__(self,config: HetBeamPredictorConfig,
                 train_data: dict = None,
                 test_data: dict = None,
                 val_data: dict = None):
        """
        Initialize the GenieAidedBeamSelector.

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

        self.UE_rx_power_test = None
        self.UE_rx_snr_test = None


    # def _get_W_orig(self):
    #     """Get receive beamforming matrix using imported function."""
    #     W_orig = gen_DFT_codebook(self.config.Nry, self.config.Nrz)
    #     return W_orig
    #     # return reshape_precoder(W_orig, self.config.Nry, self.config.Nrz)

    def _get_W_orig(self):
        """Get receive beamforming matrix using imported function."""
        if self.config.ue_codebook == "dft":
            W_orig = gen_DFT_codebook(self.config.Nry,self.config.Nrz)
        elif self.config.ue_codebook == "angle_limited":
            W_orig = gen_angle_limited_codebook(self.config.Nry,self.config.Nrz,azimuth_range=(-60, 60),elevation_range=(30, 150),azimuth_samples=self.config.Nry,elevation_samples=self.config.Nrz)

        return W_orig

    def _get_F_orig(self):
        """Get transmit beamforming matrix using imported function."""
        F_orig = gen_DFT_codebook(self.config.Nty, self.config.Ntz)
        return F_orig

    def fit(self, *args, **kwargs):

        #get the codebooks
        W_orig = self._get_W_orig()
        F_orig = self._get_F_orig()

        #rx_power_test,rx_SNR_test = generate_received_powers_corrected(self.test_data["channels"],W_orig,F_orig,self.config.Pt_per_sc_dBm,self.config.Pn_per_sc_dBm)

        
        estimated_metrics = estimate_rssi_rsrp_snr(self.test_data['channels'],F=F_orig,W=W_orig,Pt_dBm=self.config.Pt_per_sc_dBm,
                                                        Pn_dBm=self.config.Pn_per_sc_dBm,signal_type=self.config.signal_type)
        rx_power_test = dBm_to_linear(estimated_metrics['rsrp_est_dBm']) # linear scale
        rx_SNR_test = dB_to_linear(estimated_metrics['snr_true_dB']) # linear scale


        rx_powers_BS, self.UE_rx_power_test, rx_SNR_BS, self.UE_rx_snr_test = decouple_via_best_beampair_custom(
            rx_power_test, rx_SNR_test, self.config.M_BS, self.config.M_UE,
        )

    def evaluate(self, *args, **kwargs):
        # Use ground truth rx_power_test as both predicted_measurements and rx_power_test
        return evaluate_beam_selection(
            self.UE_rx_power_test,  # predicted_measurements
            self.UE_rx_power_test,  # rx_power_test
            self.UE_rx_snr_test,
            self.config.M_UE * self.config.num_orient,
            self.config.M_UE,
            no_of_panels=self.config.num_orient,
            panel_sel_app=self.config.panel_sel_app,
        )

    def save(self, filepath, *args, **kwargs):
        raise NotImplementedError("GenieAidedBeamSelector does not support saving.")

    def load(self, filepath, *args, **kwargs):
        raise NotImplementedError("GenieAidedBeamSelector does not support loading.")

# Assume evaluate_beam_selection and its dependencies are imported or defined elsewhere


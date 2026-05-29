import os
import numpy as np
from tqdm import tqdm
import pickle

from ..base_selector.beam_selector import BaseBeamSelector
# Import required modules (assuming they exist)
from .path_predictors import CountBasedPredictor, ImprovedCountBasedPredictor, HierarchicalGridPredictor
# from hybrid_path_predictor_trial import UpgradedHybridPredictor
# from set_based_attention_path_predictor import EnhancedDeepSetsPredictor
from ...config.beam_selection import HetBeamPredictorConfig
from ...beam_signal.utils import generate_received_powers_corrected, gen_DFT_codebook,reshape_precoder,gen_angle_limited_codebook,estimate_rssi_rsrp_snr,dBm_to_linear,dB_to_linear
from ...path_tracer.utils import calculate_RSRP


# Import beam selection utility functions (assuming they exist)
from ..base_selector.utils import (
    decouple_via_best_beampair_custom,
    evaluate_beam_selection
)


class StaticHetAgnosticBeamSelector(BaseBeamSelector):
    """
    Static Heterogeneous Agnostic Beam Selector that uses path prediction for beam selection.
    """

    def __init__(self,
                 config: HetBeamPredictorConfig,
                 retrain_predictor: bool = False,
                 model_output_dir: str = None,
                 model_filename: str = None,
                 history_filename: str = None,
                 train_data: dict = None,
                 test_data: dict = None,
                 val_data: dict = None,
                 path_angle_grid_generator = None,
                 path_matrix_formatter = None):
        """
        Initialize the StaticHetAgnosticBeamSelector.

        Args:
            config: Configuration object containing all parametersCountBasedPredictor
            retrain_predictor: Whether to retrain the path predictor or use existing model
            model_output_dir: Directory to save/load the model
            model_filename: Filename for the model
            history_filename: Filename for training history
        """
        self.config = config
        self.retrain_predictor = retrain_predictor
        self.model_output_dir = model_output_dir or config.model_output_dir
        self.model_filename = model_filename or config.model_filename
        self.history_filename = history_filename or config.history_filename
        self.train_data = train_data
        self.test_data = test_data
        self.val_data = val_data

        # Initialize predictor
        self.predictor = None

        # Beam selection parameters
        self.n_panels = config.num_orient
        self.panel_sel_app = "order"

        self.L = config.L_paths
        self.dtrans_dim = config.dtrans_dim
        if train_data is not None and "Rs_formatted" in train_data:
            rs_dtrans_dim = train_data["Rs_formatted"].shape[-1]
            if rs_dtrans_dim != self.dtrans_dim:
                raise ValueError(
                    f"config.dtrans_dim={self.dtrans_dim} does not match "
                    f"train_data['Rs_formatted'].shape[-1]={rs_dtrans_dim}."
                )
        self.grid_size = config.grid_size

        # Data processing classes to recover the paths
        self.path_angle_grid_generator = path_angle_grid_generator
        self.path_matrix_formatter = path_matrix_formatter

    def _get_predictor_class(self):
        """Get the predictor class based on config path_predictor_name."""
        predictor_mapping = {
            "CountBasedPredictor": CountBasedPredictor,
            "ImprovedCountBasedPredictor": ImprovedCountBasedPredictor,
            "HierarchicalGridPredictor": HierarchicalGridPredictor,
            # "UpgradedHybridPredictor": UpgradedHybridPredictor,
            # "EnhancedDeepSetsPredictor": EnhancedDeepSetsPredictor
        }

        predictor_name = getattr(self.config, 'path_predictor_name', 'CountBasedPredictor')

        if predictor_name not in predictor_mapping:
            raise ValueError(f"Unknown predictor type: {predictor_name}. "
                             f"Available predictors: {list(predictor_mapping.keys())}")

        return predictor_mapping[predictor_name]

    def fit(self, *args, **kwargs):
        """
        Fit the beam selection model to training data.

        Args:
            *args, **kwargs: Additional arguments
        """
        print("Starting beam selector training...")


        # Train or load path predictor
        if self.retrain_predictor:
            self._train_path_predictor()
        else:
            self._load_path_predictor()

        print("Beam selector training completed.")


    def _train_path_predictor(self):
        """Train the path predictor model."""
        print("Training path predictor...")

        # Create output directory
        os.makedirs(self.model_output_dir, exist_ok=True)

        # Get predictor class based on config
        PredictorClass = self._get_predictor_class()
        
        # Get predictor name
        predictor_name = getattr(self.config, 'path_predictor_name', 'CountBasedPredictor')
        
        # Create predictor with appropriate parameters
        if predictor_name == 'ImprovedCountBasedPredictor':
            # ImprovedCountBasedPredictor has additional parameters
            self.predictor = PredictorClass(
                self.config.grid_size, 
                self.L, 
                self.dtrans_dim,
                stage1_model_type=getattr(self.config, 'stage1_model_type', 'neural_network'),
                hidden_dim=getattr(self.config, 'hidden_dim', 256),
                num_residual_blocks=getattr(self.config, 'num_residual_blocks', 3),
                beam_width=getattr(self.config, 'beam_width', 3),
                use_beam_search=getattr(self.config, 'use_beam_search', True)
            )
        elif predictor_name == 'HierarchicalGridPredictor':
            # HierarchicalGridPredictor has hierarchical grid parameters
            self.predictor = PredictorClass(
                self.config.grid_size, 
                self.L, 
                self.dtrans_dim,
                stage1_model_type=getattr(self.config, 'stage1_model_type', 'neural_network'),
                spatial_grid_size=getattr(self.config, 'spatial_grid_size', 10),
                num_levels=getattr(self.config, 'num_levels', 3),
                hidden_dim=getattr(self.config, 'hidden_dim', 256),
                num_residual_blocks=getattr(self.config, 'num_residual_blocks', 3),
                beam_width=getattr(self.config, 'beam_width', 3),
                use_beam_search=getattr(self.config, 'use_beam_search', True),
                use_location_in_stage2=getattr(self.config, 'use_location_in_stage2', False),
                x_range=self.config.x_range,
                y_range=self.config.y_range
            )
        else:
            # Original CountBasedPredictor
            self.predictor = PredictorClass(
                self.config.grid_size, 
                self.L, 
                self.dtrans_dim,
                stage1_model_type=getattr(self.config, 'stage1_model_type', 'xgboost')
            )

        # Train the model
        stage1_hist, stage2_hist, stage3_hist = self.predictor.train(
            UE_locations=self.train_data["UE_locations"][:, 0:2],
            path_aoa=self.train_data["path_aoa_indices_structured"],
            path_aod=self.train_data["path_aod_indices_structured"],
            path_vectors=self.train_data["Rs_formatted"],
            stage1_epochs=self.config.stage1_epochs,
            stage2_epochs=self.config.stage2_epochs,
            stage3_epochs=self.config.stage3_epochs
        )

        # Save the trained model
        self.predictor.save(self.model_output_dir, self.model_filename)

        # Save training history
        history_save_path = os.path.join(self.model_output_dir, self.history_filename)
        np.savez(history_save_path,
                 stage1_hist=stage1_hist,
                 stage2_hist=stage2_hist,
                 stage3_hist=stage3_hist)

        print(f"Path predictor training completed. Model saved to: {self.model_output_dir}")

    def _load_path_predictor(self):
        """Load existing path predictor model."""
        predictor_name = getattr(self.config, 'path_predictor_name', 'CountBasedPredictor')
        print(f"Loading existing path predictor: {predictor_name}...")
        print(f"  Model directory: {self.model_output_dir}")
        print(f"  Model filename: {self.model_filename}")

        try:
            # Get predictor class based on config
            PredictorClass = self._get_predictor_class()

            self.predictor = PredictorClass.load(
                self.model_output_dir, self.model_filename
            )
            print(f"✓ {predictor_name} loaded successfully!")
        except Exception as e:
            print(f"✗ Error loading path predictor: {e}")
            print(f"\nExpected model at: {self.model_output_dir}/{self.model_filename}/")
            print("Falling back to training new model...")
            self._train_path_predictor()

    def evaluate(self, skip_path_predictor=False,*args, **kwargs):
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

        # # Generate received powers from channels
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

        results_pred = None
        if(skip_path_predictor == False):
            # Get test locations
            test_locations = self.test_data["UE_locations"][:, 0:2]

            # Predict path information
            pred_aoa, pred_aod, pred_vectors = self.predictor.predict(test_locations, debug=True)

            # Convert predictions to angles
            pred_aoa_angles, pred_aod_angles, valid_mask = self.path_angle_grid_generator.get_predicted_angles(
                pred_aoa, pred_aod
            )

            # Reconstruct spatial correlation matrices
            pred_Rs = self.path_matrix_formatter.recompose(pred_vectors)

            # Calculate RSRP predictions
            pred_RSRP, _, _ = self.calculate_RSRP_path_all_users(
                pred_Rs=pred_Rs,
                pred_aod_angles=pred_aod_angles,
                pred_aoa_angles=pred_aoa_angles,
                ant_orient_panels=self.test_data["ant_orientations"]
            )

            pred_rx_powers_BS, pred_rx_powers_UE, _, _ = decouple_via_best_beampair_custom(
                pred_RSRP, rx_SNRs, M_BS=self.config.M_BS, M_UE=self.config.M_UE
            )
            # Evaluate beam selection using imported function
            results_pred = evaluate_beam_selection(
                pred_rx_powers_UE, rx_powers_UE, rx_SNR_UE, self.config.M_UE*self.config.num_orient, M_UE=self.config.M_UE,
                no_of_panels=self.n_panels, panel_sel_app=self.panel_sel_app
            )

        print("Beam selection evaluation completed.")
        return results_pred, results_path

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
        """
        Save the fitted beam selection model to disk.

        Args:
            filepath: Path to save the model
            *args, **kwargs: Additional arguments
        """
        os.makedirs(filepath, exist_ok=True)

        # Save predictor
        if self.predictor:
            self.predictor.save(filepath, "path_predictor")


        # Save configuration
        config_path = os.path.join(filepath, "config.pkl")
        with open(config_path, 'wb') as f:
            pickle.dump(self.config, f)

        print(f"Beam selector saved to: {filepath}")

    def load(self, filepath, *args, **kwargs):
        """
        Load a fitted beam selection model from disk.

        Args:
            filepath: Path to load the model from
            *args, **kwargs: Additional arguments
        """
        # Load configuration first to determine predictor type
        config_path = os.path.join(filepath, "config.pkl")
        if os.path.exists(config_path):
            import pickle
            with open(config_path, 'rb') as f:
                self.config = pickle.load(f)
        
        # Load predictor based on config
        predictor_path = os.path.join(filepath, "path_predictor")
        if os.path.exists(predictor_path):
            # Get predictor class from config
            PredictorClass = self._get_predictor_class()
            
            self.predictor = PredictorClass.load(
                filepath, "path_predictor"
            )

        print(f"Beam selector loaded from: {filepath}")


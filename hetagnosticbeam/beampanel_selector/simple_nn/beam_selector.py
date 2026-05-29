import os
import numpy as np
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Dense
from keras.optimizers import Adam

import matplotlib.pyplot as plt

from ..base_selector.beam_selector import BaseBeamSelector
from ...beam_signal.utils import generate_received_powers_corrected,gen_DFT_codebook,gen_angle_limited_codebook,estimate_rssi_rsrp_snr,dBm_to_linear,dB_to_linear
from ...config.beam_selection import HetBeamPredictorConfig

# Import beam selection utility functions (assuming they exist)
from ..base_selector.utils import (
    decouple_via_best_beampair_custom,
    evaluate_beam_selection,
    sweep_beams_panel_pairs,
    calculate_spectral_efficiency,
    select_panel_beam,
    sort_beam_panel_pairs
)


def prepare_data_baseline(config, measurements, measurement_SNRs, UE_locations, ant_orientations, data_split=None):
    """
    Prepare data for baseline model training - formatting only, no splitting.

    Args:
        config: Configuration object
        measurements: Received power measurements
        UE_locations: UE location coordinates
        ant_orientations: Antenna orientations
        data_split: Not used in this simplified version

    Returns:
        dict: Dictionary containing X, Y, Z formatted data
    """
    no_of_panels = config.num_orient

    # Get number of UE measurements
    No_of_meas_UE = int(measurements.shape[0] / no_of_panels)

    # Decouple beam and user measurements using imported function
    rx_powers_BS, UE_measurements, rx_SNR_BS, rx_SNR_UE = decouple_via_best_beampair_custom(
        measurements, measurement_SNRs, config.M_BS, config.M_UE,
    )

    # Normalize UE measurements
    UE_measurements_norm = UE_measurements.reshape(
        (int(UE_measurements.shape[0] / no_of_panels), no_of_panels * UE_measurements.shape[1]))
    UE_measurements_norm = UE_measurements_norm / np.max(UE_measurements_norm, axis=1).reshape(-1, 1)
    UE_measurements_norm = UE_measurements_norm.reshape(UE_measurements.shape)

    if isinstance(config.x_range, (tuple, list)):
        x_range_for_preprocessor = config.x_range[1] - config.x_range[0]
        y_range_for_preprocessor = config.y_range[1] - config.y_range[0]
    else:
        x_range_for_preprocessor = config.x_range
        y_range_for_preprocessor = config.y_range

    # Get UE locations (taking only first 2 coordinates) and normalize
    ue_locations = UE_locations[:, 0:2]
    ue_locations_norm = ue_locations.copy()
    ue_locations_norm[:, 0] /= x_range_for_preprocessor
    ue_locations_norm[:, 1] /= y_range_for_preprocessor
    ue_locations_norm_rep = np.repeat(ue_locations_norm, no_of_panels, axis=0)

    # Normalize antenna orientations
    ant_orientations_norm = ant_orientations / (2 * np.pi)

    # Combine location and orientation data
    X = np.hstack([ue_locations_norm_rep, ant_orientations_norm])
    Y = UE_measurements_norm
    Z = ant_orientations_norm

    return {
        "X": X,
        "Y": Y,
        "Z": Z
    }, {"No_of_meas_UE": No_of_meas_UE}


class BaselineBeamSelector(BaseBeamSelector):
    """
    Baseline Beam Selector that uses a neural network for beam selection prediction.
    """

    def __init__(self,
                 config: HetBeamPredictorConfig,
                 retrain_predictor: bool = False,
                 model_output_dir: str = None,
                 model_filename: str = None,
                 history_filename: str = None,
                 train_data: dict = None,
                 test_data: dict = None,
                 val_data: dict = None):
        """
        Initialize the BaselineBeamSelector.

        Args:
            config: Configuration object containing all parameters
            retrain_predictor: Whether to retrain the path predictor or use existing model
            model_output_dir: Directory to save/load the model
            model_filename: Filename for the model
            history_filename: Filename for training history
        """
        self.config = config
        self.retrain_predictor = retrain_predictor
        self.baseline_model_output_dir = model_output_dir
        self.baseline_model_filename = model_filename
        self.baseline_history_filename = history_filename


        # Initialize predictor
        self.baseline_predictor = None
        self.train_path_data = train_data
        self.test_path_data = test_data   
        self.val_path_data = val_data

        # Beam selection parameters
        self.n_panels = config.num_orient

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

    def fit(self, *args, **kwargs):
        """
        Fit the beam selection model to training data.

        Args:
            train_path_data: Training path data dictionary
            test_path_data: Test path data dictionary
            val_path_data: Validation path data dictionary
            *args, **kwargs: Additional arguments
        """
        print("Starting baseline beam selector training...")

        # Train or load predictor
        if self.retrain_predictor:
            self._train_predictor()
        else:
            self._load_predictor()

        print("Baseline beam selector training completed.")

    def _train_predictor(self):
        """Train the neural network predictor model."""
        print("Training neural network predictor...")

        # Create output directory
        os.makedirs(self.baseline_model_output_dir, exist_ok=True)

        # Generate received powers from channels
        # train_rx_powers, train_rx_snrs = generate_received_powers_corrected(
        #     self.train_path_data['channels'],
        #     self._get_W_orig(),
        #     self._get_F_orig(),
        #     Pt_per_sc_dBm=self.config.Pt_per_sc_dBm,
        #     Pn_per_sc_dBm=self.config.Pn_per_sc_dBm
        # )

        estimated_metrics = estimate_rssi_rsrp_snr(self.train_path_data['channels'],F=self._get_F_orig(),W=self._get_W_orig(),
                                Pt_dBm=self.config.Pt_per_sc_dBm,Pn_dBm=self.config.Pn_per_sc_dBm)

        train_rx_powers = dBm_to_linear(estimated_metrics['rsrp_est_dBm']) #linear scale
        train_rx_snrs = dB_to_linear(estimated_metrics['snr_est_dB']) # linear scale


        # Prepare training data using the baseline function
        training_data, _ = prepare_data_baseline(
            self.config,
            train_rx_powers,
            train_rx_snrs,
            self.train_path_data['UE_locations'],
            self.train_path_data['ant_orientations'],
            data_split=None  # Use all training data
        )

        # # Generate received powers from channels
        # val_rx_powers, val_rx_snrs = generate_received_powers_corrected(
        #     self.val_path_data['channels'],
        #     self._get_W_orig(),
        #     self._get_F_orig(),
        #     Pt_per_sc_dBm=self.config.Pt_per_sc_dBm,
        #     Pn_per_sc_dBm=self.config.Pn_per_sc_dBm
        # )

        estimated_metrics = estimate_rssi_rsrp_snr(self.val_path_data['channels'],F=self._get_F_orig(),W=self._get_W_orig(),
                                Pt_dBm=self.config.Pt_per_sc_dBm,Pn_dBm=self.config.Pn_per_sc_dBm)

        val_rx_powers = dBm_to_linear(estimated_metrics['rsrp_est_dBm']) #linear scale
        val_rx_snrs = dB_to_linear(estimated_metrics['snr_est_dB']) # linear scale



        # Prepare validation data
        val_training_data, _ = prepare_data_baseline(
            self.config,
            val_rx_powers,
            val_rx_snrs,
            self.val_path_data['UE_locations'],
            self.val_path_data['ant_orientations'],
            data_split=None  # Use all validation data
        )

        X_train = training_data["X"]
        Y_train = training_data["Y"]
        X_val = val_training_data["X"]  # Validation features
        Y_val = val_training_data["Y"]  # Validation targets

        print(f"Training data shape: X_train={X_train.shape}, Y_train={Y_train.shape}")
        print(f"Validation data shape: X_val={X_val.shape}, Y_val={Y_val.shape}")

        # Create neural network model
        self.baseline_predictor = Sequential([
            Dense(128, activation='relu', input_dim=X_train.shape[1]),  # First layer with 128 neurons
            Dense(64, activation='relu'),  # Second layer with 64 neurons
            Dense(Y_train.shape[1])  # Output layer: single neuron for regression
        ])

        # Compile the model with Adam optimizer and a suitable loss function
        self.baseline_predictor.compile(
            optimizer=Adam(learning_rate=0.001),  # Default learning rate is 0.001
            loss='mean_squared_error',  # Loss function for regression tasks
            metrics=['mae']  # Additional metric: Mean Absolute Error
        )

        # Train the model on the training data
        history = self.baseline_predictor.fit(
            X_train, Y_train,
            validation_data=(X_val, Y_val),  # Validation data
            epochs=50,  # Number of epochs (adjust for your dataset)
            batch_size=32,  # Batch size (adjust based on computational resources)
            verbose=2  # Print training progress
        )

        # Save the trained model
        model_save_path = os.path.join(self.baseline_model_output_dir, f"{self.baseline_model_filename}.keras")
        self.baseline_predictor.save(model_save_path)

        # Save training history
        history_save_path = os.path.join(self.baseline_model_output_dir, self.baseline_history_filename)
        np.savez(history_save_path,
                 loss=history.history['loss'],
                 val_loss=history.history['val_loss'],
                 mae=history.history['mae'],
                 val_mae=history.history['val_mae'])

        print(f"Neural network predictor training completed. Model saved to: {model_save_path}")

    def _load_predictor(self):
        """Load existing neural network predictor model."""
        print("Loading existing neural network predictor...")

        try:
            model_save_path = os.path.join(self.baseline_model_output_dir, f"{self.baseline_model_filename}.keras")
            self.baseline_predictor = tf.keras.models.load_model(model_save_path)
            print("Neural network predictor loaded successfully.")
        except Exception as e:
            print(f"Error loading neural network predictor: {e}")
            print("Falling back to training new model...")
            self._train_predictor()

    def evaluate(self, *args, **kwargs):
        """
        Evaluate the beam selection performance on test data.

        Args:
            channel_data: Channel data for evaluation (not used in baseline)
            true_beams: True beam indices for evaluation (not used in baseline)
            *args, **kwargs: Additional arguments

        Returns:
            dict: Evaluation results containing SE, best_rx_power, best_rx_SNR
        """
        print("Evaluating baseline beam selection performance...")

        # # Generate received powers from channels
        # test_rx_powers, test_rx_snrs = generate_received_powers_corrected(
        #     self.test_path_data['channels'],
        #     self._get_W_orig(),
        #     self._get_F_orig(),
        #     Pt_per_sc_dBm=self.config.Pt_per_sc_dBm,
        #     Pn_per_sc_dBm=self.config.Pn_per_sc_dBm
        # )

        estimated_metrics = estimate_rssi_rsrp_snr(self.test_path_data['channels'],F=self._get_F_orig(),W=self._get_W_orig(),
                                Pt_dBm=self.config.Pt_per_sc_dBm,Pn_dBm=self.config.Pn_per_sc_dBm)

        test_rx_powers = dBm_to_linear(estimated_metrics['rsrp_est_dBm']) #linear scale
        test_rx_snrs = dB_to_linear(estimated_metrics['snr_est_dB']) # linear scale

        # Get the test data for the baseline model
        test_data, _ = prepare_data_baseline(
            self.config,
            test_rx_powers,
            test_rx_snrs,
            self.test_path_data['UE_locations'],
            self.test_path_data['ant_orientations'],
            data_split=None  # Use all test data
        )
        X_test = test_data["X"]

        rx_powers_BS, UE_rx_power_test, rx_SNR_BS, UE_rx_snr_test = decouple_via_best_beampair_custom(
            test_rx_powers, test_rx_snrs, self.config.M_BS, self.config.M_UE,
        )

        #get predicted rsrps
        pred_rx_powers = self.baseline_predictor.predict(X_test)

        # Evaluate performance using the baseline evaluation function
        results = evaluate_beam_selection(
            pred_rx_powers,
            UE_rx_power_test,
            UE_rx_snr_test,
            nb=self.config.M_UE * self.config.num_orient,
            M_UE=self.config.M_UE,
            no_of_panels=self.config.num_orient,
            panel_sel_app=self.config.panel_sel_app
        )


        print("Baseline beam selection evaluation completed.")
        return results

    def save(self, filepath, *args, **kwargs):
        """
        Save the fitted beam selection model to disk.

        Args:
            filepath: Path to save the model
            *args, **kwargs: Additional arguments
        """
        os.makedirs(filepath, exist_ok=True)

        # Save predictor
        if self.baseline_predictor:
            model_save_path = os.path.join(filepath, f"{self.baseline_model_filename}.h5")
            self.baseline_predictor.save(model_save_path)

        # Save configuration
        config_path = os.path.join(filepath, "config.pkl")
        import pickle
        with open(config_path, 'wb') as f:
            pickle.dump(self.config, f)

        print(f"Baseline beam selector saved to: {filepath}")

    def load(self, filepath, *args, **kwargs):
        """
        Load a fitted beam selection model from disk.

        Args:
            filepath: Path to load the model from
            *args, **kwargs: Additional arguments
        """
        # Load predictor
        model_save_path = os.path.join(filepath, f"{self.baseline_model_filename}.h5")
        if os.path.exists(model_save_path):
            self.baseline_predictor = tf.keras.models.load_model(model_save_path)

        # Load configuration
        config_path = os.path.join(filepath, "config.pkl")
        if os.path.exists(config_path):
            import pickle
            with open(config_path, 'rb') as f:
                self.config = pickle.load(f)

        print(f"Baseline beam selector loaded from: {filepath}")

from ..base_selector.beam_selector import BaseBeamSelector
import numpy as np
from .utils import create_hierarchical_codebook,generate_hierarchical_beamforming_weights,select_hierarchical_beams_with_fixed_tx,spectral_efficiency
from ...beam_signal.utils import gen_DFT_codebook
from ...config.beam_selection import HetBeamPredictorConfig


class HierarchicalBeamSelector(BaseBeamSelector):
    """
    Hierarchical beam selector using hierarchical search. Only the evaluate method is implemented; fit, save, and load are not required.
    """

    def __init__(self,config: HetBeamPredictorConfig,train_data: dict = None,test_data: dict = None,val_data: dict = None):
        self.config = config
        self.train_data = train_data
        self.test_data = test_data
        self.val_data = val_data
        self.codebook = None

    def _get_F_orig(self):
        """Get transmit beamforming matrix using imported function."""
        F_orig = gen_DFT_codebook(self.config.Nty, self.config.Ntz)
        return F_orig

    def fit(self, *args, **kwargs):

        print("Starting hiearchical beam selector configuration...")

        codebook = create_hierarchical_codebook(
            total_points=self.config.total_points,
            levels=self.config.levels,
            clusters_per_level=self.config.Nry,
            array_size=(self.config.Nry, self.config.Nrz),
            hemisphere=True  # Limit to the positive X hemisphere
        )

        # Generate hierarchical beamforming weights
        self.codebook = generate_hierarchical_beamforming_weights(codebook)

    def evaluate(self,*args, **kwargs):

        nb = self.config.num_orient*self.config.M_UE

        F_orig = self._get_F_orig()

        # Perform hierarchical beam selection
        _, _, rx_SNR_best, rx_power_best, _ = select_hierarchical_beams_with_fixed_tx(self.test_data["channels"], F_orig, self.codebook,
                                                                                      num_panels=self.config.num_orient, Nry=self.config.Nry,
                                                                                      Nrz=self.config.Nrz,
                                                                                      Pt_per_sc_dBm=self.config.Pt_per_sc_dBm,
                                                                                      Pn_per_sc_dBm=self.config.Pn_per_sc_dBm)

        # Compute spectral efficiency
        SE_best_hier = spectral_efficiency(np.array(rx_SNR_best))

        # Run the hierarchical selection function once
        results = {
        "SE": SE_best_hier,
        "best_rx_power": rx_power_best,
        "best_rx_SNR": rx_SNR_best
        }

        # Repeat results for k=1 to nb for plotting compatibility
        repeated_results = {}
        for key, value in results.items():
            if hasattr(value, '__len__') and not isinstance(value, str):
                # If value is a list/array, repeat for each k
                repeated_results[key] = {}
                for k in range(1, nb+1):
                    repeated_results[key][k] = value
            else:
                # For scalars, repeat for each k
                repeated_results[key] = {}
                for k in range(1, nb+1):
                    repeated_results[key][k] = value
        return repeated_results

    def save(self, filepath, *args, **kwargs):
        raise NotImplementedError("HierarchicalBeamSelector does not support saving.")

    def load(self, filepath, *args, **kwargs):
        raise NotImplementedError("HierarchicalBeamSelector does not support loading.")

# Assume evaluate_beam_selection_hierarchical_single and its dependencies are imported or defined elsewhere

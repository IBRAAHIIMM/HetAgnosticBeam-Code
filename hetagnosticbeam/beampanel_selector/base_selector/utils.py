import numpy as np

def sweep_beams_panel_pairs(rx_received_power, rx_SNR, S_beams, S_panel, topK=5, n_panels=3):
    N_UE = int(rx_received_power.shape[0] / n_panels)
    S_determined_beam = []
    S_determined_panel = []
    best_rx_power = []
    best_rx_SNR = []
    for idx_ue in range(N_UE):
        rx_powers = []
        for k in range(topK):
            beam = int(S_beams[idx_ue, k])
            panel = int(S_panel[idx_ue, k])
            rx_powers.append(rx_received_power[idx_ue * n_panels + panel, beam])

        # get the best beam and panel based on the maximum total received power
        k_hat = np.argmax(np.array(rx_powers))

        # get the best beam and panel
        best_panel = int(S_panel[idx_ue, k_hat])
        best_beam = int(S_beams[idx_ue, k_hat])

        # add the maximum total received power for each UE to the list
        best_rx_power.append(np.max(rx_powers))

        # add the SNR for best beam and panel to the list
        best_rx_SNR.append(rx_SNR[:, idx_ue * n_panels + best_panel, best_beam])

        # add the determined beam and panel indices to the list
        S_determined_beam.append(best_beam)
        S_determined_panel.append(best_panel)

    return S_determined_beam, S_determined_panel, best_rx_power, best_rx_SNR
def calculate_spectral_efficiency(rx_SNR,S_det_beam,S_det_panel,n_panels=3):
    SE = []
    for idx in range(len(S_det_beam)):
        rx_SNR_over_freq = rx_SNR[:,idx*n_panels+S_det_panel[idx],S_det_beam[idx]]
        SE.append(np.mean(np.log2(1+rx_SNR_over_freq)))
    return SE

def select_panel_with_max_gain_beam(pas_weighted_UE, beam_indices):
    """
    """
    N_of_beams = beam_indices.shape[1]
    max_beam_index = np.argmax(pas_weighted_UE)
    max_panel_index = max_beam_index // N_of_beams

    return max_panel_index


def select_panel_with_max_total_gain(pas_weighted_UE, beam_indices):
    """
    """

    N_of_beams = beam_indices.shape[1]
    panel_gains = np.sum(pas_weighted_UE, axis=1)

    max_panel_index = np.argsort(panel_gains)[::-1][0]
    #     print(panel_gains/np.max(panel_gains),max_panel_index)
    return max_panel_index


def select_panel_with_max_prob(pas_weighted_UE, beam_indices):
    panels, counts = np.unique(np.argmax(pas_weighted_UE, axis=0), return_counts=True)
    #     print(panels,counts)
    return panels[np.argmax(counts)]


def select_beams_from_panel(pas_weighted_UE, beam_indices, panel_index, Nb):
    """
    """
    panel_measurements = pas_weighted_UE[panel_index]
    #     print(f"panel meas shape {panel_measurements.shape}")
    sorted_indices = np.argsort(panel_measurements)[::-1]
    beams_sorted = beam_indices[panel_index][sorted_indices]
    S = beams_sorted[0:Nb]
    return S


def sort_beam_panel_pairs(pas_weighted_UE, beam_indices):
    N_of_beams = beam_indices.shape[1]
    pas_weighted_UE = pas_weighted_UE.flatten()
    beam_indices = beam_indices.flatten()

    sorted_indices = np.argsort(pas_weighted_UE)[::-1]
    beam_indices = beam_indices[sorted_indices]
    panels = sorted_indices // N_of_beams
    return panels, beam_indices


def select_panel_beam(masked_pas_weighted, beam_indices, panel_sel_app, no_of_panels, Nb):
    """
    """
    N_of_UEs = int(masked_pas_weighted.shape[0] / no_of_panels)

    S_cand_beams = np.zeros((N_of_UEs, Nb))

    if (panel_sel_app == "best_beam"):
        S_panel = np.zeros((N_of_UEs, 1))
        for ue in range(N_of_UEs):
            pas_weighted_UE = masked_pas_weighted[no_of_panels * ue:(ue + 1) * no_of_panels]
            beam_indices_UE = beam_indices[no_of_panels * ue:(ue + 1) * no_of_panels]
            panel_index = select_panel_with_max_gain_beam(pas_weighted_UE, beam_indices_UE)
            S_panel[ue] = panel_index
            S_cand_beams[ue] = select_beams_from_panel(pas_weighted_UE, beam_indices_UE, panel_index, Nb)
        return S_cand_beams, S_panel
    elif (panel_sel_app == "total_gain"):
        S_panel = np.zeros((N_of_UEs, 1))
        for ue in range(N_of_UEs):
            pas_weighted_UE = masked_pas_weighted[no_of_panels * ue:(ue + 1) * no_of_panels]
            beam_indices_UE = beam_indices[no_of_panels * ue:(ue + 1) * no_of_panels]
            panel_index = select_panel_with_max_total_gain(pas_weighted_UE, beam_indices_UE)
            S_panel[ue] = panel_index
            S_cand_beams[ue] = select_beams_from_panel(pas_weighted_UE, beam_indices_UE, panel_index, Nb)
        return S_cand_beams, S_panel

    elif (panel_sel_app == "max_prob"):
        S_panel = np.zeros((N_of_UEs, 1))
        for ue in range(N_of_UEs):
            pas_weighted_UE = masked_pas_weighted[no_of_panels * ue:(ue + 1) * no_of_panels]
            beam_indices_UE = beam_indices[no_of_panels * ue:(ue + 1) * no_of_panels]
            panel_index = select_panel_with_max_prob(pas_weighted_UE, beam_indices_UE)
            S_panel[ue] = panel_index
            S_cand_beams[ue] = select_beams_from_panel(pas_weighted_UE, beam_indices_UE, panel_index, Nb)
        return S_cand_beams, S_panel
    elif (panel_sel_app == "order"):
        """For multiple panel beam sort"""
        S_cand_panels = np.zeros((N_of_UEs, Nb))

        for ue in range(N_of_UEs):
            pas_weighted_UE = masked_pas_weighted[no_of_panels * ue:(ue + 1) * no_of_panels]
            beam_indices_UE = beam_indices[no_of_panels * ue:(ue + 1) * no_of_panels]
            panels, beams = sort_beam_panel_pairs(pas_weighted_UE, beam_indices_UE)
            S_cand_panels[ue], S_cand_beams[ue] = panels[0:Nb], beams[0:Nb]
        return S_cand_beams, S_cand_panels
    elif (panel_sel_app == "order_within_panels"):
        return np.argsort(masked_pas_weighted, axis=1)[:, 0:Nb], None
    else:
        print("Incorrect panel selection approach")

def evaluate_beam_selection(predicted_measurements, rx_power_test, rx_SNR_test, nb: int, M_UE: int,no_of_panels=3,panel_sel_app="order"):
    """
    Evaluate beam and panel selection for a prediction model on test data.

    Parameters:
    ----------
    predicted_measurements : 2D numpy array
        The predicted measurements of rsrp
    X_test : numpy.ndarray
        The feature matrix of the test set.
    rx_power_test : numpy.ndarray
        Received power values from the test set.
    rx_SNR_test : numpy.ndarray
        Received SNR values from the test set.
    nb : int
        The number of beams to consider.
    M_UE : int
        The maximum number of users/elements.

    Returns:
    -------
    results : dict
        Dictionary containing the spectral efficiency (SE), best RX power,
        and best RX SNR for all subsets of `k` beams.
    """
    # Initialize result dictionaries
    SE_results = {}
    rx_power_results = {}
    rx_SNR_results = {}

    # Prepare test data for predictions
    # dtest = xgb.DMatrix(X_test)
    # predicted_measurements = prediction_model.predict(X_test)

    # Generate beam indices
    beam_indices = np.tile(np.arange(M_UE), (predicted_measurements.shape[0], 1))

    # Select beams and panels using the model-predicted measurements
    S_beams, S_panels = select_panel_beam(
        predicted_measurements,
        beam_indices,
        panel_sel_app=panel_sel_app,  # Adjust this as per your configuration
        no_of_panels=no_of_panels,      # Adjust the panel count accordingly
        Nb=nb
    )

    # Loop to evaluate for subsets of beams (top-k beams)
    for k in range(1, nb + 1):
        # Determine the best beams and panels for the given subset size
        S_det_beam, S_det_panel, best_rx_power, best_rx_SNR = sweep_beams_panel_pairs(
            rx_power_test, rx_SNR_test, S_beams, S_panels, topK=k, n_panels=no_of_panels
        )

        # Calculate spectral efficiency
        SE = calculate_spectral_efficiency(rx_SNR_test, S_det_beam, S_det_panel)

        # Store results
        SE_results[k] = SE
        rx_power_results[k] = best_rx_power
        rx_SNR_results[k] = best_rx_SNR

    # Organize all results in a single output dictionary
    results = {
        "SE": SE_results,
        "best_rx_power": rx_power_results,
        "best_rx_SNR": rx_SNR_results
    }

    return results

# def decouple_via_best_beampair_custom(received_powers, received_SNR, M_BS, M_UE):
#     best_beampair_indices = np.argmax(received_powers, axis=1)
#
#     best_UE_beam = best_beampair_indices // M_BS
#     best_BS_beam = best_beampair_indices % M_BS
#
#     BS_mes_ind = np.tile(np.arange(0, M_BS).reshape((1, M_BS)),
#                          (received_powers.shape[0], 1)) + M_BS * best_UE_beam.reshape((received_powers.shape[0], 1))
#
#     BS_measurements = np.take_along_axis(received_powers, BS_mes_ind, axis=1)
#
#     print(np.repeat(np.expand_dims(BS_mes_ind, axis=0), repeats=received_SNR.shape[0], axis=0).shape)
#     BS_SNR = np.take_along_axis(received_SNR,
#                                 np.repeat(np.expand_dims(BS_mes_ind, axis=0), repeats=received_SNR.shape[0], axis=0),
#                                 axis=2)
#
#     UE_mes_ind = np.tile(np.arange(0, M_UE).reshape((1, M_UE)) * M_BS,
#                          (received_powers.shape[0], 1)) + best_BS_beam.reshape((received_powers.shape[0], 1))
#
#     UE_measurements = np.take_along_axis(received_powers, UE_mes_ind, axis=1)
#
#     UE_SNR = np.take_along_axis(received_SNR,
#                                 np.repeat(np.expand_dims(UE_mes_ind, axis=0), repeats=received_SNR.shape[0], axis=0),
#                                 axis=2)
#     return BS_measurements, UE_measurements, BS_SNR, UE_SNR

def decouple_via_best_beampair_custom(received_powers, received_SNR, M_BS, M_UE,n_panels=3):
    """
    Decouple UE and BS measurements by finding best beam pairs across panels.

    Args:
        received_powers: (N_user*n_panels, M_UE*M_BS) - power measurements
        received_SNR: (K, N_user*n_panels, M_UE*M_BS) - SNR measurements
        M_BS: Number of BS beams
        M_UE: Number of UE beams

    Returns:
        BS_measurements: (N_user, M_BS) - BS measurements for each user
        UE_measurements: (N_user*n_panels, M_UE) - UE measurements for each user-panel
        BS_SNR: (K, N_user, M_BS) - BS SNR measurements
        UE_SNR: (K, N_user*n_panels, M_UE) - UE SNR measurements
    """
    N_user_panels, M_total = received_powers.shape
    N_user = N_user_panels // n_panels  # Assuming 3 panels per user
    K = received_SNR.shape[0]

    # Reshape to separate users and panels
    powers_reshaped = received_powers.reshape(N_user, n_panels, M_total)  # (N_user, n_panels, M_UE*M_BS)
    snr_reshaped = received_SNR.reshape(K, N_user, n_panels, M_total)  # (K, N_user, n_panels, M_UE*M_BS)

    # Find best beam pair for each user across all panels
    # Flatten the panel and beam dimensions, then find argmax
    powers_flat = powers_reshaped.reshape(N_user, -1)  # (N_user, n_panels * M_UE * M_BS)
    best_beampair_per_user = np.argmax(powers_flat, axis=1)  # (N_user,)

    # Convert back to panel and beam indices
    best_panel_per_user = best_beampair_per_user // M_total  # (N_user,)
    best_beampair_in_panel = best_beampair_per_user % M_total  # (N_user,)

    # Extract UE and BS beam indices from best beam pair
    best_UE_beam_per_user = best_beampair_in_panel // M_BS  # (N_user,)
    best_BS_beam_per_user = best_beampair_in_panel % M_BS  # (N_user,)

    # UE Decoupling: Use best BS beam for each user across all panels
    UE_measurements = np.zeros((N_user_panels, M_UE))
    UE_SNR = np.zeros((K, N_user_panels, M_UE))

    for user_idx in range(N_user):
        best_BS_beam = best_BS_beam_per_user[user_idx]

        # For each panel of this user
        for panel_idx in range(n_panels):
            row_idx = user_idx * n_panels + panel_idx

            # Extract UE measurements using the best BS beam
            for ue_beam_idx in range(M_UE):
                beam_pair_idx = ue_beam_idx * M_BS + best_BS_beam
                UE_measurements[row_idx, ue_beam_idx] = received_powers[row_idx, beam_pair_idx]
                UE_SNR[:, row_idx, ue_beam_idx] = received_SNR[:, row_idx, beam_pair_idx]

    # BS Decoupling: Find best UE beam and panel for each user
    BS_measurements = np.zeros((N_user, M_BS))
    BS_SNR = np.zeros((K, N_user, M_BS))

    for user_idx in range(N_user):
        best_UE_beam = best_UE_beam_per_user[user_idx]
        best_panel = best_panel_per_user[user_idx]

        # Extract BS measurements using the best UE beam and panel
        for bs_beam_idx in range(M_BS):
            beam_pair_idx = best_UE_beam * M_BS + bs_beam_idx
            BS_measurements[user_idx, bs_beam_idx] = powers_reshaped[user_idx, best_panel, beam_pair_idx]
            BS_SNR[:, user_idx, bs_beam_idx] = snr_reshaped[:, user_idx, best_panel, beam_pair_idx]

    return BS_measurements, UE_measurements, BS_SNR, UE_SNR
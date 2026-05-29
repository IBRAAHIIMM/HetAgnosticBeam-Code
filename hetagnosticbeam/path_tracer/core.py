"""
Core path tracing and optimization functions.

This module contains the main functions for path tracing, optimization,
and data conversion utilities.
"""

import numpy as np
import os
import pickle
from typing import Union, List, Tuple, Optional
from tqdm import tqdm
import matplotlib.pyplot as plt
import cvxpy as cp
from scipy.optimize import minimize
import time 

from ..config.path_tracing import PathTracingConfig
from .utils import calculate_RSRP
from ..beam_signal.utils import gen_DFT_codebook,reshape_precoder,generate_received_powers_corrected,gen_angle_limited_codebook,estimate_rssi_rsrp_snr
# from ..beam_signal.estimation_utils import estimate_rssi_rsrp_snr
from ..data_loader import ChannelLoader



def array_to_list_paths(path_aod,path_aoa):
    paths = []
    for i in range(path_aoa.shape[0]):
        paths.extend([path_aod[i,0],path_aod[i,1],path_aoa[i,0],path_aoa[i,1]])
    return paths

def list_paths_to_array(paths):
    path_aod = np.array([[paths[i*4+0],paths[i*4+1]] for i in range(int(len(paths)/4))])
    path_aoa = np.array([[paths[i*4+2],paths[i*4+3]] for i in range(int(len(paths)/4))])
    return path_aod,path_aoa

def trace_paths(config,timestep_range,save_dir):


    channel_processor = ChannelLoader(
        num_panels = config.num_orient,
        num_subcarriers=config.num_subcarriers,
        subcarrier_spacing=config.subcarrier_spacing,
        trajectory_seed_idx=config.trajectory_seed_idx,
        data_type=config.data_type
    )

    channel_path = config.get_channel_path()
    data_rt = channel_processor.load_channels(channel_path, timestep_range = timestep_range)
    
    

    try:
        slant_rx,pattern_rx = config.rx_slant,config.rx_pattern #vertical pol is slant = 0, horizontal  slant = np.pi/2
        slant_tx,pattern_tx = config.tx_slant,config.tx_pattern
        print(f"slant_rx: {slant_rx}, pattern_rx: {pattern_rx}, slant_tx: {slant_tx}, pattern_tx: {pattern_tx} loaded from config")
    except:
        slant_rx,pattern_rx = 0,"tr38901" #vertical pol is slant = 0, horizontal  slant = np.pi/2
        slant_tx,pattern_tx = 0 ,"tr38901"
        print(f"slant_rx: {slant_rx}, pattern_rx: {pattern_rx}, slant_tx: {slant_tx}, pattern_tx: {pattern_tx} HARDCODED")

    # slant_rx,pattern_rx = config.rx_slant,config.rx_pattern #vertical pol is slant = 0, horizontal  slant = np.pi/2
    # slant_tx,pattern_tx = config.tx_slant,config.tx_pattern
    
    alpha_tx,beta_tx,gamma_tx = config.tx_orient
    # alpha_tx,beta_tx,gamma_tx = [1.816317485347746, 5.747717398338197, 0]

    # print(config.tx_orient)
    """Generate the paths"""
    Nry = config.Nry
    Nrz = config.Nrz
    Nty = config.Nty
    Ntz = config.Ntz
    dy = config.dy
    dz = config.dz
    M_UE = config.M_UE
    M_BS = config.M_BS
    num_iter = config.num_iter_tracing
    
    assert config.bs_codebook in ["dft", "angle_limited"], "Invalid BS codebook type"
    assert config.ue_codebook in ["dft", "angle_limited"], "Invalid UE codebook type"

    #generate beams
    if config.ue_codebook == "dft":
        W_orig = gen_DFT_codebook(config.Nry,config.Nrz)
    elif config.ue_codebook == "angle_limited":
        W_orig = gen_angle_limited_codebook(config.Nry,config.Nrz,azimuth_range=(-60, 60),elevation_range=(30, 150),azimuth_samples=config.Nry,elevation_samples=config.Nrz)

    W = reshape_precoder(W_orig,config.Nry,config.Nrz)
    
    if config.bs_codebook == "dft":
        F_orig = gen_DFT_codebook(config.Nty,config.Ntz)
    elif config.bs_codebook == "angle_limited":
        F_orig = gen_angle_limited_codebook(config.Nty,config.Ntz,azimuth_range=(-60, 60),elevation_range=(30, 150),azimuth_samples=config.Nty,elevation_samples=config.Ntz)

    F = reshape_precoder(F_orig,config.Nty,config.Ntz)

    # rx_powers,SNRs = generate_received_powers_corrected(data_rt['channels'],W_orig,F_orig,Pt_per_sc_dBm=config.Pt_per_sc_dBm,Pn_per_sc_dBm = config.Pn_per_sc_dBm)
    # rx_pow_bs,rx_pow_ue_test = utils.MeasurementDecoupler.decouple_measurements(rx_powers,64,16,"best")

    estimated_metrics = estimate_rssi_rsrp_snr(data_rt['channels'],F_orig,W_orig,config.Pt_per_sc_dBm,config.Pn_per_sc_dBm,signal_type=config.signal_type)
    rx_powers = estimated_metrics['rsrp_est_dBm'] # dBm scale
    SNRs = estimated_metrics['snr_true_dB'] # dB scale
    rx_powers = 10**((rx_powers-30)/10) # linear scale
    SNRs = 10**((SNRs)/10) # linear scale

    ant_het_tx = [0,0,alpha_tx,beta_tx,gamma_tx,slant_tx,pattern_tx]
    ant_het_rx = [0,0,0,0,0,slant_rx,pattern_rx]
    
    num_users = data_rt["UE_locations"].shape[0]
    # num_users =  1
    d = 4
    L = config.L_paths
    train_ant_orient = data_rt["ant_orientations"] 

    angle_method = config.angle_method

    W_train = W_orig
    Nry_train,Nrz_train = config.Nry,config.Nrz

    Rs_vals = []
    path_aoa_vals = []
    path_aod_vals = []
    mean_snr = [] 
    peak_snr = [] 
    rsrp_mse = []
    for idx_ue in tqdm(range(0,0+num_users),f"Tracing the paths for UEs in timestep range {timestep_range[0]}-{timestep_range[-1]}"):

    # plt.figure()
    # for idx_ue in [0]:
        mean_snr_panels_over_subcarriers = np.mean(SNRs[:,idx_ue*config.num_orient:(idx_ue+1)*config.num_orient,:],axis=0).reshape(-1,1)
        # print(SNRs[:,idx_ue*config.num_orient:(idx_ue+1)*config.num_orient,:].shape)
        peak_snr_over_beampairs = np.max(mean_snr_panels_over_subcarriers)
        mean_snr_over_beampairs = np.mean(mean_snr_panels_over_subcarriers)
        # print(f" Peak SNR {peak_snr_over_beampairs} and average SNR {mean_snr_over_beampairs}")


        mean_snr.append(mean_snr_over_beampairs)
        peak_snr.append(peak_snr_over_beampairs)
        
        if(peak_snr_over_beampairs < 5):
            path_aoa_vals.append(None)
            path_aod_vals.append(None)
            Rs_vals.append(None)
            rsrp_mse.append(None)
        
        else:
            rx_powers_panels = rx_powers[idx_ue*config.num_orient:(idx_ue+1)*config.num_orient].reshape(-1,1)
            ant_orient_panels = train_ant_orient[idx_ue*config.num_orient:(idx_ue+1)*config.num_orient]
            # print("ant orient panels shape",ant_orient_panels.shape,L)
            
            # with open(f"data{idx_ue}.pickle","wb") as f:
            #     pickle.dump([rx_powers_panels,ant_orient_panels],f)
                
            RSRP_train = rx_powers_panels.copy()
            
            RSRP_train /= np.max(RSRP_train)
    
            Rs = np.array([np.eye(4,dtype=np.complex128)/np.max(RSRP_train)/RSRP_train.shape[0]/L for ell in range(L)]) #/np.min(RSRP_true)
            
            plt.plot(RSRP_train/np.max(RSRP_train))
            start_final = time.perf_counter()

            if(config.optimize_paths_residual):
                Rs,path_aod_opt,path_aoa_opt,objective = optimize_paths_residual(RSRP_train,ant_orient_panels,L,d,num_iter,angle_method,ant_het_tx,ant_het_rx,F_orig,W_train,Nry_train, Nrz_train, dy, dz, Nty, Ntz)
            else:
                Rs,path_aod_opt,path_aoa_opt,objective = optimize_paths(RSRP_train,ant_orient_panels,L,d,num_iter,angle_method,ant_het_tx,ant_het_rx,F_orig,W_train,Nry_train, Nrz_train, dy, dz, Nty, Ntz)
           
            end_final = time.perf_counter()
            print(f"################# Total time = {end_final-start_final:.4f} sec mse = {objective:.4e}")
    
            RSRP_train_pred,gamma_gains_panels,b_vectors_every_panel_and_beam = calculate_RSRP(Rs,path_aod_opt,path_aoa_opt,ant_orient_panels,ant_het_tx,ant_het_rx,F_orig,W_train,Nry_train, Nrz_train, dy, dz, Nty, Ntz)

            path_aoa_vals.append(path_aoa_opt)
            path_aod_vals.append(path_aod_opt)
            Rs_vals.append(Rs)
            rsrp_mse.append(objective)

    data_rt["Rs"] = Rs_vals
    data_rt["path_aoa"] = path_aoa_vals
    data_rt["path_aod"] = path_aod_vals
    data_rt["mean_snr"] = mean_snr
    data_rt["peak_snr"] = peak_snr
    data_rt["rsrp_train_mse"] = rsrp_mse
   
    # Save
    with open(os.path.join(save_dir,f"pathtracing_trajectory_{config.trajectory_idx}_seed_{config.trajectory_seed_idx}_multipanel_orient_{0}_{Nry}x{Nrz}_{timestep_range[0]}_{timestep_range[-1]}.pickle"), 'wb') as f:
        pickle.dump(data_rt, f)
            
        # plt.plot(RSRP_train_pred/np.max(RSRP_train_pred))
        # plt.legend(["True","Pred"])
        # plt.savefig(f"deneme{idx_ue}.png")
        # plt.show()

def optimize_paths(RSRP_train,ant_orient_panels,L,d,num_iter,angle_method,ant_het_tx,ant_het_rx,F_orig,W_train,Nry_train, Nrz_train, dy, dz, Nty, Ntz):

    # trial = 1
    # max_trials = 1
            
    Rs = np.array([np.eye(4,dtype=np.complex128)/np.max(RSRP_train)/RSRP_train.shape[0]/L for ell in range(L)]) #/np.min(RSRP_true)
    
    path_aod = np.hstack([np.random.uniform(-np.pi,np.pi,size=(L,1)),np.random.uniform(0,np.pi,size=(L,1))])
    path_aoa = np.hstack([np.random.uniform(-np.pi,np.pi,size=(L,1)),np.random.uniform(0,np.pi,size=(L,1))])
    
    # path_aod = np.hstack([np.random.normal(loc=0,scale = np.sqrt(2*np.pi),size=(L,1))%(2*np.pi)-np.pi,np.random.normal(loc=np.pi/2,scale = np.sqrt(np.pi),size=(L,1))%np.pi])
    # path_aoa = np.hstack([np.random.normal(loc=0,scale = np.sqrt(2*np.pi),size=(L,1))%(2*np.pi)-np.pi,np.random.normal(loc=np.pi/2,scale = np.sqrt(np.pi),size=(L,1))%np.pi])
    
    paths_list = array_to_list_paths(path_aod,path_aoa)
    
    # path_grid_tx = generate_angle_grid(num_points=10000, num_clusters=L,show_grid=False)
    # path_grid_rx = generate_angle_grid(num_points=10000, num_clusters=L,show_grid=False)
    min_objective = np.inf
    Rs_iter = []
    path_aoa_iter = []
    path_aod_iter = []
    objective_iter = []
    idx_min_iter = 0
    for iterr in range(num_iter):
        # print(f"-------------------- Iteration {iterr}--------------------")
        # start = time.perf_counter() 
    
        """Working scipy part"""
        def objective(paths):
        
            #turn paths to array
            path_aod,path_aoa = list_paths_to_array(paths)
        
            #calculate the RSRP prediction given everthing except path angles
            RSRP_pred,_,_ = calculate_RSRP(Rs,path_aod,path_aoa,ant_orient_panels,ant_het_tx,ant_het_rx,F_orig,W_train,Nry_train, Nrz_train, dy, dz, Nty, Ntz)
        
            #error 
            mse = np.sum((RSRP_train.flatten()-RSRP_pred.flatten())**2)
    
            return mse
        
        result = minimize(
            objective, 
            paths_list, 
            method= angle_method,#'Nelder-Mead',#CG
            # options={'maxiter': 10}
            options={
                'disp': False,
                'maxiter': 100,
                # 'adaptive': True,
                # 'xatol': 1e-6,
                # 'fatol': 1e-8
            }
        
        )
    
        """Nlopt optimization package"""
        # # Setup the optimizer
        # opt = nlopt.opt(nlopt.LN_NEWUOA_BOUND, len(paths_list))  # Powell-like method in NLopt
        
        # # # Set objective function - wrap your existing function to match NLopt's expected format
        # def objective_wrapper(x, grad):
        #     return objective(x)  # Your existing objective function
        
    
            
        # opt.set_min_objective(objective_wrapper)
        
        # # Set optimization parameters
        # opt.set_maxeval(100)  # Max iterations
        # # opt.set_xtol_rel(1e-6)  # Relative tolerance on parameters
        # # opt.set_ftol_rel(1e-8)  # Relative tolerance on function value
        
        # # Initial point and run optimization
        # x = np.array(paths_list, dtype=float)
        # try:
        #     optimal_value = opt.optimize(x)
        #     result = {
        #         'x': x,           # Optimal solution vector
        #         'fun': optimal_value,  # Optimal function value
        #         'success': True
        #     }
        #     print(result['success'])
        # except Exception as e:
        #     result = {
        #         'x': x,
        #         'success': False,
        #         'message': str(e)
        #     }
            
    
        #     # Define bounds for all parameters
        # bounds = []
        # for _ in range(L):
        #     bounds.extend([(-np.pi,np.pi), (0,np.pi), (-np.pi,np.pi), (0,np.pi)])
        
        # # Run optimization
        # result = differential_evolution(
        #     objective,
        #     bounds,
        #     strategy='best1bin',
        #     popsize=15,
        #     tol=1e-8,
        #     mutation=(0.5, 1.0),
        #     recombination=0.7,
        #     disp=True,
        #     polish=True,  # Uses L-BFGS-B to polish the best solution
        #     # workers=-1,   # Use all available CPU cores
        #     updating='deferred',
        #     maxiter=1000
        # )
        
    
        # end = time.perf_counter()
        # print(f"Angle tracing time = {end-start:.4f} sec: mse = {objective(result.x)}")
    
        # start = time.perf_counter() 
        #paths are optimized with based on CG
        # paths_list = result.x
        paths_list = result["x"]
        path_aod_opt,path_aoa_opt = list_paths_to_array(paths_list)
        
        #optimize the depolarization and channel coefficiencts
        #recalculate the gamma and b_vectors after the angle tracing
        RSRP_pred,gamma_gains_panels,b_vectors_every_panel_and_beam = calculate_RSRP(Rs,path_aod_opt,path_aoa_opt,ant_orient_panels,ant_het_tx,ant_het_rx,F_orig,W_train,Nry_train, Nrz_train, dy, dz, Nty, Ntz)
    
        # Variables: Same R_ell for all m
        Rs_var = [cp.Variable((d, d), hermitian=True) for _ in range(L)]
    
        # # Set the values
        for i in range(L):
            Rs_var[i].value = Rs[i]
            
        # Use trace formulation which is more efficient than quad_form for large problems
        # For any vector b and matrix R: b^H R b = Tr(R b b^H)
        expr_list = []
        for m in range(RSRP_train.shape[0]):
            y = RSRP_train[m,0]
            term = 0
            for ell in range(L):
                b = b_vectors_every_panel_and_beam[ell, m]
                # Create outer product b b^H
                b_outer = np.outer(b, b.conj())
                # Use trace formulation
                term += gamma_gains_panels[m, ell] * cp.real(cp.trace(Rs_var[ell] @ b_outer))
            expr_list.append(y-term)
        
        # Use cp.sum_squares for better performance
        objective = cp.sum_squares(cp.hstack(expr_list))
        
        # Constraints: R_ell must be PSD (positive semidefinite)
        constraints = [R >> 0 for R in Rs_var]
        
        # Define and solve problem
        prob = cp.Problem(cp.Minimize(objective), constraints)
        
        # Use a more efficient solver with appropriate parameters
        prob.solve(solver=cp.SCS, 
                   verbose=False)  # Monitor progress
                   # eps=1e-3,      # Looser tolerance for faster convergence
                   # max_iters=5000,
                   # acceleration_lookback=20,
                   # use_indirect=True,  # Often faster for large problems
                   # gpu=False)  # Set to True if CUDA is available
        
        # end = time.perf_counter()
    
        Rs = np.array([Rs_var[ell].value for ell in range(L)])
        # print(f"Path gain and polarization time = {end-start:.4f} sec, error = {objective.value:.4e}")
        # print(f"error = {objective.value:.4e}")
        Rs_iter.append(Rs)
        path_aoa_iter.append(path_aoa_opt)
        path_aod_iter.append(path_aod_opt)
        objective_iter.append(prob.objective.value)
        if(prob.objective.value < min_objective):

            idx_min_iter = iterr
            min_objective = prob.objective.value
    print(f"Min objective iteration idx: {idx_min_iter}")
    return Rs_iter[idx_min_iter],path_aod_iter[idx_min_iter],path_aoa_iter[idx_min_iter],objective_iter[idx_min_iter]


def optimize_paths_residual(RSRP_train,ant_orient_panels,L_total,d,num_iter,angle_method,ant_het_tx,ant_het_rx,F_orig,W_train,Nry_train, Nrz_train, dy, dz, Nty, Ntz):

    # trial = 1
    # max_trials = 1
            

    
    # path_aod = np.hstack([np.random.normal(loc=0,scale = np.sqrt(2*np.pi),size=(L,1))%(2*np.pi)-np.pi,np.random.normal(loc=np.pi/2,scale = np.sqrt(np.pi),size=(L,1))%np.pi])
    # path_aoa = np.hstack([np.random.normal(loc=0,scale = np.sqrt(2*np.pi),size=(L,1))%(2*np.pi)-np.pi,np.random.normal(loc=np.pi/2,scale = np.sqrt(np.pi),size=(L,1))%np.pi])
    
    
    
    # path_grid_tx = generate_angle_grid(num_points=10000, num_clusters=L,show_grid=False)
    # path_grid_rx = generate_angle_grid(num_points=10000, num_clusters=L,show_grid=False)

    path_aod_all = []
    path_aoa_all = []
    Rs_all = []
    RSRP_train_residual = RSRP_train.copy()

    scaling = []
    for i in range(L_total):

        L = 1
        Rs_iter = []
        path_aoa_iter = []
        path_aod_iter = []
        objective_iter = []
        
        min_objective = np.inf
        idx_min_iter = 0

        Rs = np.array([np.eye(4,dtype=np.complex128)/np.max(RSRP_train_residual)/RSRP_train_residual.shape[0]/L for ell in range(L)]) #/np.min(RSRP_true)
    
        path_aod = np.hstack([np.random.uniform(-np.pi,np.pi,size=(L,1)),np.random.uniform(0,np.pi,size=(L,1))])
        path_aoa = np.hstack([np.random.uniform(-np.pi,np.pi,size=(L,1)),np.random.uniform(0,np.pi,size=(L,1))])

        paths_list = array_to_list_paths(path_aod,path_aoa)

        for iterr in range(num_iter):
            # print(f"-------------------- Iteration {iterr}--------------------")
            # start = time.perf_counter() 
        
            """Working scipy part"""
            def objective(paths):
            
                #turn paths to array
                path_aod,path_aoa = list_paths_to_array(paths)
            
                #calculate the RSRP prediction given everthing except path angles
                RSRP_pred,_,_ = calculate_RSRP(Rs,path_aod,path_aoa,ant_orient_panels,ant_het_tx,ant_het_rx,F_orig,W_train,Nry_train, Nrz_train, dy, dz, Nty, Ntz)
            
                #error 
                mse = np.sum((RSRP_train_residual.flatten()-RSRP_pred.flatten())**2)
        
                return mse
            
            result = minimize(
                objective, 
                paths_list, 
                method= angle_method,#'Nelder-Mead',#CG
                # options={'maxiter': 10}
                options={
                    'disp': False,
                    'maxiter': 100,
                    # 'adaptive': True,
                    # 'xatol': 1e-6,
                    # 'fatol': 1e-8
                }
            
            )
        
            """Nlopt optimization package"""
            # # Setup the optimizer
            # opt = nlopt.opt(nlopt.LN_NEWUOA_BOUND, len(paths_list))  # Powell-like method in NLopt
            
            # # # Set objective function - wrap your existing function to match NLopt's expected format
            # def objective_wrapper(x, grad):
            #     return objective(x)  # Your existing objective function
            
        
                
            # opt.set_min_objective(objective_wrapper)
            
            # # Set optimization parameters
            # opt.set_maxeval(100)  # Max iterations
            # # opt.set_xtol_rel(1e-6)  # Relative tolerance on parameters
            # # opt.set_ftol_rel(1e-8)  # Relative tolerance on function value
            
            # # Initial point and run optimization
            # x = np.array(paths_list, dtype=float)
            # try:
            #     optimal_value = opt.optimize(x)
            #     result = {
            #         'x': x,           # Optimal solution vector
            #         'fun': optimal_value,  # Optimal function value
            #         'success': True
            #     }
            #     print(result['success'])
            # except Exception as e:
            #     result = {
            #         'x': x,
            #         'success': False,
            #         'message': str(e)
            #     }
                
        
            #     # Define bounds for all parameters
            # bounds = []
            # for _ in range(L):
            #     bounds.extend([(-np.pi,np.pi), (0,np.pi), (-np.pi,np.pi), (0,np.pi)])
            
            # # Run optimization
            # result = differential_evolution(
            #     objective,
            #     bounds,
            #     strategy='best1bin',
            #     popsize=15,
            #     tol=1e-8,
            #     mutation=(0.5, 1.0),
            #     recombination=0.7,
            #     disp=True,
            #     polish=True,  # Uses L-BFGS-B to polish the best solution
            #     # workers=-1,   # Use all available CPU cores
            #     updating='deferred',
            #     maxiter=1000
            # )
            
        
            # end = time.perf_counter()
            # print(f"Angle tracing time = {end-start:.4f} sec: mse = {objective(result.x)}")
        
            # start = time.perf_counter() 
            #paths are optimized with based on CG
            # paths_list = result.x
            paths_list = result["x"]
            path_aod_opt,path_aoa_opt = list_paths_to_array(paths_list)
            
            #optimize the depolarization and channel coefficiencts
            #recalculate the gamma and b_vectors after the angle tracing
            RSRP_pred,gamma_gains_panels,b_vectors_every_panel_and_beam = calculate_RSRP(Rs,path_aod_opt,path_aoa_opt,ant_orient_panels,ant_het_tx,ant_het_rx,F_orig,W_train,Nry_train, Nrz_train, dy, dz, Nty, Ntz)
        
            # Variables: Same R_ell for all m
            Rs_var = [cp.Variable((d, d), hermitian=True) for _ in range(L)]
        
            # # Set the values
            for i in range(L):
                Rs_var[i].value = Rs[i]
                
            # Use trace formulation which is more efficient than quad_form for large problems
            # For any vector b and matrix R: b^H R b = Tr(R b b^H)
            expr_list = []
            for m in range(RSRP_train_residual.shape[0]):
                y = RSRP_train_residual[m,0]
                term = 0
                for ell in range(L):
                    b = b_vectors_every_panel_and_beam[ell, m]
                    # Create outer product b b^H
                    b_outer = np.outer(b, b.conj())
                    # Use trace formulation
                    term += gamma_gains_panels[m, ell] * cp.real(cp.trace(Rs_var[ell] @ b_outer))
                expr_list.append(y-term)
            
            # Use cp.sum_squares for better performance
            objective = cp.sum_squares(cp.hstack(expr_list))
            
            # Constraints: R_ell must be PSD (positive semidefinite)
            constraints = [R >> 0 for R in Rs_var]
            
            # Define and solve problem
            prob = cp.Problem(cp.Minimize(objective), constraints)
            
            # Use a more efficient solver with appropriate parameters
            prob.solve(solver=cp.SCS, 
                    verbose=False)  # Monitor progress
                    # eps=1e-3,      # Looser tolerance for faster convergence
                    # max_iters=5000,
                    # acceleration_lookback=20,
                    # use_indirect=True,  # Often faster for large problems
                    # gpu=False)  # Set to True if CUDA is available
            
            # end = time.perf_counter()
        
            Rs = np.array([Rs_var[ell].value for ell in range(L)])
            # print(f"Path gain and polarization time = {end-start:.4f} sec, error = {objective.value:.4e}")
            # print(f"error = {objective.value:.4e}")
            Rs_iter.append(Rs)
            path_aoa_iter.append(path_aoa_opt)
            path_aod_iter.append(path_aod_opt)
            objective_iter.append(prob.objective.value)
            if(prob.objective.value < min_objective):

                idx_min_iter = iterr
                min_objective = prob.objective.value
        
        path_aod_all.append(path_aod_iter[idx_min_iter])
        path_aoa_all.append(path_aoa_iter[idx_min_iter])
        Rs_all.append(Rs_iter[idx_min_iter])
        RSRP_pred,gamma_gains_panels,b_vectors_every_panel_and_beam = calculate_RSRP(Rs_iter[idx_min_iter],path_aod_iter[idx_min_iter],path_aoa_iter[idx_min_iter],ant_orient_panels,ant_het_tx,ant_het_rx,F_orig,W_train,Nry_train, Nrz_train, dy, dz, Nty, Ntz)

        RSRP_train_residual = RSRP_train_residual - RSRP_pred.reshape(-1,1)
        scaling.append(np.mean(RSRP_train_residual.flatten()**2)/np.mean(RSRP_train.flatten()**2))

    
    path_aod_all = np.vstack(path_aod_all)
    path_aoa_all = np.vstack(path_aoa_all)
    Rs_all = np.concatenate(Rs_all,axis=0)
    #Rs = np.array([np.eye(4,dtype=np.complex128)/np.max(RSRP_train)/RSRP_train.shape[0]/L_total/scaling[ell] for ell in range(L_total)]) #/np.min(RSRP_true)

    print(f"Final Rs optimization over all paths")

    #optimize the depolarization and channel coefficiencts
    #recalculate the gamma and b_vectors after the angle tracing
    RSRP_pred,gamma_gains_panels,b_vectors_every_panel_and_beam = calculate_RSRP(Rs,path_aod_all,path_aoa_all,ant_orient_panels,ant_het_tx,ant_het_rx,F_orig,W_train,Nry_train, Nrz_train, dy, dz, Nty, Ntz)

    # Variables: Same R_ell for all m
    Rs_var = [cp.Variable((d, d), hermitian=True) for _ in range(L_total)]

    # # Set the values
    for i in range(L_total):
        Rs_var[i].value = Rs_all[i]
        
    # Use trace formulation which is more efficient than quad_form for large problems
    # For any vector b and matrix R: b^H R b = Tr(R b b^H)
    expr_list = []
    for m in range(RSRP_train.shape[0]):
        y = RSRP_train[m,0]
        term = 0
        for ell in range(L_total):
            b = b_vectors_every_panel_and_beam[ell, m]
            # Create outer product b b^H
            b_outer = np.outer(b, b.conj())
            # Use trace formulation
            term += gamma_gains_panels[m, ell] * cp.real(cp.trace(Rs_var[ell] @ b_outer))
        expr_list.append(y-term)
    
    # Use cp.sum_squares for better performance
    objective = cp.sum_squares(cp.hstack(expr_list))
    
    # Constraints: R_ell must be PSD (positive semidefinite)
    constraints = [R >> 0 for R in Rs_var]
    
    # Define and solve problem
    prob = cp.Problem(cp.Minimize(objective), constraints)
    
    # Use a more efficient solver with appropriate parameters
    prob.solve(solver=cp.SCS, 
            verbose=False)  # Monitor progress
            # eps=1e-3,      # Looser tolerance for faster convergence
            # max_iters=5000,
            # acceleration_lookback=20,
            # use_indirect=True,  # Often faster for large problems
            # gpu=False)  # Set to True if CUDA is available
    
    # end = time.perf_counter()

    Rs = np.array([Rs_var[ell].value for ell in range(L_total)])
    
    return Rs,path_aod_all,path_aoa_all,prob.objective.value

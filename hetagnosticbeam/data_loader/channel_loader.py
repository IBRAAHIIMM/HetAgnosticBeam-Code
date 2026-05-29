"""
Channel data processor.

This module provides utilities for loading and processing channel data
from various sources and formats.
"""

import os
import re
import h5py
import numpy as np
from ..sionna_offline import subcarrier_frequencies, cir_to_ofdm_channel


class ChannelLoader:
    def __init__(self,num_panels=3,num_subcarriers=64,subcarrier_spacing=30e3,trajectory_seed_idx=1,data_type="cir"):
        self.num_panels = num_panels
        self.num_subcarriers = num_subcarriers
        self.subcarrier_spacing = subcarrier_spacing
        self.trajectory_seed_idx = trajectory_seed_idx
        self.data_type = data_type

        
        # # Ensure module path for channel generation is in sys.path
        # module_path = os.path.abspath("../channel_generation/")
        # if module_path not in sys.path:
        #     sys.path.append(module_path)
    
    def sort_files(self, filenames, pattern, group):
        """Sort files based on numeric value in regex group"""
        sorted_files = sorted(filenames, 
                            key=lambda x: int(re.match(pattern, x).group(group)) 
                            if re.match(pattern, x) else float('inf'))
        return sorted_files
    
    def load_channels(self, channel_path,timestep_range=[1,2,3], file_pattern=r"(\d+)Ts_(\d+)U_(\d+)Rx_(\d+)Tx_(\d+)Porient_CIRs\.pickle"):
        """Process channel files to extract UE locations, orientations, and channel data"""
        # channel_path = self.config.get_channel_path()
        # channel_path = "C:\\Users\\ibrahimkilinc\\Documents\\Cursor projects\\HetAgnosticBeam\\HetAgnosticBeam_v2\\data\\episode_trajectory_1_seed_2\\3x3\multipanel_orient_0"
        # Check if directory exists
        
        # print(f"loading channels from {channel_path}")
        if not os.path.exists(channel_path):
            raise FileNotFoundError(f"Channel path not found: {channel_path}")

        # print(f"Reading channels from {channel_path}")
        # List all files in the directory
        file_list = [file_name for file_name in os.listdir(channel_path) 
                    if re.match(file_pattern, file_name)]

        # Extract all timesteps from filenames
        timesteps = []
        for file_name in file_list:
            match = re.match(file_pattern, file_name)
            if match:
                timestep = int(match.group(1))
                if timestep not in timesteps:
                    timesteps.append(timestep)
        
        # Sort the timesteps
        timesteps.sort()
    
        num_timesteps = int(len(file_list) / self.num_panels)

        # Sort files first by timestep
        file_list = self.sort_files(file_list, file_pattern, group=1)
        
        # Create a list that sorts by orientation within each timestep
        empty_list = []
        for i in range(num_timesteps):
            empty_list.extend(self.sort_files(
                file_list[i*self.num_panels:(i+1)*self.num_panels], 
                file_pattern, 
                group=5
            ))
        
        # Generate frequencies for OFDM channel
        frequencies = subcarrier_frequencies(
            num_subcarriers=self.num_subcarriers, 
            subcarrier_spacing=self.subcarrier_spacing
        )

        data = {}
        
        # Process each file to get channel data
        UE_locations = []
        ant_orientations = []
        channels = []
        num_users = []
        UE_ids = []
        for i in range(num_timesteps):
            ant_orient_timestep = []
            channel_orient_timestep = []
            for p in range(self.num_panels):
                #get the filename 
                file_name = empty_list[i*self.num_panels+p]
                # Extract timestep for this specific file
                match = re.match(file_pattern, file_name)
                if match:
                    current_timestep = int(match.group(1))
                    
                #read the files if the timestep is in the timestep range
                if(current_timestep in timestep_range):
                    
                    # Construct the file path
                    file_path = os.path.join(channel_path,file_name)
                    UE_loc,UE_id, ant_orient, channel = generate_OFDM_channel(file_path, frequencies)
    
                    num_user = UE_loc.shape[0]
                    if(p==0):
                        UE_locations.append(UE_loc)
                        UE_ids.append(UE_id)
                        num_users.append(num_user)
                        
                    ant_orient_timestep.append(ant_orient)
                    channel_orient_timestep.append(channel)

                    if(p == self.num_panels-1):
                        ant_orientations.append(ant_orient_timestep)
                        channels.append(channel_orient_timestep)
                        
                        ant_orient_timestep = []
                        channel_orient_timestep = []

        data["ant_orientations"] = np.vstack(stack_orient_successive(ant_orientations))
        data["channels"] = np.vstack(stack_orient_successive(channels))
        data["UE_locations"] = np.vstack(UE_locations)
        data["UE_timesteps"] = np.concatenate([np.repeat(np.array(timestep_range[idx]),repeats = num_users[idx]) for idx in range(len(timestep_range))]).reshape(-1,1)
        data["UE_ids"] = np.concatenate(UE_ids).reshape(-1,1)

        num_users = data["UE_locations"].shape[0]
        data["seed"]  = np.full((num_users,), self.trajectory_seed_idx, dtype=int)
        # Stack data
        # UE_locations = np.vstack(UE_locations)
        # UE_ids = np.vstack(UE_ids)
        # ant_orientations = np.vstack(ant_orientations)
        # channels = np.vstack(channels)
        return data

def load_channel_data_flexible(file_path):
    """
    Load channel data from an HDF5 file - supports CIR, frequency, and time domain channels
    
    Parameters:
    -----------
    file_path : str
        Path to the input HDF5 file
    
    Returns:
    --------
    dict: Dictionary containing the loaded channel data and additional information
    """
    with h5py.File(file_path, 'r') as f:
        result = {}
        
        # Get channel type
        channel_type = f.attrs.get('channel_type', 'unknown')
        result['channel_type'] = channel_type
        
        if channel_type == 'cir':
            # Load CIR data
            a_cir = []
            tau_cir = []
            
            # Load a_cir data
            a_group = f['channel_data']['a']
            for i in range(len(a_group)):
                key = f'sample_{i}'
                if key in a_group:
                    if isinstance(a_group[key], h5py.Dataset):
                        a_cir.append(a_group[key][()])
                    else:  # It's a group with subarrays
                        sub_group = a_group[key]
                        sub_arrays = []
                        for j in range(len(sub_group)):
                            sub_key = f'subarray_{j}'
                            if sub_key in sub_group:
                                sub_arrays.append(sub_group[sub_key][()])
                        a_cir.append(sub_arrays)
            
            # Load tau_cir data
            tau_group = f['channel_data']['tau']
            for i in range(len(tau_group)):
                key = f'sample_{i}'
                if key in tau_group:
                    if isinstance(tau_group[key], h5py.Dataset):
                        tau_cir.append(tau_group[key][()])
                    else:  # It's a group with subarrays
                        sub_group = tau_group[key]
                        sub_arrays = []
                        for j in range(len(sub_group)):
                            sub_key = f'subarray_{j}'
                            if sub_key in sub_group:
                                sub_arrays.append(sub_group[sub_key][()])
                        tau_cir.append(sub_arrays)
            
            result['channel_data'] = [a_cir, tau_cir]
            result['a_cir'] = a_cir  # For backward compatibility
            result['tau_cir'] = tau_cir  # For backward compatibility
            
        elif channel_type in ['freq', 'time']:
            # Load frequency or time domain channel data
            channel_coefficients = f['channel_data']['coefficients'][()]
            result['channel_data'] = channel_coefficients
            
            # Load metadata if available
            if 'shape' in f['channel_data'].attrs:
                result['original_shape'] = f['channel_data'].attrs['shape']
            if 'dtype' in f['channel_data'].attrs:
                result['original_dtype'] = f['channel_data'].attrs['dtype']
                
        else:
            raise ValueError(f"Unsupported channel_type: {channel_type}")
        
        # Load additional data
        for key in f.keys():
            if key != 'channel_data' and isinstance(f[key], h5py.Dataset):
                data = f[key][()]
                
                # Handle byte strings
                if isinstance(data, np.ndarray) and data.dtype.kind == 'S':
                    try:
                        data = [s.decode('utf-8') for s in data]
                        if len(data) == 1:
                            data = data[0]
                    except:
                        pass
                elif isinstance(data, bytes):
                    try:
                        data = data.decode('utf-8')
                    except:
                        pass
                
                result[key] = data
        
        return result

def generate_OFDM_channel(file_path, frequencies):
    """
        This function calculates ofdm channel for single episode from saved channel impulse response
    """

    import tensorflow as tf

    data = load_channel_data_flexible(file_path)

    channel_type = data["channel_type"]
    # print(data.keys()) #can return others as well

    if(channel_type == "cir"):
        channel = []
        for i in range(len(data["tau_cir"])):
    
            # # #optinal but better in Sionna. This operation overflows the GPU memory much more than ray-tracing
            with tf.device("/CPU:0"):
                channel_temp = cir_to_ofdm_channel(frequencies,data["a_cir"][i],data["tau_cir"][i])
            
            # channel_temp = cir_to_ofdm_channel(frequencies,data["a_cir"][i],data["tau_cir"][i])
    
            channel.append(channel_temp.numpy())

        channel = np.hstack(channel)
    
        return data["UE_loc"],data["UE_vehicle_id"],data["antenna_orient"],channel[0,:,:,0,:,:,:] #[n_ues,Nr,Nt,#of_time_steps,#of_subcarriers]
    else:
        return data["UE_loc"],data["UE_vehicle_id"],data["antenna_orient"],data["channel_data"]


def stack_orient_successive(data):

    timesteps = len(data)
    
    data_timesteps = []
    for step in range(timesteps):
        data_step =  data[step]
        dim = len(data_step)
    
        concat_size = data_step[0].shape[0]
        data_array = np.zeros((dim*concat_size,)+data_step[0].shape[1:],dtype=data_step[0].dtype)
        for d in range(dim):
            data_array[np.arange(concat_size)*dim+d,:] = data_step[d]
    
        data_timesteps.append(data_array)
    return data_timesteps
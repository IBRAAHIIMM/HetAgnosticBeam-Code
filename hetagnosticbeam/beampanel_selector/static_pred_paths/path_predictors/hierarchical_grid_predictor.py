"""
Hierarchical Grid-Based Path Predictor

Uses hierarchical spatial grids (multi-scale 2D) to encode locations.
Grid information is used in:
- Stage 1: Always (predicts AoA counts from location)
- Stage 2: Configurable (AoD from AoA + optional location)
- Stage 3: Always (path matrix depends on location + AoA + AoD)

Key Features:
- CNNs process each grid level separately
- Multi-scale spatial features (coarse to fine)
- Handles non-rectangular regions naturally
- XGBoost-compatible Stage 1 (flattened grids)
"""

import os
import numpy as np
import pickle
from typing import Tuple, Optional, List
import keras
from keras import layers
import tensorflow as tf

from .base_predictor import BasePathPredictor

# For XGBoost Stage 1
try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False
    print("Warning: XGBoost not available. Stage 1 will use neural network only.")


# ============================================================================
# SECTION 1: HIERARCHICAL GRID ENCODER
# ============================================================================

class HierarchicalGridEncoder:
    """
    Encode (x, y) locations as hierarchical 2D grids.
    
    Each location → num_levels grids of size (grid_size, grid_size).
    Level 0: Coarsest (entire area)
    Level n: Finest (precise location)
    """
    
    def __init__(self, x_range: Tuple[float, float], y_range: Tuple[float, float], 
                 grid_size: int = 10, num_levels: int = 3):
        """
        Args:
            x_range: (x_min, x_max) for x coordinates
            y_range: (y_min, y_max) for y coordinates
            grid_size: Size of each grid (10 → 10×10 grids)
            num_levels: Number of hierarchical levels (depth)
        """
        self.x_range = x_range
        self.y_range = y_range
        self.grid_size = grid_size
        self.num_levels = num_levels
        self.flat_size = grid_size * grid_size * num_levels
    
    def encode(self, locations: np.ndarray, flatten: bool = False) -> np.ndarray:
        """
        Encode locations as hierarchical 2D grids.
        
        Args:
            locations: (num_samples, 2) - (x, y) coordinates
            flatten: If True, return flattened for tree-based models
        
        Returns:
            If flatten=False: (num_samples, num_levels, grid_size, grid_size)
            If flatten=True: (num_samples, grid_size^2 * num_levels)
        """
        num_samples = locations.shape[0]
        grids = np.zeros((num_samples, self.num_levels, self.grid_size, self.grid_size))
        
        for i, (x, y) in enumerate(locations):
            # Normalize to [0, 1]
            x_norm = (x - self.x_range[0]) / (self.x_range[1] - self.x_range[0])
            y_norm = (y - self.y_range[0]) / (self.y_range[1] - self.y_range[0])
            
            # Clip to valid range
            x_norm = np.clip(x_norm, 0, 0.9999)
            y_norm = np.clip(y_norm, 0, 0.9999)
            
            # Encode each hierarchical level
            x_pos, y_pos = x_norm, y_norm
            for level in range(self.num_levels):
                # Current grid cell at this level
                grid_x = int(x_pos * self.grid_size)
                grid_y = int(y_pos * self.grid_size)
                
                # Activate cell (set to 1)
                grids[i, level, grid_y, grid_x] = 1
                
                # Zoom in for next level
                x_pos = (x_pos * self.grid_size) % 1.0
                y_pos = (y_pos * self.grid_size) % 1.0
        
        if flatten:
            return grids.reshape(num_samples, -1)
        
        return grids
    
    def decode(self, grids: np.ndarray) -> np.ndarray:
        """Decode grids back to approximate (x, y) coordinates."""
        if grids.ndim == 2:
            num_samples = grids.shape[0]
            grids = grids.reshape(num_samples, self.num_levels, self.grid_size, self.grid_size)
        else:
            num_samples = grids.shape[0]
        
        locations = np.zeros((num_samples, 2))
        
        for i in range(num_samples):
            x_approx, y_approx = 0.0, 0.0
            scale = 1.0
            
            for level in range(self.num_levels):
                grid = grids[i, level]
                active_idx = np.argmax(grid)
                grid_y = active_idx // self.grid_size
                grid_x = active_idx % self.grid_size
                
                cell_size = scale / self.grid_size
                x_approx += (grid_x + 0.5) * cell_size
                y_approx += (grid_y + 0.5) * cell_size
                scale = cell_size
            
            # Denormalize
            locations[i, 0] = x_approx * (self.x_range[1] - self.x_range[0]) + self.x_range[0]
            locations[i, 1] = y_approx * (self.y_range[1] - self.y_range[0]) + self.y_range[0]
        
        return locations


# ============================================================================
# SECTION 2: UTILITY - CNN GRID PROCESSOR (SHARED)
# ============================================================================

def build_grid_processor(spatial_grid_size, num_levels, output_dim=128, name_prefix='grid'):
    """
    Build a CNN-based processor for hierarchical grids (reusable component).
    
    Args:
        spatial_grid_size: Size of each grid (10 for 10×10)
        num_levels: Number of hierarchical levels
        output_dim: Dimension of output feature vector
        name_prefix: Prefix for layer names
    
    Returns:
        Keras functional model that processes grids
    """
    grid_input = layers.Input(
        shape=(num_levels, spatial_grid_size, spatial_grid_size),
        name=f'{name_prefix}_input'
    )
    
    level_features = []
    for level in range(num_levels):
        # Extract this level's grid
        level_grid = layers.Lambda(
            lambda x, lv=level: x[:, lv:lv+1, :, :],
            name=f'{name_prefix}_extract_level_{level}'
        )(grid_input)
        
        # Process with CNN (3 layers)
        x = layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                        name=f'{name_prefix}_level_{level}_conv1')(level_grid)
        x = layers.BatchNormalization(name=f'{name_prefix}_level_{level}_bn1')(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same',
                        name=f'{name_prefix}_level_{level}_conv2')(x)
        x = layers.BatchNormalization(name=f'{name_prefix}_level_{level}_bn2')(x)
        x = layers.Conv2D(64, (3, 3), activation='relu', padding='same',
                        name=f'{name_prefix}_level_{level}_conv3')(x)
        x = layers.BatchNormalization(name=f'{name_prefix}_level_{level}_bn3')(x)
        
        # Global pooling
        x = layers.GlobalAveragePooling2D(name=f'{name_prefix}_level_{level}_pool')(x)
        level_features.append(x)
    
    # Combine all levels
    if num_levels > 1:
        combined = layers.Concatenate(name=f'{name_prefix}_combine')(level_features)
    else:
        combined = level_features[0]
    
    # Final dense layer
    output = layers.Dense(output_dim, activation='relu', name=f'{name_prefix}_dense')(combined)
    
    return keras.Model(inputs=grid_input, outputs=output, name=f'{name_prefix}_processor')


# ============================================================================
# SECTION 3: CUSTOM LOSSES
# ============================================================================

class CombinedCountLoss(keras.losses.Loss):
    """Combined loss for Stage 1 count prediction."""
    
    def __init__(self, L, kl_weight=0.3, total_weight=0.2, sparsity_weight=0.05, name="combined_count_loss"):
        super().__init__(name=name)
        self.L = L
        self.kl_weight = kl_weight
        self.total_weight = total_weight
        self.sparsity_weight = sparsity_weight
    
    def call(self, y_true, y_pred):
        # MAE
        mae = tf.reduce_mean(tf.abs(y_true - y_pred))
        
        # KL divergence
        y_true_dist = y_true / (tf.reduce_sum(y_true, axis=-1, keepdims=True) + 1e-8)
        y_pred_dist = y_pred / (tf.reduce_sum(y_pred, axis=-1, keepdims=True) + 1e-8)
        kl = tf.reduce_mean(
            tf.reduce_sum(y_true_dist * tf.math.log((y_true_dist + 1e-8) / (y_pred_dist + 1e-8)), axis=-1)
        )
        
        # Total count preservation
        total_true = tf.reduce_sum(y_true, axis=-1)
        total_pred = tf.reduce_sum(y_pred, axis=-1)
        total_loss = tf.reduce_mean(tf.square(total_true - total_pred))
        
        # Sparsity
        sparsity = tf.reduce_mean(tf.nn.relu(y_pred - 0.5))
        
        return mae + self.kl_weight * kl + self.total_weight * total_loss + self.sparsity_weight * sparsity
    
    def get_config(self):
        return {
            "L": self.L,
            "kl_weight": self.kl_weight,
            "total_weight": self.total_weight,
            "sparsity_weight": self.sparsity_weight
        }


class MagnitudeAwareMSE(keras.losses.Loss):
    """Magnitude-aware MSE loss for Stage 3."""
    
    def __init__(self, dtrans_dim, magnitude_weight=2.0, name="magnitude_aware_mse"):
        super().__init__(name=name)
        self.dtrans_dim = dtrans_dim
        self.magnitude_weight = magnitude_weight
    
    def call(self, y_true, y_pred):
        # Split into real and imaginary
        true_real = y_true[:, :self.dtrans_dim]
        true_imag = y_true[:, self.dtrans_dim:]
        pred_real = y_pred[:, :self.dtrans_dim]
        pred_imag = y_pred[:, self.dtrans_dim:]
        
        # Magnitude error
        mag_true = tf.sqrt(tf.square(true_real) + tf.square(true_imag) + 1e-8)
        mag_pred = tf.sqrt(tf.square(pred_real) + tf.square(pred_imag) + 1e-8)
        mag_error = tf.reduce_mean(tf.square(mag_true - mag_pred))
        
        # Direction/phase error
        dir_error = tf.reduce_mean(tf.square(y_true - y_pred))
        
        return self.magnitude_weight * mag_error + dir_error
    
    def get_config(self):
        return {
            "dtrans_dim": self.dtrans_dim,
            "magnitude_weight": self.magnitude_weight
        }


# ============================================================================
# SECTION 4: UTILITY FUNCTIONS
# ============================================================================

def probabilistic_sample_from_counts(counts, L):
    """Sample L paths from count predictions using deterministic top-k selection."""
    N = counts.shape[0]
    grid_size = counts.shape[1]
    samples = np.zeros((N, L), dtype=int)
    
    for i in range(N):
        count_vector = np.maximum(counts[i], 0)
        
        # Deterministic: select top-L indices by predicted count
        if count_vector.sum() < 1e-6:
            # If all zeros, take first L indices
            samples[i] = np.arange(L) % grid_size
        else:
            # Get top-L indices (highest counts first)
            top_indices = np.argsort(count_vector)[-L:][::-1]
            samples[i] = top_indices
    
    return samples

# ============================================================================
# SECTION 5: STAGE MODELS
# ============================================================================

class HierarchicalGridStage1Model:
    """Stage 1: Predict AoA counts from hierarchical location grids."""
    
    def __init__(self, grid_size_output, L, spatial_grid_size=10, num_levels=3,
                 hidden_dim=256, model_type='neural_network'):
        self.grid_size_output = grid_size_output
        self.L = L
        self.spatial_grid_size = spatial_grid_size
        self.num_levels = num_levels
        self.hidden_dim = hidden_dim
        self.model_type = model_type
        
        if model_type == 'neural_network':
            self.model = self._build_cnn_model()
        elif model_type == 'xgboost':
            if not XGBOOST_AVAILABLE:
                raise ValueError("XGBoost not available")
            self.xgb_model = None
        else:
            raise ValueError(f"Unknown model_type: {model_type}")
    
    def _build_cnn_model(self):
        """Build CNN model."""
        grid_input = layers.Input(
            shape=(self.num_levels, self.spatial_grid_size, self.spatial_grid_size),
            name='location_grids'
        )
        
        # Process grids with shared CNN processor
        grid_processor = build_grid_processor(
            self.spatial_grid_size, self.num_levels,
            output_dim=128, name_prefix='stage1'
        )
        location_features = grid_processor(grid_input)
        
        # Further processing
        x = layers.Dense(self.hidden_dim, activation='relu')(location_features)
        x = layers.BatchNormalization()(x)
        
        # Residual block
        residual = x
        x = layers.Dense(self.hidden_dim, activation='relu')(x)
        x = layers.BatchNormalization()(x)
        x = layers.Dropout(0.3)(x)
        x = layers.Dense(self.hidden_dim, activation='linear')(x)
        x = layers.Add()([x, residual])
        x = layers.Activation('relu')(x)
        
        # Output
        count_output = layers.Dense(
            self.grid_size_output,
            activation='softplus',
            name='aoa_counts'
        )(x)
        
        return keras.Model(inputs=grid_input, outputs=count_output)
    
    def compile_model(self, learning_rate=0.001):
        """Compile model."""
        if self.model_type == 'neural_network':
            custom_loss = CombinedCountLoss(L=self.L)
            self.model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
                loss=custom_loss,
                metrics=['mae']
            )
    
    def fit(self, location_grids, aoa_counts, **kwargs):
        """Train model."""
        if self.model_type == 'neural_network':
            total_counts = np.sum(aoa_counts, axis=1)
            sample_weights = 1.0 + total_counts
            return self.model.fit(
                location_grids, aoa_counts,
                sample_weight=sample_weights,
                **kwargs
            )
        elif self.model_type == 'xgboost':
            X_flat = location_grids.reshape(location_grids.shape[0], -1)
            self.xgb_model = []
            for i in range(self.grid_size_output):
                model = xgb.XGBRegressor(
                    n_estimators=100, max_depth=6, learning_rate=0.1,
                    subsample=0.8, colsample_bytree=0.8, random_state=42
                )
                model.fit(X_flat, aoa_counts[:, i])
                self.xgb_model.append(model)
            return None
    
    def predict(self, location_grids):
        """Predict."""
        if self.model_type == 'neural_network':
            return self.model.predict(location_grids, verbose=0)
        elif self.model_type == 'xgboost':
            X_flat = location_grids.reshape(location_grids.shape[0], -1)
            predictions = np.column_stack([m.predict(X_flat) for m in self.xgb_model])
            return np.maximum(predictions, 0)


class HierarchicalGridStage2Model:
    """Stage 2: Predict AoD from AoA + optional location grids."""
    
    def __init__(self, grid_size, spatial_grid_size=10, num_levels=3,
                 hidden_dim=256, context_dim=64, use_location=False):
        self.grid_size = grid_size
        self.spatial_grid_size = spatial_grid_size
        self.num_levels = num_levels
        self.hidden_dim = hidden_dim
        self.context_dim = context_dim
        self.use_location = use_location
        
        # self.context_encoder = LightweightContextEncoder(grid_size, context_dim)
        self.model = self._build_model()
    
    def _build_model(self):
        """Build model."""
        inputs_list = []
        features_list = []
        
        # Optional: Location grids
        if self.use_location:
            grid_input = layers.Input(
                shape=(self.num_levels, self.spatial_grid_size, self.spatial_grid_size),
                name='location_grids'
            )
            inputs_list.append(grid_input)
            
            grid_processor = build_grid_processor(
                self.spatial_grid_size, self.num_levels,
                output_dim=128, name_prefix='stage2'
            )
            location_features = grid_processor(grid_input)
            features_list.append(location_features)
        
        # AoA one-hot
        aoa_input = layers.Input(shape=(self.grid_size,), name='aoa_onehot')
        inputs_list.append(aoa_input)
        features_list.append(aoa_input)
        
        # Context
        context_input = layers.Input(shape=(self.context_dim,), name='context')
        inputs_list.append(context_input)
        features_list.append(context_input)
        
        # Combine
        combined = layers.Concatenate()(features_list) if len(features_list) > 1 else features_list[0]
        
        # Processing
        x = layers.Dense(self.hidden_dim, activation='relu')(combined)
        x = layers.BatchNormalization()(x)
        
        # Residual blocks
        for _ in range(2):
            residual = x
            x = layers.Dense(self.hidden_dim, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.2)(x)
            x = layers.Dense(self.hidden_dim, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Add()([x, residual])
        
        # Output
        aod_output = layers.Dense(self.grid_size, activation='softmax', name='aod_onehot')(x)
        
        return keras.Model(inputs=inputs_list, outputs=aod_output)
    
    def compile_model(self, learning_rate=0.001):
        """Compile model."""
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy']
        )
    
    def fit(self, location_grids, path_aoa, path_aod, **kwargs):
        """Train model."""
        X_stage2, y_stage2 = self._prepare_training_data(location_grids, path_aoa, path_aod)
        return self.model.fit(X_stage2, y_stage2, **kwargs)
    
    def _prepare_training_data(self, location_grids, path_aoa, path_aod):
        """Prepare data for Stage 2."""
        N, L = path_aoa.shape
        X_list = []
        y_list = []
        
        for i in range(N):
            for l in range(L):
                if path_aoa[i, l] >= 0 and path_aod[i, l] >= 0:
                    # AoA one-hot
                    aoa_onehot = np.zeros(self.grid_size)
                    aoa_onehot[int(path_aoa[i, l])] = 1
                    
                    # Context from past AoDs
                    if l > 0:
                        context = np.zeros(self.context_dim)
                        for past_l in range(l):
                            if path_aod[i, past_l] >= 0:
                                context[int(path_aod[i, past_l]) % self.context_dim] += 1
                        context = context / (l + 1e-8)
                    else:
                        context = np.zeros(self.context_dim)
                    
                    # Target
                    aod_onehot = np.zeros(self.grid_size)
                    aod_onehot[int(path_aod[i, l])] = 1
                    
                    if self.use_location:
                        X_list.append((location_grids[i], aoa_onehot, context))
                    else:
                        X_list.append((aoa_onehot, context))
                    
                    y_list.append(aod_onehot)
        
        # Stack
        if self.use_location:
            X_grids = np.stack([x[0] for x in X_list])
            X_aoa = np.stack([x[1] for x in X_list])
            X_context = np.stack([x[2] for x in X_list])
            X_stage2 = [X_grids, X_aoa, X_context]
        else:
            X_aoa = np.stack([x[0] for x in X_list])
            X_context = np.stack([x[1] for x in X_list])
            X_stage2 = [X_aoa, X_context]
        
        y_stage2 = np.stack(y_list)
        
        return X_stage2, y_stage2
    
    @staticmethod
    def _encode_context(past_aods, context_dim):
        """Encode past AoD indices into a normalized context vector."""
        if len(past_aods) == 0:
            return np.zeros(context_dim, dtype=np.float32)
        context = np.zeros(context_dim, dtype=np.float32)
        for aod_idx in past_aods:
            if aod_idx >= 0:
                context[int(aod_idx) % context_dim] += 1
        return context / (len(past_aods) + 1e-8)

    @classmethod
    def _encode_context_batch(cls, pred_aod, indices, path_idx, context_dim):
        """Build context vectors for a batch of users at a fixed path index."""
        batch_size = len(indices)
        if path_idx == 0:
            return np.zeros((batch_size, context_dim), dtype=np.float32)
        contexts = np.zeros((batch_size, context_dim), dtype=np.float32)
        for j, user_idx in enumerate(indices):
            contexts[j] = cls._encode_context(pred_aod[user_idx, :path_idx], context_dim)
        return contexts

    def predict_batch(self, location_grids, aoa_onehot_batch, context_batch):
        """Predict AoD for a batch of samples."""
        if self.use_location:
            model_input = [location_grids, aoa_onehot_batch, context_batch]
        else:
            model_input = [aoa_onehot_batch, context_batch]
        probs = self.model.predict(model_input, verbose=0)
        return np.argmax(probs, axis=1)

    def predict_single(self, location_grid, aoa_onehot, past_aods):
        """Predict AoD for single sample."""
        context = self._encode_context(past_aods, self.context_dim)
        if self.use_location:
            location_grids = location_grid.reshape(
                1, self.num_levels, self.spatial_grid_size, self.spatial_grid_size
            )
        else:
            location_grids = None
        return int(self.predict_batch(
            location_grids,
            aoa_onehot.reshape(1, -1),
            context.reshape(1, -1),
        )[0])


class HierarchicalGridStage3Model:
    """Stage 3: Predict path matrix from AoA + AoD + location grids."""
    
    def __init__(self, grid_size, dtrans_dim, spatial_grid_size=10, num_levels=3,
                 hidden_dim=256, num_residual_blocks=3):
        self.grid_size = grid_size
        self.dtrans_dim = dtrans_dim
        self.spatial_grid_size = spatial_grid_size
        self.num_levels = num_levels
        self.hidden_dim = hidden_dim
        self.num_residual_blocks = num_residual_blocks
        
        self.model = self._build_model()
    
    def _build_model(self):
        """Build model."""
        # Location grids
        grid_input = layers.Input(
            shape=(self.num_levels, self.spatial_grid_size, self.spatial_grid_size),
            name='location_grids'
        )
        
        grid_processor = build_grid_processor(
            self.spatial_grid_size, self.num_levels,
            output_dim=128, name_prefix='stage3'
        )
        location_features = grid_processor(grid_input)
        
        # AoA one-hot
        aoa_input = layers.Input(shape=(self.grid_size,), name='aoa_onehot')
        
        # AoD one-hot
        aod_input = layers.Input(shape=(self.grid_size,), name='aod_onehot')
        
        # Combine
        combined = layers.Concatenate()([location_features, aoa_input, aod_input])
        
        # Processing
        x = layers.Dense(self.hidden_dim, activation='relu')(combined)
        x = layers.BatchNormalization()(x)
        
        # Residual blocks
        for _ in range(self.num_residual_blocks):
            residual = x
            x = layers.Dense(self.hidden_dim, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Dropout(0.2)(x)
            x = layers.Dense(self.hidden_dim, activation='relu')(x)
            x = layers.BatchNormalization()(x)
            x = layers.Add()([x, residual])
        
        # Output
        output = layers.Dense(2 * self.dtrans_dim, name='path_vector')(x)
        
        return keras.Model(inputs=[grid_input, aoa_input, aod_input], outputs=output)
    
    def compile_model(self, learning_rate=0.001):
        """Compile with magnitude-aware loss."""
        custom_loss = MagnitudeAwareMSE(dtrans_dim=self.dtrans_dim)
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
            loss=custom_loss,
            metrics=['mae']
        )
    
    def fit(self, location_grids, path_aoa, path_aod, path_vectors, **kwargs):
        """Train model."""
        X_stage3, y_stage3 = self._prepare_training_data(
            location_grids, path_aoa, path_aod, path_vectors
        )
        return self.model.fit(X_stage3, y_stage3, **kwargs)
    
    def _prepare_training_data(self, location_grids, path_aoa, path_aod, path_vectors):
        """Prepare data."""
        N, L, dtrans_dim = path_vectors.shape
        
        X_grids_list = []
        X_aoa_list = []
        X_aod_list = []
        y_list = []
        
        for i in range(N):
            for l in range(L):
                if path_aoa[i, l] >= 0 and path_aod[i, l] >= 0:
                    # AoA one-hot
                    aoa_onehot = np.zeros(self.grid_size)
                    aoa_onehot[int(path_aoa[i, l])] = 1
                    
                    # AoD one-hot
                    aod_onehot = np.zeros(self.grid_size)
                    aod_onehot[int(path_aod[i, l])] = 1
                    
                    # Path vector (split real/imag)
                    vec = path_vectors[i, l]
                    vec_concat = np.concatenate([vec.real, vec.imag])
                    
                    X_grids_list.append(location_grids[i])
                    X_aoa_list.append(aoa_onehot)
                    X_aod_list.append(aod_onehot)
                    y_list.append(vec_concat)
        
        X_stage3 = [
            np.stack(X_grids_list),
            np.stack(X_aoa_list),
            np.stack(X_aod_list)
        ]
        y_stage3 = np.stack(y_list)
        
        return X_stage3, y_stage3
    
    def predict_batch(self, location_grids, aoa_onehot_batch, aod_onehot_batch):
        """Predict path vectors for a batch of samples."""
        model_input = [location_grids, aoa_onehot_batch, aod_onehot_batch]
        predictions = self.model.predict(model_input, verbose=0)
        real_part = predictions[:, :self.dtrans_dim]
        imag_part = predictions[:, self.dtrans_dim:]
        return real_part + 1j * imag_part

    def predict_single(self, location_grid, aoa_onehot, aod_onehot):
        """Predict path vector."""
        return self.predict_batch(
            location_grid.reshape(1, self.num_levels, self.spatial_grid_size, self.spatial_grid_size),
            aoa_onehot.reshape(1, -1),
            aod_onehot.reshape(1, -1),
        )[0]


# ============================================================================
# SECTION 6: MAIN PREDICTOR CLASS
# ============================================================================

class HierarchicalGridPredictor(BasePathPredictor):
    """
    Complete hierarchical grid-based path predictor.
    
    Configuration:
    - use_location_in_stage2: Whether Stage 2 uses location grids (experimental)
    """
    
    def __init__(self, grid_size, L, dtrans_dim,
                 stage1_model_type='neural_network',
                 spatial_grid_size=10,
                 num_levels=3,
                 hidden_dim=256,
                 num_residual_blocks=3,
                 beam_width=3,
                 use_beam_search=True,
                 use_location_in_stage2=False,
                 x_range=(0, 75),
                 y_range=(0, 50)):
        """
        Args:
            use_location_in_stage2: If True, Stage 2 uses location grids (experimental)
        """
        self.grid_size = grid_size
        self.L = L
        self.dtrans_dim = dtrans_dim
        self.stage1_model_type = stage1_model_type
        self.spatial_grid_size = spatial_grid_size
        self.num_levels = num_levels
        self.hidden_dim = hidden_dim
        self.num_residual_blocks = num_residual_blocks
        self.beam_width = beam_width
        self.use_beam_search = use_beam_search
        self.use_location_in_stage2 = use_location_in_stage2
        self.x_range = x_range
        self.y_range = y_range
        
        # Grid encoder
        self.grid_encoder = HierarchicalGridEncoder(
            x_range=x_range, y_range=y_range,
            grid_size=spatial_grid_size, num_levels=num_levels
        )
        
        # Stage models
        self.stage1 = HierarchicalGridStage1Model(
            grid_size_output=grid_size, L=L,
            spatial_grid_size=spatial_grid_size, num_levels=num_levels,
            hidden_dim=hidden_dim, model_type=stage1_model_type
        )
        
        self.stage2 = HierarchicalGridStage2Model(
            grid_size=grid_size,
            spatial_grid_size=spatial_grid_size, num_levels=num_levels,
            hidden_dim=hidden_dim, use_location=use_location_in_stage2
        )
        
        self.stage3 = HierarchicalGridStage3Model(
            grid_size=grid_size, dtrans_dim=dtrans_dim,
            spatial_grid_size=spatial_grid_size, num_levels=num_levels,
            hidden_dim=hidden_dim, num_residual_blocks=num_residual_blocks
        )
    
    def train(self, UE_locations, path_aoa, path_aod, path_vectors,
              stage1_epochs=50, stage2_epochs=50, stage3_epochs=50,
              batch_size=32, validation_split=0.15):
        """Train all stages."""
        print("\n" + "="*70)
        print("TRAINING HIERARCHICAL GRID PREDICTOR")
        print("="*70)
        print(f"  Spatial grid: {self.spatial_grid_size}×{self.spatial_grid_size}")
        print(f"  Hierarchical levels: {self.num_levels}")
        print(f"  Stage 1 type: {self.stage1_model_type}")
        print(f"  Stage 2 uses location: {self.use_location_in_stage2}")
        print(f"  Stage 3 uses location: Always (enabled)")
        
        # Encode locations
        print("\n[Preprocessing] Encoding locations as hierarchical grids...")
        location_grids = self.grid_encoder.encode(UE_locations, flatten=False)
        print(f"  Encoded shape: {location_grids.shape}")
        
        # Prepare Stage 1 data
        aoa_counts = self._paths_to_counts(path_aoa, self.grid_size)
        
        # Train Stage 1
        print(f"\n[Stage 1] Training (Location → AoA counts)...")
        self.stage1.compile_model()
        stage1_hist = self.stage1.fit(
            location_grids, aoa_counts,
            epochs=stage1_epochs, batch_size=batch_size,
            validation_split=validation_split, verbose=1
        )
        
        # Train Stage 2
        print(f"\n[Stage 2] Training (AoA → AoD)...")
        self.stage2.compile_model()
        stage2_hist = self.stage2.fit(
            location_grids, path_aoa, path_aod,
            epochs=stage2_epochs, batch_size=batch_size,
            validation_split=validation_split, verbose=1
        )
        
        # Train Stage 3
        print(f"\n[Stage 3] Training (AoA + AoD + Location → Path matrix)...")
        self.stage3.compile_model()
        stage3_hist = self.stage3.fit(
            location_grids, path_aoa, path_aod, path_vectors,
            epochs=stage3_epochs, batch_size=batch_size,
            validation_split=validation_split, verbose=1
        )
        
        print("\n" + "="*70)
        print("TRAINING COMPLETED!")
        print("="*70)
        
        return stage1_hist, stage2_hist, stage3_hist
    
    def predict(self, UE_locations, debug=False, progress=False):
        """Predict paths."""
        # Encode locations
        location_grids = self.grid_encoder.encode(UE_locations, flatten=False)
        N = len(UE_locations)
        
        # Stage 1: AoA
        aoa_counts_pred = self.stage1.predict(location_grids)
        pred_aoa = probabilistic_sample_from_counts(aoa_counts_pred, self.L)
        
        # Stage 2: AoD — batch all users per path slot (context is sequential per user)
        pred_aod = np.zeros_like(pred_aoa)
        stage2_iter = range(self.L)
        if progress:
            try:
                from tqdm import tqdm

                stage2_iter = tqdm(stage2_iter, desc="Stage 2 AoD", unit="path")
            except ImportError:
                pass
        for l in stage2_iter:
            valid_idx = np.where(pred_aoa[:, l] >= 0)[0]
            if len(valid_idx) == 0:
                continue
            batch_size = len(valid_idx)
            aoa_onehot = np.zeros((batch_size, self.grid_size), dtype=np.float32)
            aoa_onehot[np.arange(batch_size), pred_aoa[valid_idx, l].astype(int)] = 1.0
            context = self.stage2._encode_context_batch(
                pred_aod, valid_idx, l, self.stage2.context_dim
            )
            if self.stage2.use_location:
                batch_grids = location_grids[valid_idx]
            else:
                batch_grids = None
            pred_aod[valid_idx, l] = self.stage2.predict_batch(
                batch_grids, aoa_onehot, context
            )

        # Stage 3: Path vectors — batch all valid users per path slot
        pred_vectors = np.zeros((N, self.L, self.dtrans_dim), dtype=complex)
        stage3_iter = range(self.L)
        if progress:
            try:
                from tqdm import tqdm

                stage3_iter = tqdm(stage3_iter, desc="Stage 3 vectors", unit="path")
            except ImportError:
                pass
        for l in stage3_iter:
            valid_idx = np.where(
                (pred_aoa[:, l] >= 0) & (pred_aod[:, l] >= 0)
            )[0]
            if len(valid_idx) == 0:
                continue
            batch_size = len(valid_idx)
            aoa_onehot = np.zeros((batch_size, self.grid_size), dtype=np.float32)
            aoa_onehot[np.arange(batch_size), pred_aoa[valid_idx, l].astype(int)] = 1.0
            aod_onehot = np.zeros((batch_size, self.grid_size), dtype=np.float32)
            aod_onehot[np.arange(batch_size), pred_aod[valid_idx, l].astype(int)] = 1.0
            pred_vectors[valid_idx, l] = self.stage3.predict_batch(
                location_grids[valid_idx], aoa_onehot, aod_onehot
            )
        
        if debug:
            print("\nPrediction Statistics:")
            print(f"  Unique AoA: {len(np.unique(pred_aoa[pred_aoa >= 0]))}")
            print(f"  Unique AoD: {len(np.unique(pred_aod[pred_aod >= 0]))}")
            print(f"  Vector magnitude range: [{np.abs(pred_vectors).min():.4f}, {np.abs(pred_vectors).max():.4f}]")
        
        return pred_aoa, pred_aod, pred_vectors
    
    def _paths_to_counts(self, path_indices, grid_size):
        """Convert path indices to count vectors."""
        N = path_indices.shape[0]
        counts = np.zeros((N, grid_size))
        for i in range(N):
            for idx in path_indices[i]:
                if idx >= 0:
                    counts[i, int(idx)] += 1
        return counts
    
    def save(self, filepath, model_name="hierarchical_grid_predictor"):
        """Save predictor."""
        os.makedirs(filepath, exist_ok=True)
        model_dir = os.path.join(filepath, model_name)
        os.makedirs(model_dir, exist_ok=True)
        
        # Save params
        params = {
            'grid_size': self.grid_size,
            'L': self.L,
            'dtrans_dim': self.dtrans_dim,
            'stage1_model_type': self.stage1_model_type,
            'spatial_grid_size': self.spatial_grid_size,
            'num_levels': self.num_levels,
            'hidden_dim': self.hidden_dim,
            'num_residual_blocks': self.num_residual_blocks,
            'beam_width': self.beam_width,
            'use_beam_search': self.use_beam_search,
            'use_location_in_stage2': self.use_location_in_stage2,
            'x_range': self.x_range,
            'y_range': self.y_range
        }
        
        with open(os.path.join(model_dir, 'params.pkl'), 'wb') as f:
            pickle.dump(params, f)
        
        # Save grid encoder
        with open(os.path.join(model_dir, 'grid_encoder.pkl'), 'wb') as f:
            pickle.dump(self.grid_encoder, f)
        
        # Save Stage 1
        if self.stage1_model_type == 'neural_network':
            self.stage1.model.save(os.path.join(model_dir, 'stage1_model'))
        else:
            with open(os.path.join(model_dir, 'stage1_xgb_models.pkl'), 'wb') as f:
                pickle.dump(self.stage1.xgb_model, f)
        
        # Save Stage 2 & 3
        self.stage2.model.save(os.path.join(model_dir, 'stage2_model'))
        self.stage3.model.save(os.path.join(model_dir, 'stage3_model'))
        
        print(f"✓ Hierarchical grid predictor saved to: {model_dir}")
    
    @classmethod
    def load(cls, filepath, model_name="hierarchical_grid_predictor"):
        """Load predictor."""
        model_dir = os.path.join(filepath, model_name)
        
        # Load params
        with open(os.path.join(model_dir, 'params.pkl'), 'rb') as f:
            params = pickle.load(f)
        
        # Create instance
        predictor = cls(**params)
        
        # Load grid encoder
        with open(os.path.join(model_dir, 'grid_encoder.pkl'), 'rb') as f:
            predictor.grid_encoder = pickle.load(f)
        
        # Load Stage 1
        if params['stage1_model_type'] == 'neural_network':
            custom_objects = {'CombinedCountLoss': CombinedCountLoss}
            predictor.stage1.model = keras.models.load_model(
                os.path.join(model_dir, 'stage1_model'),
                custom_objects=custom_objects
            )
        else:
            with open(os.path.join(model_dir, 'stage1_xgb_models.pkl'), 'rb') as f:
                predictor.stage1.xgb_model = pickle.load(f)
        
        # Load Stage 2 & 3
        custom_objects_stage3 = {'MagnitudeAwareMSE': MagnitudeAwareMSE}
        predictor.stage2.model = keras.models.load_model(
            os.path.join(model_dir, 'stage2_model')
        )
        predictor.stage3.model = keras.models.load_model(
            os.path.join(model_dir, 'stage3_model'),
            custom_objects=custom_objects_stage3
        )
        
        print(f"✓ Hierarchical grid predictor loaded from: {model_dir}")
        return predictor


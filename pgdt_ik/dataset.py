"""
Dataset Generation and Loading for PGDT
Generates samples using DH parameters with full physics annotations
"""

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import numpy as np
import h5py
import os
from pathlib import Path
from typing import Optional, Tuple, Dict
from tqdm import tqdm
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
import pytorch_lightning as pl

from .dh_kinematics import DifferentiableFK
from .config import DHParameters, TrainingConfig


class IKDatasetGenerator:
    """
    Generate large-scale IK dataset with physics annotations.
    Uses parallel processing for speed.
    """
    
    def __init__(self, dh_params: DHParameters, device: str = 'cuda'):
        self.dh_params = dh_params
        self.device = device
        self.fk = DifferentiableFK(dh_params).to(device)
        self.fk.eval()
        
    def generate_sample_batch(self, batch_size: int, 
                               sample_strategy: str = "uniform") -> Dict[str, torch.Tensor]:
        """
        Generate a batch of samples.
        
        Args:
            batch_size: Number of samples
            sample_strategy: "uniform", "workspace_biased", "singularity_aware"
            
        Returns:
            Dictionary with all sample data
        """
        with torch.no_grad():
            # Sample joint angles
            q = self._sample_joints(batch_size, sample_strategy)
            
            # Compute FK
            pose = self.fk.get_pose(q)  # (B, 7)
            position = pose[..., :3]
            quaternion = pose[..., 3:7]
            
            # Compute Jacobian
            jacobian = self.fk.compute_jacobian(q)  # (B, 6, 6)
            
            # Compute manipulability
            manipulability = self.fk.compute_manipulability(q)  # (B,)
            
            # Compute singularity index
            singularity_idx = self.fk.compute_singularity_index(q)  # (B,)
            
            # Check joint limits
            joint_limit_penalty = self.fk.check_joint_limits(q)  # (B,)
            
            # Simple collision check
            collision_penalty = self.fk.check_self_collision_simple(q)  # (B,)
            collision_flag = (collision_penalty > 0).float()
            
            # Workspace label (discretize workspace into regions)
            workspace_label = self._compute_workspace_label(position)
            
            # Configuration label (elbow up/down, wrist flip, etc.)
            config_label = self._compute_configuration_label(q)
            
            return {
                'joint_angles': q.cpu(),
                'position': position.cpu(),
                'quaternion': quaternion.cpu(),
                'pose': pose.cpu(),
                'jacobian': jacobian.cpu(),
                'manipulability': manipulability.cpu(),
                'singularity_index': singularity_idx.cpu(),
                'joint_limit_penalty': joint_limit_penalty.cpu(),
                'collision_penalty': collision_penalty.cpu(),
                'collision_flag': collision_flag.cpu(),
                'workspace_label': workspace_label.cpu(),
                'configuration_label': config_label.cpu(),
            }
    
    def _sample_joints(self, batch_size: int, strategy: str) -> torch.Tensor:
        """Sample joint angles with different strategies."""
        lower = self.dh_params.joint_limits[:, 0].to(self.device)
        upper = self.dh_params.joint_limits[:, 1].to(self.device)
        
        if strategy == "uniform":
            q = torch.rand(batch_size, 6, device=self.device)
            q = lower + q * (upper - lower)
            
        elif strategy == "workspace_biased":
            # Sample more from interesting workspace regions
            q_base = torch.rand(batch_size, 6, device=self.device)
            q_base = lower + q_base * (upper - lower)
            
            # Add bias towards extended configurations
            bias = torch.randn(batch_size, 6, device=self.device) * 0.3
            q = q_base + bias
            q = torch.clamp(q, lower, upper)
            
        elif strategy == "singularity_aware":
            # Mix of uniform and near-singularity samples
            n_uniform = batch_size // 2
            n_singular = batch_size - n_uniform
            
            q_uniform = torch.rand(n_uniform, 6, device=self.device)
            q_uniform = lower + q_uniform * (upper - lower)
            
            # Near-singularity: small joint movements from known singular configs
            singular_configs = torch.tensor([
                [0, 0, 0, 0, 0, 0],      # Fully extended
                [0, -np.pi/2, 0, 0, 0, 0],  # Elbow singularity
                [0, 0, np.pi/2, 0, 0, 0],   # Wrist singularity
            ], device=self.device)
            
            idx = torch.randint(0, len(singular_configs), (n_singular,))
            q_singular = singular_configs[idx] + torch.randn(n_singular, 6, device=self.device) * 0.1
            q_singular = torch.clamp(q_singular, lower, upper)
            
            q = torch.cat([q_uniform, q_singular], dim=0)
        else:
            raise ValueError(f"Unknown strategy: {strategy}")
        
        return q
    
    def _compute_workspace_label(self, position: torch.Tensor) -> torch.Tensor:
        """Discretize workspace into labeled regions."""
        # Define workspace boundaries (approximate for UR5e)
        x, y, z = position[..., 0], position[..., 1], position[..., 2]
        
        # Radial distance
        r = torch.sqrt(x**2 + y**2)
        
        # Height regions
        height_region = torch.zeros_like(z, dtype=torch.long)
        height_region[z < 0] = 0
        height_region[(z >= 0) & (z < 0.3)] = 1
        height_region[(z >= 0.3) & (z < 0.6)] = 2
        height_region[z >= 0.6] = 3
        
        # Radial regions
        radial_region = torch.zeros_like(r, dtype=torch.long)
        radial_region[r < 0.3] = 0
        radial_region[(r >= 0.3) & (r < 0.6)] = 1
        radial_region[(r >= 0.6) & (r < 0.9)] = 2
        radial_region[r >= 0.9] = 3
        
        # Combined label
        workspace_label = height_region * 4 + radial_region
        return workspace_label
    
    def _compute_configuration_label(self, q: torch.Tensor) -> torch.Tensor:
        """Label different IK solutions (elbow up/down, etc.)."""
        # Use vectorized operations for batched tensors
        # instead of Python if-else statements
        
        # Elbow configuration (joint 3) -> bit 0
        config = (q[..., 2] > 0).long()
        
        # Wrist configuration (joint 5) -> bit 1
        config = config | ((q[..., 4] > 0).long() << 1)
        
        # Shoulder configuration (joint 1) -> bit 2
        config = config | ((q[..., 0] > 0).long() << 2)
        
        return config
    
    def generate_dataset(self, num_samples: int, output_path: str,
                         batch_size: int = 10000,
                         strategies: list = None) -> None:
        """
        Generate full dataset and save to HDF5.
        
        Args:
            num_samples: Total number of samples
            output_path: Path to save HDF5 file
            batch_size: Batch size for generation
            strategies: List of sampling strategies and their ratios
        """
        if strategies is None:
            strategies = [("uniform", 0.6), ("workspace_biased", 0.3), ("singularity_aware", 0.1)]
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        # Initialize HDF5 file
        with h5py.File(output_path, 'w') as hf:
            # Create datasets with chunking for efficiency
            for key in ['joint_angles', 'position', 'quaternion', 'pose',
                       'manipulability', 'singularity_index', 'joint_limit_penalty',
                       'collision_penalty', 'collision_flag', 'workspace_label', 'configuration_label']:
                shape = (num_samples, 7) if key in ['pose'] else \
                        (num_samples, 6, 6) if key == 'jacobian' else \
                        (num_samples,)
                if key in ['joint_angles']:
                    shape = (num_samples, 6)
                elif key in ['position']:
                    shape = (num_samples, 3)
                elif key in ['quaternion']:
                    shape = (num_samples, 4)
                    
                hf.create_dataset(key, shape=shape, dtype=np.float32,
                                 chunks=(min(batch_size, num_samples),) + shape[1:],
                                 compression='gzip', compression_opts=4)
            
            # Generate data
            idx = 0
            pbar = tqdm(total=num_samples, desc="Generating dataset")
            
            while idx < num_samples:
                # Select strategy
                r = np.random.random()
                cumsum = 0
                strategy = "uniform"
                for s, ratio in strategies:
                    cumsum += ratio
                    if r < cumsum:
                        strategy = s
                        break
                
                current_batch = min(batch_size, num_samples - idx)
                
                # Generate batch
                data = self.generate_sample_batch(current_batch, strategy)
                
                # Write to HDF5
                for key in data:
                    if key == 'jacobian':
                        continue  # Skip jacobian to save space (compute on-the-fly if needed)
                    end_idx = min(idx + current_batch, num_samples)
                    actual_len = end_idx - idx
                    hf[key][idx:end_idx] = data[key][:actual_len].numpy()
                
                idx += current_batch
                pbar.update(current_batch)
            
            pbar.close()
            
            # Store metadata
            hf.attrs['num_samples'] = num_samples
            hf.attrs['robot'] = 'UR5e'
            hf.attrs['num_joints'] = 6
            hf.attrs['dh_params'] = str(self.dh_params.params.numpy())


class IKDataset(Dataset):
    """
    PyTorch Dataset for loading IK data from HDF5.
    """
    
    def __init__(self, h5_path: str, split: str = 'train',
                 load_jacobian: bool = False,
                 transform=None):
        """
        Args:
            h5_path: Path to HDF5 file
            split: 'train', 'val', or 'test'
            load_jacobian: Whether to load Jacobian data
            transform: Optional transform
        """
        self.h5_path = h5_path
        self.load_jacobian = load_jacobian
        self.transform = transform
        
        # Open file and get length
        with h5py.File(h5_path, 'r') as hf:
            self.length = len(hf['joint_angles'])
            
            # Split indices
            if split == 'train':
                self.start_idx = 0
                self.end_idx = int(self.length * 0.8)
            elif split == 'val':
                self.start_idx = int(self.length * 0.8)
                self.end_idx = int(self.length * 0.9)
            else:  # test
                self.start_idx = int(self.length * 0.9)
                self.end_idx = self.length
        
        self.length = self.end_idx - self.start_idx
        
        # Cache file handle
        self._file = None
    
    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        if self._file is None:
            self._file = h5py.File(self.h5_path, 'r')
        
        actual_idx = self.start_idx + idx
        
        # Use .copy() to avoid read-only array issues from h5py
        # Use int() to safely cast float32 labels to long tensors
        sample = {
            'joint_angles': torch.from_numpy(self._file['joint_angles'][actual_idx].copy()),
            'pose': torch.from_numpy(self._file['pose'][actual_idx].copy()),
            'manipulability': torch.tensor(self._file['manipulability'][actual_idx]),
            'singularity_index': torch.tensor(self._file['singularity_index'][actual_idx]),
            'collision_flag': torch.tensor(self._file['collision_flag'][actual_idx]),
            'workspace_label': torch.tensor(int(self._file['workspace_label'][actual_idx]), dtype=torch.long),
            'configuration_label': torch.tensor(int(self._file['configuration_label'][actual_idx]), dtype=torch.long),
        }
        
        if self.transform:
            sample = self.transform(sample)
        
        return sample    
 
    def __del__(self):
        if self._file is not None:
            self._file.close()

class IKDataModule(pl.LightningDataModule):
    """
    PyTorch Lightning DataModule for IK dataset.
    """
    
    def __init__(self, data_path: str, config: TrainingConfig):
        super().__init__()
        self.data_path = data_path
        self.config = config
        self.batch_size = config.batch_size
        self.num_workers = config.num_workers
    
    def setup(self, stage: str = None):
        self.train_dataset = IKDataset(self.data_path, split='train')
        self.val_dataset = IKDataset(self.data_path, split='val')
        self.test_dataset = IKDataset(self.data_path, split='test')
    
    def train_dataloader(self):
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True,
            prefetch_factor=4
        )
    
    def val_dataloader(self):
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True
        )
    
    def test_dataloader(self):
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
            persistent_workers=True
        )

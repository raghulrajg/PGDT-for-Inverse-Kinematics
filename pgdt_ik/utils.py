"""
Utility functions for PGDT project.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Optional, Tuple, List, Dict
import time


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size_mb(model: torch.nn.Module) -> float:
    """Get model size in MB."""
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / 1024 ** 2


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    import random
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def normalize_quaternion(quat: torch.Tensor) -> torch.Tensor:
    """Normalize quaternion to unit length."""
    return quat / quat.norm(dim=-1, keepdim=True)


def quaternion_to_rotation_matrix(quat: torch.Tensor) -> torch.Tensor:
    """Convert quaternion (w, x, y, z) to rotation matrix."""
    w, x, y, z = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    
    R = torch.stack([
        1 - 2*(y**2 + z**2), 2*(x*y - w*z), 2*(x*z + w*y),
        2*(x*y + w*z), 1 - 2*(x**2 + z**2), 2*(y*z - w*x),
        2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x**2 + y**2)
    ], dim=-1).reshape(*quat.shape[:-1], 3, 3)
    
    return R


def rotation_matrix_to_euler(R: torch.Tensor, seq: str = 'xyz') -> torch.Tensor:
    """Convert rotation matrix to Euler angles."""
    # Implementation depends on convention
    # This is a simplified version for 'xyz' convention
    pass


def visualize_ik_solution(joint_angles: np.ndarray, fk_model=None, 
                          ax=None, show_workspace: bool = True) -> plt.Figure:
    """
    Visualize an IK solution by plotting the robot configuration.
    """
    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=(10, 10), projection='3d')
    else:
        fig = ax.figure
    
    if fk_model is not None:
        # Compute joint positions using FK
        q = torch.tensor(joint_angles, dtype=torch.float64)
        transforms = fk_model.forward_kinematics(q, return_intermediate=True)
        
        positions = [torch.zeros(3)]
        for T in transforms:
            positions.append(T[:3, 3].numpy())
        
        positions = np.array(positions)
        
        # Plot links
        ax.plot(positions[:, 0], positions[:, 1], positions[:, 2], 
                'b-o', linewidth=2, markersize=8)
        
        # Plot end-effector
        ax.scatter(*positions[-1], c='red', s=100, marker='*', label='End-Effector')
    
    ax.set_xlabel('X (m)')
    ax.set_ylabel('Y (m)')
    ax.set_zlabel('Z (m)')
    ax.set_title('IK Solution Visualization')
    ax.legend()
    
    return fig


def plot_training_curves(log_dir: str, output_path: Optional[str] = None) -> plt.Figure:
    """
    Plot training curves from TensorBoard logs.
    """
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    
    # Load events
    event_acc = EventAccumulator(log_dir)
    event_acc.Reload()
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Loss curves
    if 'train/total' in event_acc.Tags()['scalars']:
        train_loss = event_acc.Scalars('train/total')
        steps = [x.step for x in train_loss]
        values = [x.value for x in train_loss]
        axes[0, 0].semilogy(steps, values, label='Train Loss')
    
    if 'val/loss' in event_acc.Tags()['scalars']:
        val_loss = event_acc.Scalars('val/loss')
        steps = [x.step for x in val_loss]
        values = [x.value for x in val_loss]
        axes[0, 0].semilogy(steps, values, label='Val Loss')
    
    axes[0, 0].set_xlabel('Step')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].set_title('Training & Validation Loss')
    axes[0, 0].legend()
    axes[0, 0].grid(True)
    
    # Position error
    if 'val/position_error_mm' in event_acc.Tags()['scalars']:
        pos_err = event_acc.Scalars('val/position_error_mm')
        steps = [x.step for x in pos_err]
        values = [x.value for x in pos_err]
        axes[0, 1].plot(steps, values, label='Position Error')
        axes[0, 1].set_xlabel('Step')
        axes[0, 1].set_ylabel('Error (mm)')
        axes[0, 1].set_title('Position Error')
        axes[0, 1].grid(True)
    
    # Individual losses
    loss_keys = [k for k in event_acc.Tags()['scalars'] if k.startswith('train/') and k != 'train/total']
    if loss_keys:
        for key in loss_keys[:5]:  # Plot first 5 individual losses
            data = event_acc.Scalars(key)
            steps = [x.step for x in data]
            values = [x.value for x in data]
            axes[1, 0].plot(steps, values, label=key.replace('train/', ''))
        axes[1, 0].set_xlabel('Step')
        axes[1, 0].set_ylabel('Loss')
        axes[1, 0].set_title('Individual Loss Components')
        axes[1, 0].legend()
        axes[1, 0].grid(True)
    
    # Learning rate
    if 'lr-AdamW' in event_acc.Tags()['scalars']:
        lr = event_acc.Scalars('lr-AdamW')
        steps = [x.step for x in lr]
        values = [x.value for x in lr]
        axes[1, 1].plot(steps, values, label='Learning Rate')
        axes[1, 1].set_xlabel('Step')
        axes[1, 1].set_ylabel('LR')
        axes[1, 1].set_title('Learning Rate Schedule')
        axes[1, 1].grid(True)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
    
    return fig


def benchmark_inference(model, input_shape: Tuple[int, ...], device: str = 'cuda',
                        num_warmup: int = 10, num_runs: int = 100) -> Dict[str, float]:
    """
    Benchmark inference time.
    """
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(input_shape, device=device)
    
    # Warmup
    for _ in range(num_warmup):
        with torch.no_grad():
            _ = model(dummy_input)
    
    torch.cuda.synchronize()
    
    # Benchmark
    times = []
    for _ in range(num_runs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        
        with torch.no_grad():
            _ = model(dummy_input)
        
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1000)
    
    return {
        'mean_ms': float(np.mean(times)),
        'std_ms': float(np.std(times)),
        'min_ms': float(np.min(times)),
        'max_ms': float(np.max(times)),
        'p95_ms': float(np.percentile(times, 95)),
        'throughput': float(input_shape[0] / (np.mean(times) / 1000))
    }

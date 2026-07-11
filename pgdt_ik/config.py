"""
Configuration for Physics-Guided Diffusion Transformer (PGDT)
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import torch


@dataclass
class DHParameters:
    """DH Parameters for UR5e robot"""
    # UR5e DH Parameters: [a, alpha, d, theta_offset]
    # Format: each row is [a (m), alpha (rad), d (m), theta_offset (rad)]
    params: torch.Tensor = field(default_factory=lambda: torch.tensor([
        [0.0,      torch.pi/2,  0.1625, 0.0],       # Joint 1
        [-0.425,   0.0,        0.0,    0.0],        # Joint 2
        [-0.3922,  0.0,        0.0,    0.0],        # Joint 3
        [0.0,      torch.pi/2,  0.1333, 0.0],       # Joint 4
        [0.0,     -torch.pi/2,  0.0997, 0.0],       # Joint 5
        [0.0,      0.0,        0.0996, 0.0],        # Joint 6
    ], dtype=torch.float64))
    
    joint_limits: torch.Tensor = field(default_factory=lambda: torch.tensor([
        [-2*torch.pi, 2*torch.pi],   # Joint 1
        [-2*torch.pi, 2*torch.pi],   # Joint 2
        [-torch.pi,   torch.pi],     # Joint 3
        [-2*torch.pi, 2*torch.pi],   # Joint 4
        [-2*torch.pi, 2*torch.pi],   # Joint 5
        [-2*torch.pi, 2*torch.pi],   # Joint 6
    ], dtype=torch.float64))


@dataclass
class ModelConfig:
    """Model architecture configuration"""
    # Input dimensions
    pose_dim: int = 7  # x, y, z + quaternion (w, x, y, z)
    joint_dim: int = 6  # 6-DOF robot
    
    # Pose Transformer Encoder
    pose_encoder_layers: int = 4
    pose_encoder_hidden: int = 512
    pose_encoder_heads: int = 8
    pose_encoder_dropout: float = 0.1
    
    # Latent space
    latent_dim: int = 256
    
    # Diffusion Transformer (DiT)
    dit_layers: int = 24
    dit_hidden: int = 1024
    dit_heads: int = 16
    dit_dropout: float = 0.1
    dit_mlp_ratio: int = 4
    
    # Diffusion
    num_diffusion_steps: int = 100
    num_candidates: int = 100  # Number of candidate solutions
    noise_schedule: str = "cosine"  # "linear", "cosine", "sigmoid"
    
    # Time embedding
    time_embed_dim: int = 512
    
    # Estimated parameters: ~150M
    # Calculation: 
    # - Pose Encoder: ~10M
    # - DiT: ~140M (24 layers * 1024^2 * 12 params per layer)
    # - Projection heads: ~1M


@dataclass
class TrainingConfig:
    """Training configuration"""
    # Dataset
    num_samples_train: int = 40_000_000
    num_samples_val: int = 5_000_000
    num_samples_test: int = 5_000_000
    
    # Training
    batch_size: int = 2048
    num_workers: int = 32
    max_epochs: int = 1000
    gradient_clip_val: float = 1.0
    
    # Optimizer
    learning_rate: float = 1e-4
    weight_decay: float = 0.01
    betas: Tuple[float, float] = (0.9, 0.999)
    warmup_steps: int = 10000
    
    # Scheduler
    scheduler: str = "cosine_annealing"
    min_lr: float = 1e-6
    
    # Loss weights
    joint_loss_weight: float = 1.0
    fk_loss_weight: float = 10.0
    orientation_loss_weight: float = 5.0
    collision_loss_weight: float = 100.0
    joint_limit_loss_weight: float = 50.0
    manipulability_loss_weight: float = 1.0
    smoothness_loss_weight: float = 0.1
    diffusion_loss_weight: float = 1.0
    
    # Mixed precision
    use_fp16: bool = True
    
    # Checkpointing
    save_top_k: int = 3
    save_every_n_epochs: int = 10


@dataclass
class MDNConfig:
    """Mixture Density Network baseline configuration"""
    hidden_layers: List[int] = field(default_factory=lambda: [1024, 1024, 512, 512])
    num_gaussians: int = 20  # Number of mixture components
    dropout: float = 0.1
    use_batch_norm: bool = True


@dataclass
class EvaluationConfig:
    """Evaluation configuration"""
    metrics: List[str] = field(default_factory=lambda: [
        "position_error_mm",
        "orientation_error_deg",
        "joint_limit_violations",
        "collision_rate",
        "manipulability_score",
        "success_rate_1mm",
        "success_rate_5mm",
        "success_rate_10mm",
        "inference_time_ms",
        "singularity_rate"
    ])
    
    # Comparison methods
    baselines: List[str] = field(default_factory=lambda: [
        "analytical_ik",
        "mlp_baseline",
        "mdn_baseline",
        "pgdt"
    ])
    
    num_test_samples: int = 100_000


def get_default_config() -> Tuple[DHParameters, ModelConfig, TrainingConfig, MDNConfig, EvaluationConfig]:
    """Get all default configurations"""
    return (
        DHParameters(),
        ModelConfig(),
        TrainingConfig(),
        MDNConfig(),
        EvaluationConfig()
    )

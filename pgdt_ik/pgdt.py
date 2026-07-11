"""
Physics-Guided Diffusion Transformer (PGDT) for Inverse Kinematics.
Main model combining all components.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple
from .config import ModelConfig, DHParameters
from .dh_kinematics import DifferentiableFK
from .transformer import PoseTransformerEncoder, DiffusionTransformer
from .diffusion import NoiseScheduler, DDIMSampler, MultiSolutionSampler
from .losses import PhysicsGuidedLoss, SolutionSelectionLoss


class PGDT(nn.Module):
    """
    Physics-Guided Diffusion Transformer for Inverse Kinematics.
    
    Architecture:
        1. Pose Transformer Encoder: Encodes target pose to latent
        2. Diffusion Transformer: Denoises joint angle samples
        3. Physics Verification: Selects best solution from candidates
    
    This model generates multiple IK solutions and selects the physically
    optimal one, unlike traditional methods that output a single solution.
    """
    
    def __init__(self, dh_params: DHParameters, config: ModelConfig):
        super().__init__()
        
        self.config = config
        self.dh_params = dh_params
        
        # Differentiable FK for physics guidance
        self.fk = DifferentiableFK(dh_params)
        
        # Pose Encoder
        self.pose_encoder = PoseTransformerEncoder(config)
        
        # Diffusion Transformer
        self.dit = DiffusionTransformer(config)
        
        # Noise scheduler
        self.noise_scheduler = NoiseScheduler(
            num_steps=config.num_diffusion_steps,
            schedule=config.noise_schedule
        )
        
        # Samplers
        self.ddim_sampler = DDIMSampler(
            self.noise_scheduler,
            num_inference_steps=min(50, config.num_diffusion_steps),
            eta=0.0
        )
        
        self.multi_sampler = MultiSolutionSampler(
            self.ddim_sampler,
            num_candidates=config.num_candidates
        )
        
        # Loss functions
        self.physics_loss = SolutionSelectionLoss(self.fk)
        
        # For training loss
        self.train_loss_fn = None  # Set during training
        
    def encode_pose(self, pose: torch.Tensor) -> torch.Tensor:
        """Encode target pose to latent representation."""
        return self.pose_encoder(pose)
    
    def predict_x0_from_noise(self, noisy_joints: torch.Tensor, 
                               noise_pred: torch.Tensor,
                               t: torch.Tensor) -> torch.Tensor:
        """Predict x0 from noise prediction."""
        sqrt_recip_alpha_bar = self.noise_scheduler.sqrt_recip_alpha_bar[t].view(-1, 1)
        sqrt_recipm1_alpha_bar = self.noise_scheduler.sqrt_recipm1_alpha_bar[t].view(-1, 1)
        
        x0_pred = sqrt_recip_alpha_bar * noisy_joints - sqrt_recipm1_alpha_bar * noise_pred
        return torch.clamp(x0_pred, -torch.pi, torch.pi)
    
    def forward(self, pose: torch.Tensor, q_target: torch.Tensor,
                t: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Training forward pass.
        
        Args:
            pose: (B, 7) target pose
            q_target: (B, joint_dim) ground truth joint angles
            t: Optional pre-sampled timesteps
            
        Returns:
            Dictionary with predictions and loss components
        """
        B = pose.shape[0]
        device = pose.device
        
        # Sample random timesteps if not provided
        if t is None:
            t = torch.randint(
                0, self.noise_scheduler.num_steps, (B,), 
                device=device, dtype=torch.long
            )
        
        # Encode pose
        pose_latent = self.encode_pose(pose)
        
        # Sample noise
        noise = torch.randn_like(q_target)
        
        # Add noise to get noisy joints
        noisy_joints = self.noise_scheduler.add_noise(q_target, noise, t)
        
        # Predict noise
        noise_pred = self.dit(noisy_joints, t, pose_latent)
        
        # Predict x0 for physics losses
        x0_pred = self.predict_x0_from_noise(noisy_joints, noise_pred, t)
        
        return {
            'noise_pred': noise_pred,
            'noise_target': noise,
            'x0_pred': x0_pred,
            'q_target': q_target,
            'target_pose': pose,
            't': t,
            'pose_latent': pose_latent
        }
    
    @torch.no_grad()
    def solve(self, pose: torch.Tensor, 
              num_candidates: Optional[int] = None,
              return_all_candidates: bool = False) -> Dict[str, torch.Tensor]:
        """
        Solve IK for given poses.
        
        Args:
            pose: (B, 7) target poses
            num_candidates: Override number of candidates
            return_all_candidates: If True, return all candidates
            
        Returns:
            Dictionary with best solution and metadata
        """
        B = pose.shape[0]
        device = pose.device
        
        if num_candidates is None:
            num_candidates = self.config.num_candidates
        
        # Encode pose
        pose_latent = self.encode_pose(pose)
        
        # Sample multiple candidates
        candidates = self.multi_sampler.sample_multiple(
            self.dit, pose_latent, self.config.joint_dim, device
        )  # (B, num_candidates, joint_dim)
        
        # Select best solution using physics
        selection = self.physics_loss(candidates, pose)
        
        result = {
            'best_solution': selection['best_solution'],
            'best_idx': selection['best_idx'],
        }
        
        if return_all_candidates:
            result['candidates'] = candidates
            result['scores'] = selection['total_score']
        
        return result
    
    @torch.no_grad()
    def solve_single(self, pose: torch.Tensor, 
                     num_candidates: int = 100) -> torch.Tensor:
        """
        Convenience method for single pose.
        
        Args:
            pose: (7,) target pose
            
        Returns:
            best_solution: (joint_dim,) best joint configuration
        """
        if pose.dim() == 1:
            pose = pose.unsqueeze(0)
        
        result = self.solve(pose, num_candidates=num_candidates)
        return result['best_solution'].squeeze(0)
    
    def get_num_parameters(self) -> int:
        """Get total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def get_model_size_mb(self) -> float:
        """Get model size in MB."""
        num_params = self.get_num_parameters()
        return num_params * 4 / (1024 ** 2)  # Assuming float32


class PGDTWithLoss(nn.Module):
    """
    PGDT wrapper that includes the full physics-guided loss.
    Used during training.
    """
    
    def __init__(self, pgdt: PGDT, train_config):
        super().__init__()
        self.pgdt = pgdt
        self.loss_fn = PhysicsGuidedLoss(pgdt.fk, train_config)
    
    def forward(self, pose: torch.Tensor, q_target: torch.Tensor,
                t: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Forward pass with loss computation."""
        outputs = self.pgdt(pose, q_target, t)
        
        # Compute physics-guided losses
        losses = self.loss_fn(
            q_pred=outputs['x0_pred'],
            q_target=outputs['q_target'],
            target_pose=outputs['target_pose'],
            noise_pred=outputs['noise_pred'],
            noise_target=outputs['noise_target'],
            t=outputs['t']
        )
        
        outputs.update(losses)
        return outputs

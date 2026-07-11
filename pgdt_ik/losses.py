"""
Physics-guided loss functions for PGDT training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional
from .dh_kinematics import DifferentiableFK
from .config import TrainingConfig


class PhysicsGuidedLoss(nn.Module):
    """
    Combined physics-guided loss for PGDT.
    
    Total Loss = 
        λ_joint * Joint Loss +
        λ_fk * FK Loss +
        λ_orient * Orientation Loss +
        λ_collision * Collision Loss +
        λ_jlimit * Joint Limit Loss +
        λ_manip * Manipulability Loss +
        λ_smooth * Smoothness Loss +
        λ_diff * Diffusion Loss
    """
    
    def __init__(self, fk: DifferentiableFK, config: TrainingConfig):
        super().__init__()
        self.fk = fk
        self.config = config
        
        # Loss weights
        self.w_joint = config.joint_loss_weight
        self.w_fk = config.fk_loss_weight
        self.w_orient = config.orientation_loss_weight
        self.w_collision = config.collision_loss_weight
        self.w_jlimit = config.joint_limit_loss_weight
        self.w_manip = config.manipulability_loss_weight
        self.w_smooth = config.smoothness_loss_weight
        self.w_diff = config.diffusion_loss_weight
    
    def joint_loss(self, q_pred: torch.Tensor, q_target: torch.Tensor) -> torch.Tensor:
        """
        L1 + L2 joint angle loss.
        """
        l1 = F.l1_loss(q_pred, q_target)
        l2 = F.mse_loss(q_pred, q_target)
        return l1 + l2
    
    def fk_loss(self, q_pred: torch.Tensor, target_pose: torch.Tensor) -> torch.Tensor:
        """
        Forward kinematics consistency loss.
        Ensures predicted joints produce correct end-effector pose.
        """
        # Move to FK dtype for precision
        q_pred_fk = q_pred.to(self.fk.dtype)
        target_pose_fk = target_pose.to(self.fk.dtype)
        
        pred_pose = self.fk.get_pose(q_pred_fk)
        
        # Position loss
        pos_loss = F.mse_loss(pred_pose[..., :3], target_pose_fk[..., :3])
        
        return pos_loss
    
    def orientation_loss(self, q_pred: torch.Tensor, target_pose: torch.Tensor) -> torch.Tensor:
        """
        Orientation error using quaternion distance.
        """
        q_pred_fk = q_pred.to(self.fk.dtype)
        target_pose_fk = target_pose.to(self.fk.dtype)
        
        pred_quat = self.fk.get_quaternion(q_pred_fk)
        target_quat = target_pose_fk[..., 3:7]
        
        # Quaternion distance: 1 - |q1 · q2|
        dot = (pred_quat * target_quat).sum(dim=-1).abs()
        orient_loss = (1 - dot).mean()
        
        return orient_loss
    
    def collision_loss(self, q_pred: torch.Tensor) -> torch.Tensor:
        """
        Penalize configurations that cause self-collision.
        """
        q_pred_fk = q_pred.to(self.fk.dtype)
        collision_penalty = self.fk.check_self_collision_simple(q_pred_fk)
        return collision_penalty.mean()
    
    def joint_limit_loss(self, q_pred: torch.Tensor) -> torch.Tensor:
        """
        Soft penalty for joint limit violations.
        """
        q_pred_fk = q_pred.to(self.fk.dtype)
        return self.fk.check_joint_limits(q_pred_fk).mean()
    
    def manipulability_loss(self, q_pred: torch.Tensor) -> torch.Tensor:
        """
        Encourage high manipulability (dexterity).
        """
        q_pred_fk = q_pred.to(self.fk.dtype)
        manip = self.fk.compute_manipulability(q_pred_fk)
        
        # Negative because we want to maximize manipulability
        return -manip.mean()
    
    def smoothness_loss(self, q_pred: torch.Tensor, 
                        q_prev: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Encourage smooth joint trajectories.
        If q_prev is None, use temporal smoothness within batch.
        """
        if q_prev is not None:
            # Joint velocity penalty
            return F.mse_loss(q_pred, q_prev)
        else:
            # Use variance as smoothness proxy (lower = smoother)
            return q_pred.var(dim=0).mean()
    
    def diffusion_loss(self, noise_pred: torch.Tensor, noise_target: torch.Tensor,
                       t: torch.Tensor) -> torch.Tensor:
        """
        Standard diffusion loss with SNR weighting.
        """
        # Simple MSE
        mse_loss = F.mse_loss(noise_pred, noise_target)
        
        # SNR-weighted loss (optional, can improve quality)
        # snr_weight = self.scheduler.get_loss_weight(t)
        # weighted_loss = (snr_weight * (noise_pred - noise_target) ** 2).mean()
        
        return mse_loss
    
    def forward(self, 
                q_pred: torch.Tensor,          # Predicted joint angles (x0)
                q_target: torch.Tensor,         # Ground truth joint angles
                target_pose: torch.Tensor,      # Target end-effector pose
                noise_pred: torch.Tensor,       # Predicted noise
                noise_target: torch.Tensor,     # True noise
                t: torch.Tensor,                # Timesteps
                q_prev: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Compute all losses.
        
        Returns:
            Dictionary with individual losses and total loss
        """
        losses = {}
        
        # Individual losses
        losses['joint'] = self.w_joint * self.joint_loss(q_pred, q_target)
        losses['fk'] = self.w_fk * self.fk_loss(q_pred, target_pose)
        losses['orientation'] = self.w_orient * self.orientation_loss(q_pred, target_pose)
        losses['collision'] = self.w_collision * self.collision_loss(q_pred)
        losses['joint_limit'] = self.w_jlimit * self.joint_limit_loss(q_pred)
        losses['manipulability'] = self.w_manip * self.manipulability_loss(q_pred)
        losses['smoothness'] = self.w_smooth * self.smoothness_loss(q_pred, q_prev)
        losses['diffusion'] = self.w_diff * self.diffusion_loss(noise_pred, noise_target, t)
        
        # Total loss
        losses['total'] = sum(losses.values())
        
        return losses


class SolutionSelectionLoss(nn.Module):
    """
    Loss for selecting the best solution from multiple candidates.
    Used during inference-time optimization.
    """
    
    def __init__(self, fk: DifferentiableFK):
        super().__init__()
        self.fk = fk
    
    def forward(self, candidates: torch.Tensor, target_pose: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute selection scores for candidates.
        
        Args:
            candidates: (B, num_candidates, joint_dim)
            target_pose: (B, 7)
            
        Returns:
            Dictionary with scores and best index
        """
        B, N, J = candidates.shape
        candidates_flat = candidates.reshape(B * N, J)
        target_expanded = target_pose.unsqueeze(1).expand(-1, N, -1).reshape(B * N, -1)
        
        # FK error
        pred_pose = self.fk.get_pose(candidates_flat.to(self.fk.dtype))
        pos_error = (pred_pose[..., :3] - target_expanded[..., :3].to(self.fk.dtype)).norm(dim=-1)
        quat_error = 1 - (pred_pose[..., 3:7] * target_expanded[..., 3:7].to(self.fk.dtype)).sum(dim=-1).abs()
        
        fk_score = pos_error + quat_error * 0.5
        fk_score = fk_score.reshape(B, N)
        
        # Joint limit penalty
        jlimit_penalty = self.fk.check_joint_limits(candidates_flat.to(self.fk.dtype))
        jlimit_penalty = jlimit_penalty.reshape(B, N)
        
        # Collision penalty
        collision_penalty = self.fk.check_self_collision_simple(candidates_flat.to(self.fk.dtype))
        collision_penalty = collision_penalty.reshape(B, N)
        
        # Manipulability bonus
        manip = self.fk.compute_manipulability(candidates_flat.to(self.fk.dtype))
        manip_bonus = -manip.reshape(B, N)  # Negative because higher is better
        
        # Combined score (lower is better)
        total_score = fk_score + 10 * jlimit_penalty + 100 * collision_penalty + 0.1 * manip_bonus
        
        # Get best solution
        best_idx = total_score.argmin(dim=-1)
        best_solution = candidates.gather(1, best_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, J)).squeeze(1)
        
        return {
            'fk_score': fk_score,
            'jlimit_penalty': jlimit_penalty,
            'collision_penalty': collision_penalty,
            'manip_bonus': manip_bonus,
            'total_score': total_score,
            'best_idx': best_idx,
            'best_solution': best_solution
        }

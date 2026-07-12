"""
Mixture Density Network (MDN) baseline for IK.
A strong baseline that predicts multiple solutions via mixture model.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Dict, Optional
from .config import MDNConfig, ModelConfig
from .dh_kinematics import DifferentiableFK


class MDNBlock(nn.Module):
    """Block with linear layer, batch norm, and activation."""
    
    def __init__(self, in_dim: int, out_dim: int, use_batch_norm: bool = True,
                 dropout: float = 0.1):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.bn = nn.BatchNorm1d(out_dim) if use_batch_norm else None
        self.dropout = nn.Dropout(dropout)
        self.act = nn.GELU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear(x)
        if self.bn is not None:
            x = self.bn(x)
        x = self.act(x)
        x = self.dropout(x)
        return x


class MixtureDensityNetwork(nn.Module):
    """
    Mixture Density Network for IK.
    
    Outputs parameters of a Gaussian mixture model over joint angles:
    - Mixing coefficients (pi): softmax over K components
    - Means (mu): K * D values
    - Standard deviations (sigma): K * D values (positive via softplus)
    
    where K = num_gaussians, D = num_joints
    """
    
    def __init__(self, pose_dim: int = 7, joint_dim: int = 6, 
                 config: MDNConfig = None):
        super().__init__()
        
        if config is None:
            config = MDNConfig()
        
        self.pose_dim = pose_dim
        self.joint_dim = joint_dim
        self.num_gaussians = config.num_gaussians
        self.hidden_layers = config.hidden_layers
        
        # Build encoder
        layers = []
        in_dim = pose_dim
        for hidden_dim in config.hidden_layers:
            layers.append(MDNBlock(in_dim, hidden_dim, config.use_batch_norm, config.dropout))
            in_dim = hidden_dim
        
        self.encoder = nn.Sequential(*layers)
        
        # Output layers for MDN parameters
        # Total outputs: K (mixing) + K*D (means) + K*D (stds)
        self.out_dim = self.num_gaussians * (1 + 2 * joint_dim)
        self.output_layer = nn.Linear(in_dim, self.out_dim)
        
        # Initialize outputs
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights for stable training."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
    
    def forward(self, pose: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            pose: (B, 7) target pose
            
        Returns:
            pi: (B, K) mixing coefficients
            mu: (B, K, D) means
            sigma: (B, K, D) standard deviations
        """
        h = self.encoder(pose)
        out = self.output_layer(h)
        
        # Split into components
        K = self.num_gaussians
        D = self.joint_dim
        
        # Mixing coefficients (use log-softmax for numerical stability)
        pi_logits = out[:, :K]
        pi = F.softmax(pi_logits, dim=-1)
        
        # Means
        mu = out[:, K:K+K*D].reshape(-1, K, D)
        
        # Standard deviations (ensure positive)
        sigma_raw = out[:, K+K*D:]
        sigma = F.softplus(sigma_raw).reshape(-1, K, D) + 1e-6  # Minimum std
        
        return pi, mu, sigma
    
    def sample(self, pose: torch.Tensor, num_samples: int = 1) -> torch.Tensor:
        """
        Sample from the mixture model.
        
        Args:
            pose: (B, 7) target pose
            num_samples: Number of samples per pose
            
        Returns:
            samples: (B, num_samples, D)
        """
        pi, mu, sigma = self.forward(pose)
        B = pose.shape[0]
        K = self.num_gaussians
        D = self.joint_dim
        
        # Sample mixture components
        component_idx = torch.multinomial(pi, num_samples, replacement=True)  # (B, num_samples)
        
        # Get means and stds for selected components
        mu_selected = mu.gather(1, component_idx.unsqueeze(-1).expand(-1, -1, D))  # (B, num_samples, D)
        sigma_selected = sigma.gather(1, component_idx.unsqueeze(-1).expand(-1, -1, D))
        
        # Sample from Gaussian
        samples = mu_selected + sigma_selected * torch.randn_like(mu_selected)
        
        return samples
    
    def get_best_solution(self, pose: torch.Tensor, 
                          fk: Optional[DifferentiableFK] = None,
                          target_pose: Optional[torch.Tensor] = None,
                          num_samples: int = 100) -> Dict[str, torch.Tensor]:
        """
        Get the best solution from multiple samples.
        
        Args:
            pose: (B, 7) target pose
            fk: Differentiable FK for verification
            target_pose: (B, 7) for FK verification
            num_samples: Number of candidate solutions
            
        Returns:
            Dictionary with best solution and metadata
        """
        samples = self.sample(pose, num_samples)  # (B, num_samples, D)
        
        if fk is not None and target_pose is not None:
            B, N, D = samples.shape
            samples_flat = samples.reshape(B * N, D)
            target_expanded = target_pose.unsqueeze(1).expand(-1, N, -1).reshape(B * N, -1)
            
            # Compute FK error
            pred_pose = fk.get_pose(samples_flat.to(fk.dtype))
            pos_error = (pred_pose[..., :3] - target_expanded[..., :3].to(fk.dtype)).norm(dim=-1)
            
            scores = pos_error.reshape(B, N)
            best_idx = scores.argmin(dim=-1)
        else:
            # Fall back to highest probability component
            pi, mu, sigma = self.forward(pose)
            best_idx = pi.argmax(dim=-1)
        
        best_solution = samples.gather(
            1, best_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, D)
        ).squeeze(1)
        
        return {
            'candidates': samples,
            'best_idx': best_idx,
            'best_solution': best_solution
        }
    
    def loss(self, pose: torch.Tensor, q_target: torch.Tensor) -> torch.Tensor:
        """
        Compute negative log-likelihood loss.
        
        Args:
            pose: (B, 7) target pose
            q_target: (B, D) ground truth joint angles
            
        Returns:
            nll: Negative log-likelihood
        """
        pi, mu, sigma = self.forward(pose)
        B = pose.shape[0]
        K = self.num_gaussians
        D = self.joint_dim
        
        # Expand target for all components
        q_expanded = q_target.unsqueeze(1).expand(-1, K, -1)  # (B, K, D)
        
        # Compute log probability of each component
        log_prob = -0.5 * (
            ((q_expanded - mu) / sigma) ** 2 + 
            2 * torch.log(sigma) + 
            D * torch.log(torch.tensor(2 * torch.pi, device=pose.device))
        )  # (B, K, D)
        
        log_prob = log_prob.sum(dim=-1)  # (B, K)
        
        # Weighted by mixing coefficients
        log_prob = log_prob + torch.log(pi + 1e-10)  # (B, K)
        
        # Log-sum-exp for numerical stability
        max_log_prob = log_prob.max(dim=-1, keepdim=True)[0]
        nll = -max_log_prob.squeeze(-1) - torch.log(
            torch.exp(log_prob - max_log_prob).sum(dim=-1) + 1e-10
        )
        
        return nll.mean()


class PhysicsInformedMDN(MixtureDensityNetwork):
    """
    Physics-informed extension of MDN.
    Adds physics-based regularization during training.
    """
    
    def __init__(self, pose_dim: int = 7, joint_dim: int = 6, 
                 config: MDNConfig = None, fk: DifferentiableFK = None):
        super().__init__(pose_dim, joint_dim, config)
        self.fk = fk

    def physics_loss(self, pose: torch.Tensor, 
                     fk_weight: float = 10.0,
                     jlimit_weight: float = 50.0) -> torch.Tensor:
        """
        Compute physics-based regularization loss.
        Uses the highest probability component for efficiency.
        """
        pi, mu, sigma = self.forward(pose)
        
        B = pose.shape[0]
        D = self.joint_dim
        
        # Use weighted mean as representative solution
        best_idx = pi.argmax(dim=-1)  # Shape: (B,)
        
        # Correctly reshape and expand for 3D gathering: (B, 1, D)
        idx = best_idx.view(B, 1, 1).expand(B, 1, D)
        q_rep = mu.gather(1, idx).squeeze(1)  # Shape: (B, D)
        
        loss = torch.tensor(0.0, device=pose.device)
        
        if self.fk is not None:
            # FK consistency loss
            q_fk = q_rep.to(self.fk.dtype)
            pose_fk = pose.to(self.fk.dtype)
            pred_pose = self.fk.get_pose(q_fk)
            fk_loss = F.mse_loss(pred_pose[..., :3], pose_fk[..., :3])
            loss = loss + fk_weight * fk_loss
            
            # Joint limit loss
            jlimit_loss = self.fk.check_joint_limits(q_fk).mean()
            loss = loss + jlimit_weight * jlimit_loss
        
        return loss

    def loss_with_physics(self, pose: torch.Tensor, q_target: torch.Tensor,
                          fk_weight: float = 10.0,
                          jlimit_weight: float = 50.0,
                          physics_weight: float = 1.0) -> Dict[str, torch.Tensor]:
        """
        Combined NLL + physics loss.
        """
        nll_loss = self.loss(pose, q_target)
        phys_loss = self.physics_loss(pose, fk_weight, jlimit_weight)
        
        return {
            'nll': nll_loss,
            'physics': phys_loss,
            'total': nll_loss + physics_weight * phys_loss
        }

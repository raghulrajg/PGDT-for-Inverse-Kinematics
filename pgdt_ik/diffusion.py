"""
Diffusion process: noise scheduling, sampling, and denoising.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple
from .config import ModelConfig


class NoiseScheduler:
    """
    Noise schedule for diffusion process.
    Supports linear, cosine, and sigmoid schedules.
    """
    
    def __init__(self, num_steps: int = 1000, schedule: str = "cosine",
                 beta_start: float = 1e-4, beta_end: float = 0.02):
        self.num_steps = num_steps
        self.schedule = schedule
        
        if schedule == "linear":
            betas = torch.linspace(beta_start, beta_end, num_steps)
        elif schedule == "cosine":
            # Cosine schedule as in improved DDPM
            steps = torch.arange(num_steps + 1, dtype=torch.float64)
            alpha_bar = torch.cos(((steps / num_steps) + 0.008) / 1.008 * math.pi / 2) ** 2
            alpha_bar = alpha_bar / alpha_bar[0]
            betas = 1 - (alpha_bar[1:] / alpha_bar[:-1])
            betas = torch.clamp(betas, 0.0001, 0.9999)
        elif schedule == "sigmoid":
            # Sigmoid schedule
            betas = torch.linspace(-6, 6, num_steps)
            betas = torch.sigmoid(betas) * (beta_end - beta_start) + beta_start
        else:
            raise ValueError(f"Unknown schedule: {schedule}")
        
        self.register_buffer = lambda name, val: setattr(self, name, val)
        
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        
        self.betas = betas.float()
        self.alphas = alphas.float()
        self.alpha_bar = alpha_bar.float()
        self.alpha_bar_prev = F.pad(alpha_bar[:-1], (1, 0), value=1.0).float()
        
        # Precompute useful quantities
        self.sqrt_alpha_bar = torch.sqrt(alpha_bar).float()
        self.sqrt_one_minus_alpha_bar = torch.sqrt(1.0 - alpha_bar).float()
        self.sqrt_recip_alpha_bar = torch.sqrt(1.0 / alpha_bar).float()
        self.sqrt_recipm1_alpha_bar = torch.sqrt(1.0 / alpha_bar - 1).float()
        
        # Posterior q(x_{t-1} | x_t, x_0)
        posterior_variance = (
            betas * (1.0 - alpha_bar_prev) / (1.0 - alpha_bar)
        )
        self.posterior_variance = posterior_variance.float()
        self.posterior_log_variance_clipped = torch.log(
            torch.clamp(posterior_variance, min=1e-20)
        ).float()
        self.posterior_mean_coef1 = (
            betas * torch.sqrt(alpha_bar_prev) / (1.0 - alpha_bar)
        ).float()
        self.posterior_mean_coef2 = (
            (1.0 - alpha_bar_prev) * torch.sqrt(alphas) / (1.0 - alpha_bar)
        ).float()
    
    def add_noise(self, x_0: torch.Tensor, noise: torch.Tensor, 
                  t: torch.Tensor) -> torch.Tensor:
        """
        Add noise to x_0 at timestep t.
        
        q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
        """
        # Get schedule values for timesteps
        sqrt_alpha_bar_t = self.sqrt_alpha_bar[t].view(-1, 1)
        sqrt_one_minus_alpha_bar_t = self.sqrt_one_minus_alpha_bar[t].view(-1, 1)
        
        return sqrt_alpha_bar_t * x_0 + sqrt_one_minus_alpha_bar_t * noise
    
    def get_loss_weight(self, t: torch.Tensor) -> torch.Tensor:
        """Get loss weighting for SNR-based loss."""
        snr = self.alpha_bar[t] / (1 - self.alpha_bar[t])
        return torch.clamp(snr, max=5.0).view(-1, 1)
    
    def step(self, model_output: torch.Tensor, t: int, x_t: torch.Tensor,
             predict_x0: bool = False) -> torch.Tensor:
        """
        Single denoising step (DDPM).
        
        Args:
            model_output: Model prediction (noise or x0)
            t: Current timestep
            x_t: Current noisy sample
            predict_x0: If True, model predicts x0 directly
            
        Returns:
            x_{t-1}: Denoised sample
        """
        if predict_x0:
            x0_pred = model_output
        else:
            # Predict x0 from noise
            x0_pred = (
                self.sqrt_recip_alpha_bar[t] * x_t - 
                self.sqrt_recipm1_alpha_bar[t] * model_output
            )
        
        # Clip x0 to reasonable range
        x0_pred = torch.clamp(x0_pred, -math.pi, math.pi)
        
        # Compute posterior mean
        posterior_mean = (
            self.posterior_mean_coef1[t] * x0_pred +
            self.posterior_mean_coef2[t] * x_t
        )
        
        if t == 0:
            return posterior_mean
        
        # Add noise
        noise = torch.randn_like(x_t)
        variance = self.posterior_variance[t]
        
        return posterior_mean + torch.sqrt(variance) * noise


class DDIMSampler:
    """
    DDIM sampler for faster inference.
    """
    
    def __init__(self, scheduler: NoiseScheduler, num_inference_steps: int = 50,
                 eta: float = 0.0):
        self.scheduler = scheduler
        self.num_inference_steps = num_inference_steps
        self.eta = eta
        
        # Create timestep schedule
        self.timesteps = self._get_timesteps()
    
    def _get_timesteps(self) -> torch.Tensor:
        """Get uniformly spaced timesteps for DDIM."""
        step_ratio = self.scheduler.num_steps // self.num_inference_steps
        timesteps = (np.arange(0, self.num_inference_steps) * step_ratio).round().astype(np.int64)
        return torch.from_numpy(timesteps[::-1].copy())
    
    @torch.no_grad()
    def sample(self, model: nn.Module, shape: Tuple[int, ...],
               pose_latent: torch.Tensor, device: torch.device,
               return_intermediate: bool = False) -> torch.Tensor:
        """
        Generate samples using DDIM.
        
        Args:
            model: DiT model
            shape: Sample shape (B, joint_dim)
            pose_latent: (B, latent_dim) pose conditioning
            device: Device
            return_intermediate: If True, return all intermediate samples
            
        Returns:
            x_0: Generated samples
            or list of intermediate samples if return_intermediate
        """
        import numpy as np
        
        batch_size = shape[0]
        
        # Start from noise
        x = torch.randn(shape, device=device)
        
        intermediates = [x] if return_intermediate else None
        
        for i, t in enumerate(self.timesteps):
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            
            # Model prediction
            noise_pred = model(x, t_batch, pose_latent)
            
            # Predict x0
            x0_pred = (
                self.scheduler.sqrt_recip_alpha_bar[t] * x - 
                self.scheduler.sqrt_recipm1_alpha_bar[t] * noise_pred
            )
            x0_pred = torch.clamp(x0_pred, -math.pi, math.pi)
            
            # Get previous timestep
            t_prev = self.timesteps[i + 1] if i < len(self.timesteps) - 1 else -1
            
            # Compute direction pointing to x_t
            alpha_t = self.scheduler.alpha_bar[t]
            alpha_t_prev = self.scheduler.alpha_bar[t_prev] if t_prev >= 0 else torch.tensor(1.0)
            
            sigma = (
                self.eta * 
                torch.sqrt((1 - alpha_t_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_t_prev))
            )
            
            dir_xt = torch.sqrt(1 - alpha_t_prev - sigma ** 2) * noise_pred
            
            # Compute x_{t-1}
            x_prev = torch.sqrt(alpha_t_prev) * x0_pred + dir_xt
            
            if sigma > 0:
                x_prev = x_prev + sigma * torch.randn_like(x_prev)
            
            x = x_prev
            
            if return_intermediate:
                intermediates.append(x)
        
        return intermediates if return_intermediate else x


class MultiSolutionSampler:
    """
    Sample multiple IK solutions for a single pose.
    Uses different noise initializations.
    """
    
    def __init__(self, sampler: DDIMSampler, num_candidates: int = 100):
        self.sampler = sampler
        self.num_candidates = num_candidates
    
    @torch.no_grad()
    def sample_multiple(self, model: nn.Module, pose_latent: torch.Tensor,
                        joint_dim: int, device: torch.device) -> torch.Tensor:
        """
        Generate multiple candidate solutions for a single pose.
        
        Args:
            model: DiT model
            pose_latent: (B, latent_dim) - can be single pose or batch
            joint_dim: Number of joints
            device: Device
            
        Returns:
            candidates: (B, num_candidates, joint_dim)
        """
        B = pose_latent.shape[0]
        
        # Expand pose latent for all candidates
        pose_expanded = pose_latent.unsqueeze(1).expand(
            -1, self.num_candidates, -1
        ).reshape(B * self.num_candidates, -1)
        
        # Sample shape
        shape = (B * self.num_candidates, joint_dim)
        
        # Sample
        samples = self.sampler.sample(model, shape, pose_expanded, device)
        
        # Reshape to (B, num_candidates, joint_dim)
        candidates = samples.reshape(B, self.num_candidates, joint_dim)
        
        return candidates

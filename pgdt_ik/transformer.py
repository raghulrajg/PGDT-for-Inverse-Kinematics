"""
Pose Transformer Encoder and Diffusion Transformer (DiT) blocks.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Optional, Tuple
from .config import ModelConfig


class SinusoidalPositionEmbedding(nn.Module):
    """Sinusoidal position embedding for diffusion timesteps."""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return emb


class TimestepEmbedder(nn.Module):
    """Embed diffusion timesteps."""
    
    def __init__(self, hidden_size: int, time_embed_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            SinusoidalPositionEmbedding(hidden_size),
            nn.Linear(hidden_size, time_embed_dim),
            nn.SiLU(),
            nn.Linear(time_embed_dim, time_embed_dim),
        )
    
    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(t)


class PatchEmbed(nn.Module):
    """Embed pose into patches for transformer processing."""
    
    def __init__(self, pose_dim: int, embed_dim: int):
        super().__init__()
        self.proj = nn.Linear(pose_dim, embed_dim)
        self.norm = nn.LayerNorm(embed_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = self.norm(x)
        return x


class Attention(nn.Module):
    """Multi-head self-attention with optional causal mask."""
    
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, C = x.shape
        
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # (3, B, heads, N, head_dim)
        q, k, v = qkv.unbind(0)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        
        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))
        
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        
        return x


class CrossAttention(nn.Module):
    """Cross-attention between two sequences."""
    
    def __init__(self, dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        
        self.q_proj = nn.Linear(dim, dim)
        self.kv_proj = nn.Linear(dim, dim * 2)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        _, M, _ = context.shape
        
        q = self.q_proj(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv_proj(context).reshape(B, M, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)
        
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)
        
        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.dropout(x)
        
        return x


class MLP(nn.Module):
    """Feed-forward network with GELU activation."""
    
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class TransformerBlock(nn.Module):
    """Transformer block with self-attention and MLP."""
    
    def __init__(self, dim: int, num_heads: int, mlp_ratio: int = 4, 
                 dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, dim * mlp_ratio, dropout)
    
    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), mask)
        x = x + self.mlp(self.norm2(x))
        return x


class PoseTransformerEncoder(nn.Module):
    """
    Encodes target pose into latent representation.
    
    Input: (B, 7) - position (3) + quaternion (4)
    Output: (B, latent_dim)
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        
        # Project pose to embed dim
        self.pose_embed = PatchEmbed(config.pose_dim, config.pose_encoder_hidden)
        
        # Learnable CLS token
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.pose_encoder_hidden))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        
        # Positional embedding
        self.pos_embed = nn.Parameter(torch.zeros(1, 2, config.pose_encoder_hidden))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        
        # Transformer layers
        self.blocks = nn.ModuleList([
            TransformerBlock(
                dim=config.pose_encoder_hidden,
                num_heads=config.pose_encoder_heads,
                mlp_ratio=4,
                dropout=config.pose_encoder_dropout
            )
            for _ in range(config.pose_encoder_layers)
        ])
        
        self.norm = nn.LayerNorm(config.pose_encoder_hidden)
        
        # Project to latent dim
        self.proj = nn.Linear(config.pose_encoder_hidden, config.latent_dim)
    
    def forward(self, pose: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pose: (B, 7) target pose
            
        Returns:
            latent: (B, latent_dim) pose encoding
        """
        B = pose.shape[0]
        
        # Embed pose
        x = self.pose_embed(pose).unsqueeze(1)  # (B, 1, hidden)
        
        # Add CLS token
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls_tokens, x], dim=1)  # (B, 2, hidden)
        
        # Add positional embedding
        x = x + self.pos_embed
        
        # Apply transformer blocks
        for block in self.blocks:
            x = block(x)
        
        x = self.norm(x)
        
        # Use CLS token as representation
        latent = self.proj(x[:, 0])
        
        return latent


class DiTBlock(nn.Module):
    """
    Diffusion Transformer Block.
    Incorporates timestep conditioning via adaptive layer norm.
    """
    
    def __init__(self, dim: int, num_heads: int, mlp_ratio: int = 4,
                 dropout: float = 0.0):
        super().__init__()
        
        # Adaptive layer norm for timestep conditioning
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 6 * dim)  # 6 for: gamma1, beta1, gamma2, beta2, alpha1, alpha2
        )
        
        self.attn = Attention(dim, num_heads, dropout)
        self.mlp = MLP(dim, dim * mlp_ratio, dropout)
        
        # Initialize modulation to zero (important for stable training)
        nn.init.zeros_(self.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.adaLN_modulation[-1].bias)
    
    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, N, C) input tokens
            cond: (B, C) conditioning (timestep + pose encoding)
        """
        # Compute modulation parameters
        mod = self.adaLN_modulation(cond)  # (B, 6*C)
        gamma1, beta1, gamma2, beta2, alpha1, alpha2 = mod.chunk(6, dim=-1)
        
        # Self-attention with adaptive layer norm
        x_norm = self.norm1(x)
        x_norm = (1 + gamma1.unsqueeze(1)) * x_norm + beta1.unsqueeze(1)
        x = x + alpha1.unsqueeze(1) * self.attn(x_norm)
        
        # MLP with adaptive layer norm
        x_norm = self.norm2(x)
        x_norm = (1 + gamma2.unsqueeze(1)) * x_norm + beta2.unsqueeze(1)
        x = x + alpha2.unsqueeze(1) * self.mlp(x_norm)
        
        return x


class DiffusionTransformer(nn.Module):
    """
    Diffusion Transformer (DiT) for denoising joint angle trajectories.
    
    Input:
        - Noisy joint angles: (B, num_joints)
        - Timestep: (B,)
        - Pose conditioning: (B, latent_dim)
        
    Output:
        - Predicted noise: (B, num_joints)
    """
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.joint_dim = config.joint_dim
        self.hidden_dim = config.dit_hidden
        
        # Joint angle embedding
        self.joint_embed = nn.Linear(config.joint_dim, config.dit_hidden)
        
        # Timestep embedding
        self.time_embed = TimestepEmbedder(config.dit_hidden, config.time_embed_dim)
        
        # Pose conditioning projection
        self.pose_proj = nn.Linear(config.latent_dim, config.time_embed_dim)
        
        # Combined conditioning
        self.cond_proj = nn.Linear(config.time_embed_dim, config.dit_hidden)
        
        # Learnable token for conditioning
        self.cond_token = nn.Parameter(torch.zeros(1, 1, config.dit_hidden))
        nn.init.trunc_normal_(self.cond_token, std=0.02)
        
        # Positional embedding for joint tokens
        self.joint_pos_embed = nn.Parameter(
            torch.zeros(1, config.joint_dim, config.dit_hidden)
        )
        nn.init.trunc_normal_(self.joint_pos_embed, std=0.02)
        
        # DiT blocks
        self.blocks = nn.ModuleList([
            DiTBlock(
                dim=config.dit_hidden,
                num_heads=config.dit_heads,
                mlp_ratio=config.dit_mlp_ratio,
                dropout=config.dit_dropout
            )
            for _ in range(config.dit_layers)
        ])
        
        # Final layer norm
        self.final_norm = nn.LayerNorm(config.dit_hidden)
        
        # Output projection
        self.output_proj = nn.Linear(config.dit_hidden, config.joint_dim)
        
        # Initialize output to zero
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)
    
    def forward(self, noisy_joints: torch.Tensor, t: torch.Tensor, 
                pose_latent: torch.Tensor) -> torch.Tensor:
        """
        Args:
            noisy_joints: (B, num_joints) noisy joint angles
            t: (B,) diffusion timesteps
            pose_latent: (B, latent_dim) encoded target pose
            
        Returns:
            predicted_noise: (B, num_joints) predicted noise
        """
        B = noisy_joints.shape[0]
        
        # Embed joint angles as sequence
        x = self.joint_embed(noisy_joints)  # (B, hidden)
        x = x.unsqueeze(1).expand(-1, self.joint_dim, -1)  # (B, joints, hidden)
        
        # Add per-joint positional embedding (broadcast over batch)
        x = x + self.joint_pos_embed
        
        # Embed timestep
        t_emb = self.time_embed(t)  # (B, time_embed_dim)
        
        # Project pose conditioning
        pose_emb = self.pose_proj(pose_latent)  # (B, time_embed_dim)
        
        # Combine conditioning
        cond = self.cond_proj(t_emb + pose_emb)  # (B, hidden)
        
        # Add conditioning token
        cond_tokens = self.cond_token.expand(B, -1, -1) + cond.unsqueeze(1)
        x = torch.cat([cond_tokens, x], dim=1)  # (B, 1+joints, hidden)
        
        # Apply DiT blocks
        for block in self.blocks:
            x = block(x, cond)
        
        # Final norm and projection (only on joint tokens, not cond token)
        x = self.final_norm(x)
        x = x[:, 1:]  # Remove cond token
        
        # Aggregate and project to noise prediction
        x = x.mean(dim=1)  # (B, hidden)
        noise_pred = self.output_proj(x)  # (B, num_joints)
        
        return noise_pred

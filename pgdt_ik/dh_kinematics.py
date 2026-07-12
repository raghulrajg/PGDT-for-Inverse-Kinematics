"""
Differentiable Forward Kinematics using DH Parameters
Supports autograd for physics-guided training
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional
from .config import DHParameters


class DifferentiableFK(nn.Module):
    """
    Differentiable Forward Kinematics for serial manipulators.
    
    Uses standard DH convention:
    T_i = Rz(θ) * Tz(d) * Tx(a) * Rx(α)
    
    All operations are differentiable w.r.t. joint angles.
    """
    
    def __init__(self, dh_params: DHParameters, dtype=torch.float64):
        super().__init__()
        self.dtype = dtype
        
        # Register DH parameters as buffers (not learnable)
        self.register_buffer('a', dh_params.params[:, 0].to(dtype))
        self.register_buffer('alpha', dh_params.params[:, 1].to(dtype))
        self.register_buffer('d', dh_params.params[:, 2].to(dtype))
        self.register_buffer('theta_offset', dh_params.params[:, 3].to(dtype))
        
        # Joint limits
        self.register_buffer('joint_lower', dh_params.joint_limits[:, 0].to(dtype))
        self.register_buffer('joint_upper', dh_params.joint_limits[:, 1].to(dtype))
        
        self.num_joints = len(self.a)

    def _dh_transform(self, theta: torch.Tensor, a: torch.Tensor, 
                       d: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        """
        Compute 4x4 Standard DH transformation matrix.
        
        Args:
            theta: Joint angle (...,) - Batched
            a: Link length (scalar)
            d: Link offset (scalar)
            alpha: Link twist (scalar)
            
        Returns:
            T: 4x4 transformation matrix (..., 4, 4)
        """
        # BROADCAST ALL SCALARS to match the batched theta shape
        # This prevents shape mismatches in torch.stack
        a = torch.broadcast_to(a, theta.shape)
        d = torch.broadcast_to(d, theta.shape)
        alpha = torch.broadcast_to(alpha, theta.shape)
        
        ct = torch.cos(theta)
        st = torch.sin(theta)
        ca = torch.cos(alpha)
        sa = torch.sin(alpha)
        
        zeros = torch.zeros_like(theta)
        ones = torch.ones_like(theta)
        
        # Standard DH Transformation Matrix
        T = torch.stack([
            ct,             -st * ca,       st * sa,       a * ct,
            st,              ct * ca,      -ct * sa,       a * st,
            zeros,           sa,             ca,            d,
            zeros,           zeros,          zeros,         ones
        ], dim=-1).reshape(*theta.shape, 4, 4)
        
        return T    
  
    def forward_kinematics(self, q: torch.Tensor, 
                           return_intermediate: bool = False) -> torch.Tensor:
        """
        Compute forward kinematics.
        
        Args:
            q: Joint angles (..., num_joints)
            return_intermediate: If True, return all intermediate transforms
            
        Returns:
            T_ee: End-effector transformation matrix (..., 4, 4)
            or list of T_i if return_intermediate is True
        """
        q = q.to(self.dtype)
        theta = q + self.theta_offset
        
        transforms = []
        T = torch.eye(4, dtype=self.dtype, device=q.device)
        T = T.expand(*q.shape[:-1], 4, 4).contiguous()
        
        for i in range(self.num_joints):
            T_i = self._dh_transform(
                theta[..., i], 
                self.a[i], 
                self.d[i], 
                self.alpha[i]
            )
            T = torch.bmm(T.reshape(-1, 4, 4), T_i.reshape(-1, 4, 4))
            T = T.reshape(*q.shape[:-1], 4, 4)
            transforms.append(T.clone())
        
        if return_intermediate:
            return transforms
        return T
    
    def get_position(self, q: torch.Tensor) -> torch.Tensor:
        """Extract position from FK (..., 3)"""
        T = self.forward_kinematics(q)
        return T[..., :3, 3]
    
    def get_rotation_matrix(self, q: torch.Tensor) -> torch.Tensor:
        """Extract rotation matrix from FK (..., 3, 3)"""
        T = self.forward_kinematics(q)
        return T[..., :3, :3]
    
    def get_quaternion(self, q: torch.Tensor) -> torch.Tensor:
        """
        Extract quaternion (w, x, y, z) from rotation matrix.
        Uses Shepperd's method for numerical stability.
        """
        R = self.get_rotation_matrix(q)
        
        trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
        
        # Four cases based on trace
        q0 = torch.sqrt(torch.clamp(1 + trace, min=1e-10)) / 2
        q1 = (R[..., 2, 1] - R[..., 1, 2]) / (4 * q0 + 1e-10)
        q2 = (R[..., 0, 2] - R[..., 2, 0]) / (4 * q0 + 1e-10)
        q3 = (R[..., 1, 0] - R[..., 0, 1]) / (4 * q0 + 1e-10)
        
        # Handle cases where q0 is small
        mask = q0 < 0.1
        
        if mask.any():
            # Use alternative formulation
            S = torch.stack([
                R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2],
                -R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2],
                -R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2]
            ], dim=-1)
            
            S_max_idx = S.argmax(dim=-1)
            
            # Case 1: S[0] is max
            m1 = (S_max_idx == 0) & mask
            if m1.any():
                s1 = torch.sqrt(torch.clamp(S[m1, 0] + 1, min=1e-10)) / 2
                q0_alt = (R[m1, 2, 1] - R[m1, 1, 2]) / (4 * s1 + 1e-10)
                q1_alt = s1
                q2_alt = (R[m1, 0, 1] + R[m1, 1, 0]) / (4 * s1 + 1e-10)
                q3_alt = (R[m1, 0, 2] + R[m1, 2, 0]) / (4 * s1 + 1e-10)
                q0[m1], q1[m1], q2[m1], q3[m1] = q0_alt, q1_alt, q2_alt, q3_alt
            
            # Case 2: S[1] is max
            m2 = (S_max_idx == 1) & mask & ~m1
            if m2.any():
                s2 = torch.sqrt(torch.clamp(S[m2, 1] + 1, min=1e-10)) / 2
                q0_alt = (R[m2, 0, 2] - R[m2, 2, 0]) / (4 * s2 + 1e-10)
                q1_alt = (R[m2, 0, 1] + R[m2, 1, 0]) / (4 * s2 + 1e-10)
                q2_alt = s2
                q3_alt = (R[m2, 1, 2] + R[m2, 2, 1]) / (4 * s2 + 1e-10)
                q0[m2], q1[m2], q2[m2], q3[m2] = q0_alt, q1_alt, q2_alt, q3_alt
            
            # Case 3: S[2] is max
            m3 = mask & ~m1 & ~m2
            if m3.any():
                s3 = torch.sqrt(torch.clamp(S[m3, 2] + 1, min=1e-10)) / 2
                q0_alt = (R[m3, 1, 0] - R[m3, 0, 1]) / (4 * s3 + 1e-10)
                q1_alt = (R[m3, 0, 2] + R[m3, 2, 0]) / (4 * s3 + 1e-10)
                q2_alt = (R[m3, 1, 2] + R[m3, 2, 1]) / (4 * s3 + 1e-10)
                q3_alt = s3
                q0[m3], q1[m3], q2[m3], q3[m3] = q0_alt, q1_alt, q2_alt, q3_alt
        
        quat = torch.stack([q0, q1, q2, q3], dim=-1)
        
        # Normalize
        quat = quat / (quat.norm(dim=-1, keepdim=True) + 1e-10)
        
        # Ensure w is positive (canonical form)
        sign = torch.sign(quat[..., 0])
        sign = sign.masked_fill(sign == 0, 1)
        quat = quat * sign.unsqueeze(-1)
        
        return quat
    
    def get_pose(self, q: torch.Tensor) -> torch.Tensor:
        """Get full pose: position (3) + quaternion (4) = 7D"""
        pos = self.get_position(q)
        quat = self.get_quaternion(q)
        return torch.cat([pos, quat], dim=-1)
    
    def compute_jacobian(self, q: torch.Tensor) -> torch.Tensor:
        """
        Compute geometric Jacobian (6 x num_joints).
        
        Args:
            q: Joint angles (..., num_joints)
            
        Returns:
            J: Jacobian matrix (..., 6, num_joints)
        """
        q = q.to(self.dtype)
        theta = q + self.theta_offset
        
        batch_shape = q.shape[:-1]
        q_flat = q.reshape(-1, self.num_joints)
        
        # Get all intermediate transforms
        transforms = self.forward_kinematics(q_flat, return_intermediate=True)
        
        # Position of end-effector
        p_ee = transforms[-1][..., :3, 3]
        
        J_linear = []
        J_angular = []
        
        for i in range(self.num_joints):
            z_i = transforms[i][..., :3, 2]  # z-axis of frame i
            p_i = transforms[i][..., :3, 3]  # origin of frame i
            
            # Linear velocity: z_i x (p_ee - p_i)
            J_v = torch.cross(z_i, p_ee - p_i, dim=-1)
            J_linear.append(J_v)
            
            # Angular velocity: z_i
            J_angular.append(z_i)
        
        J_v = torch.stack(J_linear, dim=-1)  # (..., 3, num_joints)
        J_w = torch.stack(J_angular, dim=-1)  # (..., 3, num_joints)
        
        J = torch.cat([J_v, J_w], dim=-2)  # (..., 6, num_joints)
        
        return J.reshape(*batch_shape, 6, self.num_joints)
    
    def compute_manipulability(self, q: torch.Tensor) -> torch.Tensor:
        """
        Compute Yoshikawa's manipulability index.
        w = sqrt(det(J * J^T))
        """
        J = self.compute_jacobian(q)
        JJT = torch.bmm(J.reshape(-1, 6, self.num_joints), 
                        J.reshape(-1, 6, self.num_joints).transpose(-1, -2))
        
        # Compute determinant using SVD (more stable)
        try:
            _, S, _ = torch.linalg.svd(JJT)
            det = S.prod(dim=-1)
            manipulability = torch.sqrt(torch.clamp(det, min=0))
        except:
            # Fallback: use trace as proxy
            manipulability = torch.sqrt(torch.clamp(JJT.diagonal(dim1=-2, dim2=-1).sum(-1), min=0))
        
        return manipulability.reshape(q.shape[:-1])
    
    def compute_singularity_index(self, q: torch.Tensor) -> torch.Tensor:
        """
        Compute singularity index based on condition number.
        Lower values indicate near-singularity.
        """
        J = self.compute_jacobian(q)
        J_flat = J.reshape(-1, 6, self.num_joints)
        
        try:
            _, S, _ = torch.linalg.svd(J_flat)
            condition_number = S[..., 0] / (S[..., -1] + 1e-10)
            singularity_index = 1.0 / (1.0 + condition_number)
        except:
            singularity_index = torch.ones(q.shape[:-1], device=q.device, dtype=self.dtype)
        
        return singularity_index.reshape(q.shape[:-1])
    
    def check_joint_limits(self, q: torch.Tensor) -> torch.Tensor:
        """
        Check joint limit violations.
        Returns penalty (0 if within limits, positive if violated).
        """
        q = q.to(self.dtype)
        
        lower_violation = F.relu(self.joint_lower - q)
        upper_violation = F.relu(q - self.joint_upper)
        
        return (lower_violation.pow(2) + upper_violation.pow(2)).sum(dim=-1)
    
    def check_self_collision_simple(self, q: torch.Tensor, 
                                     margin: float = 0.05) -> torch.Tensor:
        """
        Simple self-collision check based on link distances.
        For production, use proper collision checking (FCL, etc.)
        """
        q = q.to(self.dtype)
        transforms = self.forward_kinematics(q, return_intermediate=True)
        
        collision_penalty = torch.zeros(q.shape[:-1], device=q.device, dtype=self.dtype)
        
        # Check distances between non-adjacent links
        positions = [T[..., :3, 3] for T in transforms]
        
        # Add base and end-effector
        base = torch.zeros_like(positions[0])
        positions = [base] + positions
        
        for i in range(len(positions)):
            for j in range(i + 2, len(positions)):
                dist = (positions[i] - positions[j]).norm(dim=-1)
                collision_penalty += F.relu(margin - dist).pow(2)
        
        return collision_penalty


class DifferentiableIK(nn.Module):
    """
    Differentiable IK using damped least squares (Levenberg-Marquardt).
    Used for generating ground truth and as analytical baseline.
    """
    
    def __init__(self, fk: DifferentiableFK, lambda_reg: float = 0.01, 
                 max_iter: int = 100, tol: float = 1e-6):
        super().__init__()
        self.fk = fk
        self.lambda_reg = lambda_reg
        self.max_iter = max_iter
        self.tol = tol
    
    def forward(self, target_pose: torch.Tensor, q_init: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Solve IK using damped least squares.
        
        Args:
            target_pose: Target pose (..., 7) - position + quaternion
            q_init: Initial joint configuration (..., num_joints)
            
        Returns:
            q: Solution joint angles (..., num_joints)
        """
        batch_shape = target_pose.shape[:-1]
        target_pose = target_pose.to(self.fk.dtype)
        
        if q_init is None:
            q = torch.zeros(*batch_shape, self.fk.num_joints, 
                           device=target_pose.device, dtype=self.fk.dtype)
        else:
            q = q_init.clone().to(self.fk.dtype)
        
        target_pos = target_pose[..., :3]
        target_quat = target_pose[..., 3:7]
        
        for _ in range(self.max_iter):
            current_pose = self.fk.get_pose(q)
            current_pos = current_pose[..., :3]
            current_quat = current_pose[..., 3:7]
            
            # Position error
            pos_error = target_pos - current_pos
            
            # Orientation error (using quaternion difference)
            quat_error = self._quaternion_error(target_quat, current_quat)
            
            # Stack errors
            error = torch.cat([pos_error, quat_error], dim=-1)  # (..., 6)
            
            # Check convergence
            if error.norm(dim=-1).max() < self.tol:
                break
            
            # Compute Jacobian
            J = self.fk.compute_jacobian(q)
            
            # Damped least squares: dq = J^T (J J^T + λ²I)^{-1} error
            JJT = torch.bmm(
                J.reshape(-1, 6, self.fk.num_joints),
                J.reshape(-1, 6, self.fk.num_joints).transpose(-1, -2)
            )
            
            I = torch.eye(6, device=JJT.device, dtype=JJT.dtype)
            I = I.unsqueeze(0).expand(JJT.shape[0], -1, -1)
            
            A = JJT + (self.lambda_reg ** 2) * I
            
            try:
                A_inv = torch.linalg.inv(A)
            except:
                A_inv = torch.linalg.pinv(A)
            
            dq = torch.bmm(
                J.reshape(-1, 6, self.fk.num_joints).transpose(-1, -2),
                torch.bmm(A_inv, error.reshape(-1, 6, 1))
            ).reshape(*batch_shape, self.fk.num_joints)
            
            q = q + dq
            
            # Clamp to joint limits
            q = torch.clamp(q, self.fk.joint_lower, self.fk.joint_upper)
        
        return q
    
    def _quaternion_error(self, q_target: torch.Tensor, q_current: torch.Tensor) -> torch.Tensor:
        """Compute orientation error as rotation vector."""
        # Quaternion difference
        q_diff = self._quat_multiply(q_target, self._quat_conjugate(q_current))
        
        # Convert to rotation vector
        angle = 2 * torch.atan2(
            q_diff[..., 1:].norm(dim=-1),
            torch.clamp(q_diff[..., 0], min=-1, max=1)
        )
        
        axis = q_diff[..., 1:] / (q_diff[..., 1:].norm(dim=-1, keepdim=True) + 1e-10)
        
        return angle.unsqueeze(-1) * axis
    
    def _quat_multiply(self, q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
        """Multiply two quaternions (w, x, y, z format)."""
        w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
        w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
        
        return torch.stack([
            w1*w2 - x1*x2 - y1*y2 - z1*z2,
            w1*x2 + x1*w2 + y1*z2 - z1*y2,
            w1*y2 - x1*z2 + y1*w2 + z1*x2,
            w1*z2 + x1*y2 - y1*x2 + z1*w2
        ], dim=-1)
    
    def _quat_conjugate(self, q: torch.Tensor) -> torch.Tensor:
        """Get quaternion conjugate."""
        return torch.cat([q[..., 0:1], -q[..., 1:]], dim=-1)

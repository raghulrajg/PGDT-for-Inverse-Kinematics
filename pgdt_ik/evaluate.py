"""
Evaluation and comparison of IK methods.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Any
from tqdm import tqdm
import json
import time
from dataclasses import dataclass

from .config import DHParameters, ModelConfig, MDNConfig
from .dh_kinematics import DifferentiableFK, DifferentiableIK
from .pgdt import PGDT
from .mdn_baseline import MixtureDensityNetwork, PhysicsInformedMDN
from .dataset import IKDataset


@dataclass
class EvaluationResult:
    """Container for evaluation results."""
    method: str
    position_error_mm: Dict[str, float] = None  # mean, median, p95, p99
    orientation_error_deg: Dict[str, float] = None
    success_rate_1mm: float = 0.0
    success_rate_5mm: float = 0.0
    success_rate_10mm: float = 0.0
    joint_limit_violations: float = 0.0
    collision_rate: float = 0.0
    manipulability_score: float = 0.0
    singularity_rate: float = 0.0
    inference_time_ms: float = 0.0
    num_parameters: int = 0
    model_size_mb: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            'method': self.method,
            'position_error_mm': self.position_error_mm,
            'orientation_error_deg': self.orientation_error_deg,
            'success_rate_1mm': self.success_rate_1mm,
            'success_rate_5mm': self.success_rate_5mm,
            'success_rate_10mm': self.success_rate_10mm,
            'joint_limit_violations': self.joint_limit_violations,
            'collision_rate': self.collision_rate,
            'manipulability_score': self.manipulability_score,
            'singularity_rate': self.singularity_rate,
            'inference_time_ms': self.inference_time_ms,
            'num_parameters': self.num_parameters,
            'model_size_mb': self.model_size_mb
        }


class IKEvaluator:
    """
    Evaluator for IK methods.
    """

    def __init__(self, dh_params: DHParameters, device: str = 'cuda'):
        self.dh_params = dh_params
        self.device = device
        self.fk = DifferentiableFK(dh_params).to(device)
        self.analytical_ik = DifferentiableIK(self.fk)

    def compute_metrics(self, q_pred: torch.Tensor, q_target: torch.Tensor,
                        target_pose: torch.Tensor) -> Dict[str, np.ndarray]:
        """
        Compute all metrics for a batch of predictions.
        """
        q_pred_fk = q_pred.to(self.fk.dtype)
        target_pose_fk = target_pose.to(self.fk.dtype)

        # FK of predicted joints
        pred_pose = self.fk.get_pose(q_pred_fk)

        # Position error (mm)
        pos_error = (pred_pose[..., :3] - target_pose_fk[..., :3]).norm(dim=-1).cpu().numpy() * 1000

        # Orientation error (degrees)
        quat_diff = pred_pose[..., 3:7] * target_pose_fk[..., 3:7]
        quat_diff = quat_diff.sum(dim=-1).abs()
        quat_error = torch.acos(torch.clamp(2 * quat_diff**2 - 1, -1, 1))
        orient_error = (quat_error * 180 / torch.pi).cpu().numpy()

        # Joint limit violations
        jlimit_violations = self.fk.check_joint_limits(q_pred_fk).cpu().numpy()
        jlimit_violations = (jlimit_violations > 0.01).astype(float)

        # Collision check
        collision = self.fk.check_self_collision_simple(q_pred_fk).cpu().numpy()
        collision = (collision > 0.001).astype(float)

        # Manipulability
        manipulability = self.fk.compute_manipulability(q_pred_fk).cpu().numpy()

        # Singularity (low manipulability)
        singularity = (manipulability < 0.01).astype(float)

        return {
            'position_error_mm': pos_error,
            'orientation_error_deg': orient_error,
            'joint_limit_violations': jlimit_violations,
            'collision_rate': collision,
            'manipulability_score': manipulability,
            'singularity_rate': singularity
        }

    def aggregate_metrics(self, all_metrics: List[Dict[str, np.ndarray]]) -> Dict[str, float]:
        """Aggregate metrics across batches."""
        # Concatenate all batches
        concatenated = {}
        for key in all_metrics[0]:
            concatenated[key] = np.concatenate([m[key] for m in all_metrics])

        result = {}

        # Position error
        pos = concatenated['position_error_mm']
        result['position_error_mm'] = {
            'mean': float(np.mean(pos)),
            'median': float(np.median(pos)),
            'std': float(np.std(pos)),
            'p95': float(np.percentile(pos, 95)),
            'p99': float(np.percentile(pos, 99)),
            'max': float(np.max(pos))
        }

        # Orientation error
        orient = concatenated['orientation_error_deg']
        result['orientation_error_deg'] = {
            'mean': float(np.mean(orient)),
            'median': float(np.median(orient)),
            'std': float(np.std(orient)),
            'p95': float(np.percentile(orient, 95)),
            'max': float(np.max(orient))
        }

        # Success rates
        result['success_rate_1mm'] = float(np.mean(pos < 1))
        result['success_rate_5mm'] = float(np.mean(pos < 5))
        result['success_rate_10mm'] = float(np.mean(pos < 10))

        # Other metrics
        result['joint_limit_violations'] = float(np.mean(concatenated['joint_limit_violations']))
        result['collision_rate'] = float(np.mean(concatenated['collision_rate']))
        result['manipulability_score'] = float(np.mean(concatenated['manipulability_score']))
        result['singularity_rate'] = float(np.mean(concatenated['singularity_rate']))

        return result

    def evaluate_analytical_ik(self, dataset: IKDataset,
                               num_samples: int = 10000) -> EvaluationResult:
        """Evaluate analytical IK (damped least squares)."""
        self.analytical_ik.eval()
        all_metrics = []

        times = []

        loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4)

        for i, batch in enumerate(tqdm(loader, desc="Evaluating Analytical IK", total=min(num_samples // 256, len(loader)))):
            if i * 256 >= num_samples:
                break

            pose = batch['pose'].to(self.device)
            q_target = batch['joint_angles'].to(self.device)

            # FIX: Initialize with random joint angles to avoid starting in a singularity at q=0
            q_init = (torch.rand(pose.shape[0], 6, device=self.device) - 0.5) * 4.0 

            # Time inference
            torch.cuda.synchronize()
            start = time.perf_counter()

            with torch.no_grad():
                q_pred = self.analytical_ik(pose, q_init)  # Pass q_init here

            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000 / pose.shape[0])

            # Compute metrics
            metrics = self.compute_metrics(q_pred, q_target, pose)
            all_metrics.append(metrics)

        agg_metrics = self.aggregate_metrics(all_metrics)

        return EvaluationResult(
            method='analytical_ik',
            position_error_mm=agg_metrics['position_error_mm'],
            orientation_error_deg=agg_metrics['orientation_error_deg'],
            success_rate_1mm=agg_metrics['success_rate_1mm'],
            success_rate_5mm=agg_metrics['success_rate_5mm'],
            success_rate_10mm=agg_metrics['success_rate_10mm'],
            joint_limit_violations=agg_metrics['joint_limit_violations'],
            collision_rate=agg_metrics['collision_rate'],
            manipulability_score=agg_metrics['manipulability_score'],
            singularity_rate=agg_metrics['singularity_rate'],
            inference_time_ms=float(np.mean(times))
        )

    def evaluate_mdn(self, model: MixtureDensityNetwork, dataset: IKDataset,
                     num_samples: int = 10000, num_candidates: int = 100) -> EvaluationResult:
        """Evaluate MDN baseline."""
        model.eval()
        all_metrics = []
        times = []

        loader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False, num_workers=4)

        for i, batch in enumerate(tqdm(loader, desc="Evaluating MDN", total=min(num_samples // 256, len(loader)))):
            if i * 256 >= num_samples:
                break

            pose = batch['pose'].to(self.device)
            q_target = batch['joint_angles'].to(self.device)

            torch.cuda.synchronize()
            start = time.perf_counter()

            with torch.no_grad():
                result = model.get_best_solution(pose, self.fk, pose, num_candidates)
                q_pred = result['best_solution']

            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000 / pose.shape[0])

            metrics = self.compute_metrics(q_pred, q_target, pose)
            all_metrics.append(metrics)

        agg_metrics = self.aggregate_metrics(all_metrics)
        num_params = sum(p.numel() for p in model.parameters())

        return EvaluationResult(
            method='mdn',
            position_error_mm=agg_metrics['position_error_mm'],
            orientation_error_deg=agg_metrics['orientation_error_deg'],
            success_rate_1mm=agg_metrics['success_rate_1mm'],
            success_rate_5mm=agg_metrics['success_rate_5mm'],
            success_rate_10mm=agg_metrics['success_rate_10mm'],
            joint_limit_violations=agg_metrics['joint_limit_violations'],
            collision_rate=agg_metrics['collision_rate'],
            manipulability_score=agg_metrics['manipulability_score'],
            singularity_rate=agg_metrics['singularity_rate'],
            inference_time_ms=float(np.mean(times)),
            num_parameters=num_params,
            model_size_mb=num_params * 4 / (1024 ** 2)
        )

    def evaluate_pgdt(self, model: PGDT, dataset: IKDataset,
                      num_samples: int = 10000,
                      num_candidates: int = 100) -> EvaluationResult:
        """Evaluate PGDT."""
        model.eval()
        all_metrics = []
        times = []

        loader = torch.utils.data.DataLoader(dataset, batch_size=64, shuffle=False, num_workers=4)

        for i, batch in enumerate(tqdm(loader, desc="Evaluating PGDT", total=min(num_samples // 64, len(loader)))):
            if i * 64 >= num_samples:
                break

            pose = batch['pose'].to(self.device)
            q_target = batch['joint_angles'].to(self.device)

            torch.cuda.synchronize()
            start = time.perf_counter()

            with torch.no_grad():
                result = model.solve(pose, num_candidates=num_candidates)
                q_pred = result['best_solution']

            torch.cuda.synchronize()
            times.append((time.perf_counter() - start) * 1000 / pose.shape[0])

            metrics = self.compute_metrics(q_pred, q_target, pose)
            all_metrics.append(metrics)

        agg_metrics = self.aggregate_metrics(all_metrics)

        return EvaluationResult(
            method='pgdt',
            position_error_mm=agg_metrics['position_error_mm'],
            orientation_error_deg=agg_metrics['orientation_error_deg'],
            success_rate_1mm=agg_metrics['success_rate_1mm'],
            success_rate_5mm=agg_metrics['success_rate_5mm'],
            success_rate_10mm=agg_metrics['success_rate_10mm'],
            joint_limit_violations=agg_metrics['joint_limit_violations'],
            collision_rate=agg_metrics['collision_rate'],
            manipulability_score=agg_metrics['manipulability_score'],
            singularity_rate=agg_metrics['singularity_rate'],
            inference_time_ms=float(np.mean(times)),
            num_parameters=model.get_num_parameters(),
            model_size_mb=model.get_model_size_mb()
        )


def run_evaluation(
    data_path: str,
    pgdt_checkpoint: str,
    mdn_checkpoint: Optional[str] = None,
    output_path: str = "evaluation_results.json",
    num_samples: int = 10000,
    device: str = 'cuda'
) -> Dict[str, Any]:
    """
    Run full evaluation comparison.
    """
    dh_params = DHParameters()
    #model_config = ModelConfig()
    #model_config = ModelConfig(dit_layers=24)
    mdn_config = MDNConfig()

    # Load test dataset
    test_dataset = IKDataset(data_path, split='test')

    # Create evaluator
    evaluator = IKEvaluator(dh_params, device)

    results = {}

    # 1. Analytical IK
    print("\n" + "="*50)
    print("Evaluating Analytical IK")
    print("="*50)
    results['analytical_ik'] = evaluator.evaluate_analytical_ik(test_dataset, num_samples).to_dict()
    print(f"  Position Error (mean): {results['analytical_ik']['position_error_mm']['mean']:.4f} mm")
    print(f"  Success Rate (1mm): {results['analytical_ik']['success_rate_1mm']*100:.2f}%")

    # 2. MDN (if checkpoint provided)
    if mdn_checkpoint:
        print("\n" + "="*50)
        print("Evaluating MDN Baseline")
        print("="*50)
        mdn = PhysicsInformedMDN(config=mdn_config, fk=DifferentiableFK(dh_params))
        checkpoint = torch.load(mdn_checkpoint, map_location=device, weights_only=False) # ADD weights_only=False
        state_dict = {k.replace('mdn.', ''): v for k, v in checkpoint['state_dict'].items()}

        mdn.load_state_dict(state_dict) # Changed from checkpoint['state_dict']
        mdn = mdn.to(device)

        results['mdn'] = evaluator.evaluate_mdn(mdn, test_dataset, num_samples).to_dict()
        print(f"  Position Error (mean): {results['mdn']['position_error_mm']['mean']:.4f} mm")
        print(f"  Success Rate (1mm): {results['mdn']['success_rate_1mm']*100:.2f}%")

    # 3. PGDT
    print("\n" + "="*50)
    print("Evaluating PGDT")
    print("="*50)
    
    # DYNAMIC LAYER DETECTION: Infer layers from checkpoint to prevent size mismatch
    checkpoint = torch.load(pgdt_checkpoint, map_location=device, weights_only=False)
    max_layer = -1
    for k in checkpoint.get('state_dict', checkpoint):
        if '.dit.blocks.' in k:
            try:
                layer_idx = int(k.split('.dit.blocks.')[1].split('.')[0])
                if layer_idx > max_layer:
                    max_layer = layer_idx
            except ValueError:
                pass
    dit_layers = max_layer + 1 if max_layer >= 0 else 24
    print(f"Detected {dit_layers} DiT layers in checkpoint.")
    
    pgdt = PGDT(dh_params, ModelConfig(dit_layers=dit_layers))
    
    # Handle Lightning checkpoint format
    if 'state_dict' in checkpoint:
        state_dict = {k.replace('pgdt.', '').replace('loss_fn.', ''): v 
                     for k, v in checkpoint['state_dict'].items() 
                     if k.startswith('pgdt.')}
    else:
        state_dict = checkpoint

    pgdt.load_state_dict(state_dict)
    pgdt = pgdt.to(device)

    results['pgdt'] = evaluator.evaluate_pgdt(pgdt, test_dataset, num_samples).to_dict()
    print(f"  Position Error (mean): {results['pgdt']['position_error_mm']['mean']:.4f} mm")
    print(f"  Success Rate (1mm): {results['pgdt']['success_rate_1mm']*100:.2f}%")

    # Save results
    with open(output_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {output_path}")

    return results


def print_comparison_table(results: Dict[str, Any]) -> None:
    """Print a formatted comparison table."""
    print("\n" + "="*100)
    print("IK METHOD COMPARISON")
    print("="*100)

    headers = ["Method", "Pos Err (mm)", "Orient Err (°)", "Success 1mm", "Success 5mm",
               "J-Lim Viol", "Collision", "Manip", "Time (ms)", "Params"]

    row_format = "{:<15} {:<12} {:<14} {:<12} {:<12} {:<10} {:<10} {:<8} {:<10} {:<10}"
    print(row_format.format(*headers))
    print("-"*100)

    for method, metrics in results.items():
        pos_err = f"{metrics['position_error_mm']['mean']:.3f}"
        orient_err = f"{metrics['orientation_error_deg']['mean']:.3f}"
        success_1mm = f"{metrics['success_rate_1mm']*100:.2f}%"
        success_5mm = f"{metrics['success_rate_5mm']*100:.2f}%"
        jlimit = f"{metrics['joint_limit_violations']*100:.2f}%"
        collision = f"{metrics['collision_rate']*100:.2f}%"
        manip = f"{metrics['manipulability_score']:.4f}"
        time_ms = f"{metrics['inference_time_ms']:.2f}"
        params = f"{metrics.get('num_parameters', 0)/1e6:.1f}M" if metrics.get('num_parameters', 0) > 0 else "N/A"

        print(row_format.format(method, pos_err, orient_err, success_1mm, success_5mm,
                               jlimit, collision, manip, time_ms, params))

    print("="*100)

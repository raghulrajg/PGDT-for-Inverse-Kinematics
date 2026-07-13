"""
End-to-end pipeline for PGDT project.
Runs: Dataset generation -> MDN training -> PGDT training -> Evaluation
"""

import argparse
import os
import torch
import yaml
from pathlib import Path

from pgdt_ik.config import DHParameters, ModelConfig, TrainingConfig, MDNConfig
from pgdt_ik.dh_kinematics import DifferentiableFK
from pgdt_ik.dataset import IKDatasetGenerator, IKDataModule
from pgdt_ik.train import train_mdn_baseline, train_pgdt
from pgdt_ik.evaluate import run_evaluation, print_comparison_table
from pgdt_ik.utils import set_seed, count_parameters
from pgdt_ik.pgdt import PGDT
torch.set_float32_matmul_precision('high')

def parse_args():
    parser = argparse.ArgumentParser(description='PGDT Training Pipeline')
    
    parser.add_argument('--mode', type=str, default='full',
                       choices=['generate', 'train_mdn', 'train_pgdt', 'evaluate', 'full'],
                       help='Pipeline mode')
    parser.add_argument('--data_dir', type=str, default='./data',
                       help='Directory for dataset')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints',
                       help='Directory for checkpoints')
    parser.add_argument('--num_samples', type=int, default=1000000,
                       help='Number of samples to generate (for testing)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    parser.add_argument('--batch_size', type=int, default=2048,
                       help='Batch size')
    parser.add_argument('--max_epochs', type=int, default=100,
                       help='Max epochs (reduced for testing)')
    parser.add_argument('--num_candidates', type=int, default=100,
                       help='Number of candidate solutions')
    
    return parser.parse_args()


def generate_dataset(args):
    """Step 1: Generate dataset."""
    print("\n" + "="*60)
    print("STEP 1: Generating Dataset")
    print("="*60)
    
    dh_params = DHParameters()
    generator = IKDatasetGenerator(dh_params, device=args.device)
    
    output_path = os.path.join(args.data_dir, 'ik_dataset.h5')
    
    print(f"Generating {args.num_samples:,} samples...")
    print(f"Output: {output_path}")
    
    generator.generate_dataset(
        num_samples=args.num_samples,
        output_path=output_path,
        batch_size=10000
    )
    
    print(f"Dataset saved to {output_path}")
    return output_path


def train_mdn(args, data_path):
    """Step 2: Train MDN baseline."""
    print("\n" + "="*60)
    print("STEP 2: Training MDN Baseline")
    print("="*60)
    
    dh_params = DHParameters()
    mdn_config = MDNConfig()
    
    # Adjust training config for faster iteration
    train_config = TrainingConfig(
        batch_size=args.batch_size,
        max_epochs=args.max_epochs // 2,
        num_workers=8
    )
    
    output_dir = os.path.join(args.checkpoint_dir, 'mdn')
    
    trainer = train_mdn_baseline(
        data_path=data_path,
        output_dir=output_dir,
        dh_params=dh_params,
        mdn_config=mdn_config,
        train_config=train_config
    )
    
    checkpoint_path = os.path.join(output_dir, 'last.ckpt')
    print(f"MDN checkpoint: {checkpoint_path}")
    return checkpoint_path


def train_pgdt_model(args, data_path):
    """Step 3: Train PGDT."""
    print("\n" + "="*60)
    print("STEP 3: Training PGDT")
    print("="*60)
    
    dh_params = DHParameters()
    model_config = ModelConfig(
        dit_layers=12,  # Reduced for faster training
        num_candidates=args.num_candidates
    )
    
    train_config = TrainingConfig(
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        num_workers=8
    )
    
    output_dir = os.path.join(args.checkpoint_dir, 'pgdt')
    
    # Print model info
    pgdt = PGDT(dh_params, model_config)
    print(f"PGDT Parameters: {count_parameters(pgdt):,}")
    print(f"PGDT Size: {pgdt.get_model_size_mb():.2f} MB")
    
    trainer = train_pgdt(
        data_path=data_path,
        output_dir=output_dir,
        dh_params=dh_params,
        model_config=model_config,
        train_config=train_config
    )
    
    checkpoint_path = os.path.join(output_dir, 'last.ckpt')
    print(f"PGDT checkpoint: {checkpoint_path}")
    return checkpoint_path


def evaluate_models(args, data_path, pgdt_checkpoint, mdn_checkpoint=None):
    """Step 4: Evaluate all models."""
    print("\n" + "="*60)
    print("STEP 4: Evaluation")
    print("="*60)
    
    output_path = os.path.join(args.checkpoint_dir, 'evaluation_results.json')
    
    results = run_evaluation(
        data_path=data_path,
        pgdt_checkpoint=pgdt_checkpoint,
        mdn_checkpoint=mdn_checkpoint,
        output_path=output_path,
        num_samples=10000,
        device=args.device
    )
    
    print_comparison_table(results)
    
    return results


def main():
    args = parse_args()
    set_seed(args.seed)
    
    # Create directories
    os.makedirs(args.data_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    data_path = os.path.join(args.data_dir, 'ik_dataset.h5')
    
    if args.mode == 'generate':
        generate_dataset(args)
    
    elif args.mode == 'train_mdn':
        if not os.path.exists(data_path):
            print("Dataset not found. Run with --mode generate first.")
            return
        train_mdn(args, data_path)
    
    elif args.mode == 'train_pgdt':
        if not os.path.exists(data_path):
            print("Dataset not found. Run with --mode generate first.")
            return
        train_pgdt_model(args, data_path)
    
    elif args.mode == 'evaluate':
        pgdt_ckpt = os.path.join(args.checkpoint_dir, 'pgdt', 'last.ckpt')
        mdn_ckpt = os.path.join(args.checkpoint_dir, 'mdn', 'last.ckpt')
        
        if not os.path.exists(pgdt_ckpt):
            print("PGDT checkpoint not found.")
            return
        
        mdn_ckpt = mdn_ckpt if os.path.exists(mdn_ckpt) else None
        evaluate_models(args, data_path, pgdt_ckpt, mdn_ckpt)
    
    elif args.mode == 'full':
        # Full pipeline
        if not os.path.exists(data_path):
            data_path = generate_dataset(args)
        
        mdn_ckpt = train_mdn(args, data_path)
        pgdt_ckpt = train_pgdt_model(args, data_path)
        evaluate_models(args, data_path, pgdt_ckpt, mdn_ckpt)
    
    print("\n" + "="*60)
    print("Pipeline Complete!")
    print("="*60)


if __name__ == '__main__':
    main()

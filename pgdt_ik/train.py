"""
PyTorch Lightning training script for PGDT.
"""

import torch
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint, 
    LearningRateMonitor,
    EarlyStopping,
    RichProgressBar
)
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from typing import Dict, Any, Optional
import os

from .config import (
    DHParameters, ModelConfig, TrainingConfig, MDNConfig, get_default_config
)
from .dh_kinematics import DifferentiableFK, DifferentiableIK
from .dataset import IKDataModule, IKDatasetGenerator
from .pgdt import PGDT, PGDTWithLoss
from .mdn_baseline import MixtureDensityNetwork, PhysicsInformedMDN
from .diffusion import NoiseScheduler


class PGDTLightning(pl.LightningModule):
    """
    PyTorch Lightning module for PGDT training.
    """
    
    def __init__(self, dh_params: DHParameters, model_config: ModelConfig,
                 train_config: TrainingConfig):
        super().__init__()
        
        self.save_hyperparameters(ignore=['dh_params'])
        self.model_config = model_config
        self.train_config = train_config
        
        # Create model
        self.pgdt = PGDT(dh_params, model_config)
        self.loss_fn = PGDTWithLoss(self.pgdt, train_config)
        
        # For validation metrics
        self.val_position_errors = []
        self.val_orientation_errors = []
    
    def forward(self, pose: torch.Tensor, q_target: torch.Tensor,
                t: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        return self.loss_fn(pose, q_target, t)
    
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        pose = batch['pose']
        q_target = batch['joint_angles']
        
        outputs = self(pose, q_target)
        
        # Log losses
        for key, value in outputs.items():
            if key.endswith('loss') or key == 'total':
                self.log(f'train/{key}', value, on_step=True, on_epoch=True,
                        prog_bar=(key == 'total'), sync_dist=True)
        
        return {'loss': outputs['total']}
    
    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        pose = batch['pose']
        q_target = batch['joint_angles']
        
        outputs = self(pose, q_target)
        
        # Compute additional metrics
        with torch.no_grad():
            x0_pred = outputs['x0_pred']
            fk = self.pgdt.fk
            
            # Position error
            pred_pose = fk.get_pose(x0_pred.to(fk.dtype))
            pos_error = (pred_pose[..., :3] - pose[..., :3].to(fk.dtype)).norm(dim=-1) * 1000  # mm
            
            # Orientation error
            quat_error = 1 - (pred_pose[..., 3:7] * pose[..., 3:7].to(fk.dtype)).sum(dim=-1).abs()
            orient_error = torch.acos(torch.clamp(2 * quat_error**2 - 1, -1, 1)) * 180 / torch.pi
            
            self.val_position_errors.extend(pos_error.cpu().numpy())
            self.val_orientation_errors.extend(orient_error.cpu().numpy())
        
        self.log('val/loss', outputs['total'], sync_dist=True)
        self.log('val/position_error_mm', pos_error.mean(), sync_dist=True)
        self.log('val/orientation_error_deg', orient_error.mean(), sync_dist=True)
        
        return {'val_loss': outputs['total']}
    
    def on_validation_epoch_end(self) -> None:
        # Log aggregate metrics
        if self.val_position_errors:
            import numpy as np
            pos_errors = np.array(self.val_position_errors)
            orient_errors = np.array(self.val_orientation_errors)
            
            self.log('val/position_error_p50', np.median(pos_errors), sync_dist=True)
            self.log('val/position_error_p95', np.percentile(pos_errors, 95), sync_dist=True)
            self.log('val/position_error_p99', np.percentile(pos_errors, 99), sync_dist=True)
            
            self.val_position_errors = []
            self.val_orientation_errors = []
    
    def configure_optimizers(self) -> Dict[str, Any]:
        # Optimizer
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.train_config.learning_rate,
            weight_decay=self.train_config.weight_decay,
            betas=self.train_config.betas
        )
        
        # Scheduler
        if self.train_config.scheduler == "cosine_annealing":
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max=self.train_config.max_epochs,
                eta_min=self.train_config.min_lr
            )
        elif self.train_config.scheduler == "one_cycle":
            scheduler = OneCycleLR(
                optimizer,
                max_lr=self.train_config.learning_rate * 10,
                epochs=self.train_config.max_epochs,
                steps_per_epoch=1000,  # Approximate
                pct_start=0.1
            )
        else:
            scheduler = None
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {
                'scheduler': scheduler,
                'interval': 'epoch' if self.train_config.scheduler == "cosine_annealing" else 'step',
                'frequency': 1
            }
        }


class MDNLightning(pl.LightningModule):
    """
    PyTorch Lightning module for MDN baseline training.
    """
    
    def __init__(self, dh_params: DHParameters, mdn_config: MDNConfig,
                 train_config: TrainingConfig, physics_informed: bool = True):
        super().__init__()
        
        self.save_hyperparameters(ignore=['dh_params'])
        self.mdn_config = mdn_config
        self.train_config = train_config
        self.physics_informed = physics_informed
        
        fk = DifferentiableFK(dh_params)
        
        if physics_informed:
            self.mdn = PhysicsInformedMDN(config=mdn_config, fk=fk)
        else:
            self.mdn = MixtureDensityNetwork(config=mdn_config)
    
    def forward(self, pose: torch.Tensor, q_target: torch.Tensor) -> Dict[str, torch.Tensor]:
        if self.physics_informed:
            return self.mdn.loss_with_physics(pose, q_target)
        else:
            return {'nll': self.mdn.loss(pose, q_target), 'total': self.mdn.loss(pose, q_target)}
    
    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        pose = batch['pose']
        q_target = batch['joint_angles']
        
        outputs = self(pose, q_target)
        
        for key, value in outputs.items():
            self.log(f'train/{key}', value, on_step=True, on_epoch=True,
                    prog_bar=(key == 'total'), sync_dist=True)
        
        return {'loss': outputs['total']}
    
    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict[str, torch.Tensor]:
        pose = batch['pose']
        q_target = batch['joint_angles']
        
        outputs = self(pose, q_target)
        self.log('val/loss', outputs['total'], sync_dist=True)
        
        return {'val_loss': outputs['total']}
    
    def configure_optimizers(self) -> Dict[str, Any]:
        optimizer = torch.optim.Adam(
            self.parameters(),
            lr=self.train_config.learning_rate * 2,  # MDN typically needs higher LR
            weight_decay=self.train_config.weight_decay
        )
        
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=self.train_config.max_epochs,
            eta_min=self.train_config.min_lr
        )
        
        return {
            'optimizer': optimizer,
            'lr_scheduler': {'scheduler': scheduler, 'interval': 'epoch'}
        }


def train_pgdt(
    data_path: str,
    output_dir: str = "./checkpoints/pgdt",
    dh_params: Optional[DHParameters] = None,
    model_config: Optional[ModelConfig] = None,
    train_config: Optional[TrainingConfig] = None,
    resume: Optional[str] = None,
    logger_name: str = "pgdt"
) -> pl.Trainer:
    """
    Train PGDT model.
    """
    # Get configurations
    if dh_params is None:
        dh_params, model_config, train_config, _, _ = get_default_config()
    if model_config is None:
        _, model_config, _, _, _ = get_default_config()
    if train_config is None:
        _, _, train_config, _, _ = get_default_config()
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Data module
    datamodule = IKDataModule(data_path, train_config)
    datamodule.setup()
    
    # Model
    model = PGDTLightning(dh_params, model_config, train_config)
    
    # Print model info
    num_params = model.pgdt.get_num_parameters()
    model_size = model.pgdt.get_model_size_mb()
    print(f"PGDT Model:")
    print(f"  Parameters: {num_params:,}")
    print(f"  Size: {model_size:.2f} MB")
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath=output_dir,
            filename='pgdt-{epoch:04d}-{val/loss:.4f}',
            monitor='val/loss',
            mode='min',
            save_top_k=train_config.save_top_k,
            save_last=True
        ),
        LearningRateMonitor(logging_interval='step'),
        RichProgressBar()
    ]
    
    # Logger
    logger = TensorBoardLogger(
        save_dir=output_dir,
        name=logger_name
    )
    
    # Trainer
    trainer = pl.Trainer(
        max_epochs=train_config.max_epochs,
        accelerator='gpu',
        devices=1,
        precision='16-mixed' if train_config.use_fp16 else 32,
        callbacks=callbacks,
        logger=logger,
        gradient_clip_val=train_config.gradient_clip_val,
        log_every_n_steps=10,
        check_val_every_n_epoch=5,
        accumulate_grad_batches=1,
    )
    
    # Train
    trainer.fit(model, datamodule=datamodule, ckpt_path=resume)
    
    return trainer


def train_mdn_baseline(
    data_path: str,
    output_dir: str = "./checkpoints/mdn",
    dh_params: Optional[DHParameters] = None,
    mdn_config: Optional[MDNConfig] = None,
    train_config: Optional[TrainingConfig] = None,
    physics_informed: bool = True,
    resume: Optional[str] = None
) -> pl.Trainer:
    """
    Train MDN baseline model.
    """
    if dh_params is None:
        dh_params, _, train_config, mdn_config, _ = get_default_config()
    if mdn_config is None:
        _, _, _, mdn_config, _ = get_default_config()
    if train_config is None:
        _, _, train_config, _, _ = get_default_config()
    
    os.makedirs(output_dir, exist_ok=True)
    
    datamodule = IKDataModule(data_path, train_config)
    datamodule.setup()
    
    model = MDNLightning(dh_params, mdn_config, train_config, physics_informed)
    
    callbacks = [
        ModelCheckpoint(
            dirpath=output_dir,
            filename=f"{'pi_' if physics_informed else ''}mdn-{{epoch:04d}}-{{val/loss:.4f}}",
            monitor='val/loss',
            mode='min',
            save_top_k=3,
            save_last=True
        ),
        LearningRateMonitor(logging_interval='step')
    ]
    
    logger = TensorBoardLogger(save_dir=output_dir, name="mdn")
    
    trainer = pl.Trainer(
        max_epochs=train_config.max_epochs // 2,  # MDN trains faster
        accelerator='gpu',
        devices=1,
        precision='16-mixed' if train_config.use_fp16 else 32,
        callbacks=callbacks,
        logger=logger,
        gradient_clip_val=train_config.gradient_clip_val,
        log_every_n_steps=10
    )
    
    trainer.fit(model, datamodule=datamodule, ckpt_path=resume)
    
    return trainer

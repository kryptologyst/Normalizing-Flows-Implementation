"""Training module for normalizing flows."""

import torch
import torch.nn as nn
import pytorch_lightning as pl
from typing import Any, Dict, Optional, Tuple
from torch import Tensor
import torchvision.utils as vutils
import matplotlib.pyplot as plt
import os

from ..models import NormalizingFlow
from ..data import CIFAR10DataModule


class FlowTrainer(pl.LightningModule):
    """PyTorch Lightning module for training normalizing flows."""

    def __init__(
        self,
        model: NormalizingFlow,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-5,
        optimizer: str = "adam",
        scheduler: str = "cosine",
        warmup_epochs: int = 10,
        min_lr: float = 1e-6,
        beta1: float = 0.9,
        beta2: float = 0.999,
        sample_every_n_epochs: int = 10,
        num_samples: int = 64,
        sample_grid_size: int = 8,
        sample_dir: str = "assets/samples",
    ):
        """Initialize flow trainer.
        
        Args:
            model: Normalizing flow model
            learning_rate: Learning rate
            weight_decay: Weight decay
            optimizer: Optimizer type
            scheduler: Scheduler type
            warmup_epochs: Number of warmup epochs
            min_lr: Minimum learning rate
            beta1: Beta1 for Adam
            beta2: Beta2 for Adam
            sample_every_n_epochs: Sample every N epochs
            num_samples: Number of samples to generate
            sample_grid_size: Grid size for samples
            sample_dir: Directory to save samples
        """
        super().__init__()
        self.model = model
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.warmup_epochs = warmup_epochs
        self.min_lr = min_lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.sample_every_n_epochs = sample_every_n_epochs
        self.num_samples = num_samples
        self.sample_grid_size = sample_grid_size
        self.sample_dir = sample_dir

        # Create sample directory
        os.makedirs(sample_dir, exist_ok=True)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass through the model.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (z, log_det_jacobian)
        """
        return self.model(x)

    def training_step(self, batch: Tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        """Training step.
        
        Args:
            batch: Batch of data
            batch_idx: Batch index
            
        Returns:
            Loss tensor
        """
        x, _ = batch
        x = x.view(x.shape[0], -1)  # Flatten to vector
        
        # Forward pass
        z, log_det_jacobian = self.forward(x)
        
        # Compute negative log likelihood
        log_prob_z = -0.5 * (z**2).sum(dim=-1) - 0.5 * z.shape[-1] * torch.log(2 * torch.pi)
        nll = -(log_prob_z + log_det_jacobian).mean()
        
        # Log metrics
        self.log("train_loss", nll, on_step=True, on_epoch=True, prog_bar=True)
        self.log("train_bpd", nll / (x.shape[-1] * torch.log(torch.tensor(2.0))), 
                on_step=True, on_epoch=True, prog_bar=True)
        
        return nll

    def validation_step(self, batch: Tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        """Validation step.
        
        Args:
            batch: Batch of data
            batch_idx: Batch index
            
        Returns:
            Loss tensor
        """
        x, _ = batch
        x = x.view(x.shape[0], -1)  # Flatten to vector
        
        # Forward pass
        z, log_det_jacobian = self.forward(x)
        
        # Compute negative log likelihood
        log_prob_z = -0.5 * (z**2).sum(dim=-1) - 0.5 * z.shape[-1] * torch.log(2 * torch.pi)
        nll = -(log_prob_z + log_det_jacobian).mean()
        
        # Log metrics
        self.log("val_loss", nll, on_step=False, on_epoch=True, prog_bar=True)
        self.log("val_bpd", nll / (x.shape[-1] * torch.log(torch.tensor(2.0))), 
                on_step=False, on_epoch=True, prog_bar=True)
        
        return nll

    def test_step(self, batch: Tuple[Tensor, Tensor], batch_idx: int) -> Tensor:
        """Test step.
        
        Args:
            batch: Batch of data
            batch_idx: Batch index
            
        Returns:
            Loss tensor
        """
        x, _ = batch
        x = x.view(x.shape[0], -1)  # Flatten to vector
        
        # Forward pass
        z, log_det_jacobian = self.forward(x)
        
        # Compute negative log likelihood
        log_prob_z = -0.5 * (z**2).sum(dim=-1) - 0.5 * z.shape[-1] * torch.log(2 * torch.pi)
        nll = -(log_prob_z + log_det_jacobian).mean()
        
        # Log metrics
        self.log("test_loss", nll, on_step=False, on_epoch=True, prog_bar=True)
        self.log("test_bpd", nll / (x.shape[-1] * torch.log(torch.tensor(2.0))), 
                on_step=False, on_epoch=True, prog_bar=True)
        
        return nll

    def on_validation_epoch_end(self):
        """Called at the end of validation epoch."""
        if self.current_epoch % self.sample_every_n_epochs == 0:
            self._generate_samples()

    def _generate_samples(self):
        """Generate and save samples."""
        self.model.eval()
        with torch.no_grad():
            # Generate samples
            samples = self.model.sample(self.num_samples, self.device)
            
            # Reshape to image format (assuming CIFAR-10: 3x32x32)
            samples = samples.view(self.num_samples, 3, 32, 32)
            
            # Denormalize (assuming normalization to [-1, 1])
            samples = (samples + 1) / 2
            samples = torch.clamp(samples, 0, 1)
            
            # Create grid
            grid = vutils.make_grid(samples, nrow=self.sample_grid_size, normalize=True)
            
            # Save grid
            sample_path = os.path.join(self.sample_dir, f"samples_epoch_{self.current_epoch:04d}.png")
            vutils.save_image(grid, sample_path)
            
            # Log to tensorboard
            self.logger.experiment.add_image(
                "generated_samples", grid, self.current_epoch
            )
        
        self.model.train()

    def configure_optimizers(self) -> Dict[str, Any]:
        """Configure optimizers and schedulers.
        
        Returns:
            Dictionary with optimizer and scheduler configuration
        """
        # Optimizer
        if self.optimizer == "adam":
            optimizer = torch.optim.Adam(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                betas=(self.beta1, self.beta2),
            )
        elif self.optimizer == "adamw":
            optimizer = torch.optim.AdamW(
                self.parameters(),
                lr=self.learning_rate,
                weight_decay=self.weight_decay,
                betas=(self.beta1, self.beta2),
            )
        else:
            raise ValueError(f"Unknown optimizer: {self.optimizer}")

        # Scheduler
        if self.scheduler == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=self.trainer.max_epochs, eta_min=self.min_lr
            )
        elif self.scheduler == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(
                optimizer, step_size=30, gamma=0.1
            )
        elif self.scheduler == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                optimizer, mode="min", factor=0.5, patience=10
            )
        else:
            raise ValueError(f"Unknown scheduler: {self.scheduler}")

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss" if self.scheduler == "plateau" else None,
            },
        }

#!/usr/bin/env python3
"""Training script for normalizing flows."""

import argparse
import os
import sys
from pathlib import Path

import torch
import pytorch_lightning as pl
from pytorch_lightning.loggers import TensorBoardLogger, WandbLogger
from pytorch_lightning.callbacks import ModelCheckpoint, EarlyStopping, LearningRateMonitor
from omegaconf import OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from normalizing_flows import (
    RealNVP,
    Glow,
    CIFAR10DataModule,
    FlowTrainer,
    set_seed,
    get_device,
    create_directories,
)


def main():
    """Main training function."""
    parser = argparse.ArgumentParser(description="Train normalizing flow model")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--model", type=str, default="realnvp", choices=["realnvp", "glow"], help="Model type")
    parser.add_argument("--data", type=str, default="cifar10", help="Dataset")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate")
    parser.add_argument("--device", type=str, default="auto", help="Device")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
    parser.add_argument("--name", type=str, default=None, help="Experiment name")
    parser.add_argument("--log_dir", type=str, default="logs", help="Log directory")
    parser.add_argument("--checkpoint_dir", type=str, default="assets/checkpoints", help="Checkpoint directory")
    
    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)

    # Get device
    device = get_device(args.device)
    print(f"Using device: {device}")

    # Load config
    config = OmegaConf.load(args.config)
    
    # Override config with command line arguments
    if args.epochs != 100:
        config.training.max_epochs = args.epochs
    if args.batch_size != 64:
        config.data.batch_size = args.batch_size
    if args.lr != 1e-3:
        config.training.learning_rate = args.lr
    if args.name:
        config.experiment_name = args.name

    # Create directories
    create_directories([args.log_dir, args.checkpoint_dir, "assets/samples"])

    # Setup data
    data_module = CIFAR10DataModule(
        data_dir=config.data_dir,
        batch_size=config.data.batch_size,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        persistent_workers=config.data.persistent_workers,
        image_size=config.data.image_size,
        normalize=config.data.normalize,
        normalize_mean=tuple(config.data.normalize_mean),
        normalize_std=tuple(config.data.normalize_std),
        use_augmentation=config.data.use_augmentation,
        augmentation_prob=config.data.augmentation_prob,
        augmentation_types=config.data.augmentation_types,
        train_split=config.data.train_split,
        val_split=config.data.val_split,
        test_split=config.data.test_split,
        download=config.data.download,
    )

    # Setup model
    if args.model == "realnvp":
        model = RealNVP(
            input_dim=config.model.input_dim,
            hidden_dim=config.model.hidden_dim,
            num_layers=config.model.num_layers,
            num_blocks_per_layer=config.model.num_blocks_per_layer,
            mask_type=config.model.mask_type,
            use_batch_norm=config.model.use_batch_norm,
            activation=config.model.activation,
            init_scale=config.model.init_scale,
            init_bias=config.model.init_bias,
        )
    elif args.model == "glow":
        model = Glow(
            input_dim=config.model.input_dim,
            hidden_dim=config.model.hidden_dim,
            num_scales=config.model.num_scales,
            num_steps_per_scale=config.model.num_steps_per_scale,
            num_channels=config.model.num_channels,
            activation=config.model.activation,
        )
    else:
        raise ValueError(f"Unknown model: {args.model}")

    print(f"Model: {args.model}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Setup trainer
    trainer_module = FlowTrainer(
        model=model,
        learning_rate=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
        optimizer=config.training.optimizer,
        scheduler=config.training.scheduler,
        warmup_epochs=config.training.warmup_epochs,
        min_lr=config.training.min_lr,
        beta1=config.training.beta1,
        beta2=config.training.beta2,
        sample_every_n_epochs=config.save_every_n_epochs,
        num_samples=64,
        sample_grid_size=8,
        sample_dir="assets/samples",
    )

    # Setup logger
    if config.logger == "tensorboard":
        logger = TensorBoardLogger(
            save_dir=args.log_dir,
            name=config.experiment_name,
            version=None,
        )
    elif config.logger == "wandb":
        logger = WandbLogger(
            project="normalizing-flows",
            name=config.experiment_name,
            save_dir=args.log_dir,
        )
    else:
        logger = None

    # Setup callbacks
    callbacks = [
        ModelCheckpoint(
            dirpath=args.checkpoint_dir,
            filename=f"{config.experiment_name}-{{epoch:02d}}-{{val_loss:.4f}}",
            monitor=config.training.monitor,
            mode=config.training.mode,
            save_top_k=config.training.save_top_k,
            save_last=config.training.save_last,
        ),
        EarlyStopping(
            monitor=config.training.early_stopping_monitor,
            mode=config.training.early_stopping_mode,
            patience=config.training.early_stopping_patience,
        ),
        LearningRateMonitor(logging_interval="epoch"),
    ]

    # Setup trainer
    trainer = pl.Trainer(
        max_epochs=config.training.max_epochs,
        accelerator="auto",
        devices="auto",
        precision=config.training.precision,
        gradient_clip_val=config.training.gradient_clip_val,
        accumulate_grad_batches=config.training.accumulate_grad_batches,
        logger=logger,
        callbacks=callbacks,
        deterministic=config.deterministic,
        benchmark=config.benchmark,
        log_every_n_steps=config.log_every_n_steps,
    )

    # Resume from checkpoint if specified
    if args.resume:
        trainer.fit(trainer_module, data_module, ckpt_path=args.resume)
    else:
        trainer.fit(trainer_module, data_module)

    # Test
    trainer.test(trainer_module, data_module)

    print("Training completed!")


if __name__ == "__main__":
    main()

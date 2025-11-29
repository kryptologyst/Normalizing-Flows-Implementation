#!/usr/bin/env python3
"""Evaluation script for normalizing flows."""

import argparse
import os
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from normalizing_flows import (
    RealNVP,
    Glow,
    CIFAR10DataModule,
    FlowEvaluator,
    ModelLeaderboard,
    set_seed,
    get_device,
)


def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate normalizing flow model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path")
    parser.add_argument("--model", type=str, default="realnvp", choices=["realnvp", "glow"], help="Model type")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Config file path")
    parser.add_argument("--data", type=str, default="cifar10", help="Dataset")
    parser.add_argument("--num_samples", type=int, default=10000, help="Number of samples for evaluation")
    parser.add_argument("--batch_size", type=int, default=64, help="Batch size")
    parser.add_argument("--metrics", nargs="+", default=["fid", "is", "bits_per_dim"], 
                       choices=["fid", "is", "bits_per_dim", "lpips"], help="Metrics to compute")
    parser.add_argument("--device", type=str, default="auto", help="Device")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--output_file", type=str, default="evaluation_results.txt", help="Output file")
    
    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)

    # Get device
    device = get_device(args.device)
    print(f"Using device: {device}")

    # Load config
    config = OmegaConf.load(args.config)

    # Setup data
    data_module = CIFAR10DataModule(
        data_dir=config.data_dir,
        batch_size=args.batch_size,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        persistent_workers=config.data.persistent_workers,
        image_size=config.data.image_size,
        normalize=config.data.normalize,
        normalize_mean=tuple(config.data.normalize_mean),
        normalize_std=tuple(config.data.normalize_std),
        use_augmentation=False,  # No augmentation for evaluation
        train_split=config.data.train_split,
        val_split=config.data.val_split,
        test_split=config.data.test_split,
        download=config.data.download,
    )

    # Setup data
    data_module.prepare_data()
    data_module.setup("test")

    # Load model
    if args.model == "realnvp":
        model = RealNVP(input_dim=config.model.input_dim)
    elif args.model == "glow":
        model = Glow(input_dim=config.model.input_dim, num_channels=config.model.num_channels)
    else:
        raise ValueError(f"Unknown model: {args.model}")

    # Load checkpoint
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()

    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")
    print(f"Model: {args.model}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    # Setup evaluator
    evaluator = FlowEvaluator(
        device=device,
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        feature_extractor="inception_v3",
        lpips_net="alex",
    )

    # Evaluate model
    print(f"Evaluating model on {args.num_samples} samples...")
    print(f"Metrics: {args.metrics}")
    
    results = evaluator.evaluate_model(
        model=model,
        dataloader=data_module.test_dataloader(),
        metrics=args.metrics,
    )

    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    
    for metric, value in results.items():
        print(f"{metric.upper():<15}: {value:.4f}")
    
    print("="*50)

    # Save results
    with open(args.output_file, "w") as f:
        f.write("Evaluation Results\n")
        f.write("="*50 + "\n")
        f.write(f"Model: {args.model}\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Epoch: {checkpoint['epoch']}\n")
        f.write(f"Number of samples: {args.num_samples}\n")
        f.write(f"Metrics: {args.metrics}\n")
        f.write("-"*50 + "\n")
        
        for metric, value in results.items():
            f.write(f"{metric.upper():<15}: {value:.4f}\n")
        
        f.write("="*50 + "\n")

    print(f"Results saved to {args.output_file}")

    # Add to leaderboard
    leaderboard = ModelLeaderboard()
    model_name = f"{args.model}_epoch_{checkpoint['epoch']}"
    leaderboard.add_model(model_name, results)
    leaderboard.print_leaderboard("fid")

    print("Evaluation completed!")


if __name__ == "__main__":
    main()

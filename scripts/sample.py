#!/usr/bin/env python3
"""Sampling script for normalizing flows."""

import argparse
import os
import sys
from pathlib import Path

import torch
import torchvision.utils as vutils
import matplotlib.pyplot as plt
from omegaconf import OmegaConf

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from normalizing_flows import (
    RealNVP,
    Glow,
    set_seed,
    get_device,
    load_checkpoint,
)


def main():
    """Main sampling function."""
    parser = argparse.ArgumentParser(description="Sample from normalizing flow model")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path")
    parser.add_argument("--model", type=str, default="realnvp", choices=["realnvp", "glow"], help="Model type")
    parser.add_argument("--num_samples", type=int, default=64, help="Number of samples")
    parser.add_argument("--batch_size", type=int, default=16, help="Batch size")
    parser.add_argument("--output_dir", type=str, default="assets/samples", help="Output directory")
    parser.add_argument("--grid_size", type=int, default=8, help="Grid size for visualization")
    parser.add_argument("--device", type=str, default="auto", help="Device")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--interpolate", action="store_true", help="Generate interpolation")
    parser.add_argument("--interpolate_steps", type=int, default=10, help="Interpolation steps")
    
    args = parser.parse_args()

    # Set seed
    set_seed(args.seed)

    # Get device
    device = get_device(args.device)
    print(f"Using device: {device}")

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    if args.model == "realnvp":
        model = RealNVP(input_dim=3072)  # CIFAR-10: 32x32x3
    elif args.model == "glow":
        model = Glow(input_dim=3072, num_channels=3)  # CIFAR-10: 32x32x3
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

    # Generate samples
    print(f"Generating {args.num_samples} samples...")
    
    with torch.no_grad():
        samples = []
        for i in range(0, args.num_samples, args.batch_size):
            batch_size = min(args.batch_size, args.num_samples - len(samples))
            batch_samples = model.sample(batch_size, device)
            
            # Reshape to image format (CIFAR-10: 3x32x32)
            batch_samples = batch_samples.view(batch_size, 3, 32, 32)
            
            # Denormalize (assuming normalization to [-1, 1])
            batch_samples = (batch_samples + 1) / 2
            batch_samples = torch.clamp(batch_samples, 0, 1)
            
            samples.append(batch_samples)

        samples = torch.cat(samples, dim=0)

    # Save individual samples
    for i, sample in enumerate(samples):
        sample_path = os.path.join(args.output_dir, f"sample_{i:04d}.png")
        vutils.save_image(sample, sample_path)

    # Create and save grid
    grid = vutils.make_grid(samples, nrow=args.grid_size, normalize=True)
    grid_path = os.path.join(args.output_dir, f"samples_grid_{args.num_samples}.png")
    vutils.save_image(grid, grid_path)
    
    print(f"Saved samples to {args.output_dir}")
    print(f"Grid saved to {grid_path}")

    # Generate interpolation if requested
    if args.interpolate:
        print("Generating interpolation...")
        
        # Sample two random latent vectors
        z1 = torch.randn(1, model.input_dim, device=device)
        z2 = torch.randn(1, model.input_dim, device=device)
        
        # Interpolate
        interpolated_samples = []
        for alpha in torch.linspace(0, 1, args.interpolate_steps):
            z_interp = (1 - alpha) * z1 + alpha * z2
            sample, _ = model.inverse(z_interp)
            sample = sample.view(1, 3, 32, 32)
            sample = (sample + 1) / 2
            sample = torch.clamp(sample, 0, 1)
            interpolated_samples.append(sample)
        
        interpolated_samples = torch.cat(interpolated_samples, dim=0)
        
        # Save interpolation
        interp_grid = vutils.make_grid(interpolated_samples, nrow=args.interpolate_steps, normalize=True)
        interp_path = os.path.join(args.output_dir, f"interpolation_{args.interpolate_steps}.png")
        vutils.save_image(interp_grid, interp_path)
        
        print(f"Interpolation saved to {interp_path}")

    print("Sampling completed!")


if __name__ == "__main__":
    main()

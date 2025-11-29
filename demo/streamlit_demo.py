#!/usr/bin/env python3
"""Streamlit demo for normalizing flows."""

import streamlit as st
import torch
import numpy as np
import matplotlib.pyplot as plt
import torchvision.utils as vutils
from pathlib import Path
import sys
import os

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from normalizing_flows import (
    RealNVP,
    Glow,
    set_seed,
    get_device,
)


def load_model(model_type: str, checkpoint_path: str, device: torch.device):
    """Load model from checkpoint."""
    if model_type == "RealNVP":
        model = RealNVP(input_dim=3072)  # CIFAR-10: 32x32x3
    elif model_type == "Glow":
        model = Glow(input_dim=3072, num_channels=3)  # CIFAR-10: 32x32x3
    else:
        raise ValueError(f"Unknown model: {model_type}")
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model, checkpoint


def generate_samples(model, num_samples: int, device: torch.device):
    """Generate samples from model."""
    with torch.no_grad():
        samples = model.sample(num_samples, device)
        
        # Reshape to image format (CIFAR-10: 3x32x32)
        samples = samples.view(num_samples, 3, 32, 32)
        
        # Denormalize (assuming normalization to [-1, 1])
        samples = (samples + 1) / 2
        samples = torch.clamp(samples, 0, 1)
        
        return samples


def interpolate_samples(model, z1: torch.Tensor, z2: torch.Tensor, num_steps: int, device: torch.device):
    """Interpolate between two latent vectors."""
    with torch.no_grad():
        interpolated_samples = []
        for alpha in torch.linspace(0, 1, num_steps):
            z_interp = (1 - alpha) * z1 + alpha * z2
            sample, _ = model.inverse(z_interp)
            sample = sample.view(1, 3, 32, 32)
            sample = (sample + 1) / 2
            sample = torch.clamp(sample, 0, 1)
            interpolated_samples.append(sample)
        
        return torch.cat(interpolated_samples, dim=0)


def main():
    """Main Streamlit app."""
    st.set_page_config(
        page_title="Normalizing Flows Demo",
        page_icon="🌊",
        layout="wide",
    )
    
    st.title("🌊 Normalizing Flows Demo")
    st.markdown("Generate and explore samples from trained normalizing flow models")
    
    # Sidebar
    st.sidebar.header("Model Configuration")
    
    # Model selection
    model_type = st.sidebar.selectbox(
        "Model Type",
        ["RealNVP", "Glow"],
        help="Choose the normalizing flow model architecture"
    )
    
    # Checkpoint selection
    checkpoint_dir = "assets/checkpoints"
    if os.path.exists(checkpoint_dir):
        checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.ckpt')]
        if checkpoint_files:
            checkpoint_file = st.sidebar.selectbox(
                "Checkpoint",
                checkpoint_files,
                help="Select a trained model checkpoint"
            )
            checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
        else:
            st.sidebar.error("No checkpoints found. Please train a model first.")
            st.stop()
    else:
        st.sidebar.error("Checkpoint directory not found. Please train a model first.")
        st.stop()
    
    # Device selection
    device_option = st.sidebar.selectbox(
        "Device",
        ["auto", "cpu", "cuda", "mps"],
        help="Select the device to run inference on"
    )
    
    # Load model
    try:
        device = get_device(device_option)
        model, checkpoint = load_model(model_type, checkpoint_path, device)
        
        st.sidebar.success(f"Model loaded successfully!")
        st.sidebar.info(f"Device: {device}")
        st.sidebar.info(f"Epoch: {checkpoint['epoch']}")
        st.sidebar.info(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
        
    except Exception as e:
        st.sidebar.error(f"Error loading model: {str(e)}")
        st.stop()
    
    # Main content
    tab1, tab2, tab3 = st.tabs(["🎲 Generate Samples", "🔄 Interpolation", "📊 Model Info"])
    
    with tab1:
        st.header("Generate Samples")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            num_samples = st.slider(
                "Number of samples",
                min_value=1,
                max_value=64,
                value=16,
                help="Number of samples to generate"
            )
            
            grid_size = st.slider(
                "Grid size",
                min_value=2,
                max_value=8,
                value=4,
                help="Number of samples per row in the grid"
            )
            
            seed = st.number_input(
                "Random seed",
                min_value=0,
                max_value=1000000,
                value=42,
                help="Random seed for reproducible generation"
            )
            
            if st.button("Generate Samples", type="primary"):
                set_seed(seed)
                samples = generate_samples(model, num_samples, device)
                
                # Create grid
                grid = vutils.make_grid(samples, nrow=grid_size, normalize=True)
                
                # Convert to numpy for display
                grid_np = grid.permute(1, 2, 0).cpu().numpy()
                
                st.image(grid_np, caption=f"Generated {num_samples} samples", use_column_width=True)
                
                # Download button
                import io
                from PIL import Image
                
                # Convert tensor to PIL Image
                grid_pil = transforms.ToPILImage()(grid)
                
                # Save to bytes
                img_buffer = io.BytesIO()
                grid_pil.save(img_buffer, format='PNG')
                img_buffer.seek(0)
                
                st.download_button(
                    label="Download Grid",
                    data=img_buffer.getvalue(),
                    file_name=f"samples_{model_type}_{num_samples}.png",
                    mime="image/png"
                )
        
        with col2:
            st.info("""
            **Instructions:**
            1. Adjust the number of samples and grid size
            2. Set a random seed for reproducible results
            3. Click 'Generate Samples' to create new images
            4. Download the generated grid as PNG
            """)
    
    with tab2:
        st.header("Latent Space Interpolation")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            num_steps = st.slider(
                "Interpolation steps",
                min_value=5,
                max_value=20,
                value=10,
                help="Number of interpolation steps"
            )
            
            seed1 = st.number_input(
                "Seed 1",
                min_value=0,
                max_value=1000000,
                value=42,
                help="Random seed for first latent vector"
            )
            
            seed2 = st.number_input(
                "Seed 2",
                min_value=0,
                max_value=1000000,
                value=123,
                help="Random seed for second latent vector"
            )
            
            if st.button("Generate Interpolation", type="primary"):
                set_seed(seed1)
                z1 = torch.randn(1, model.input_dim, device=device)
                
                set_seed(seed2)
                z2 = torch.randn(1, model.input_dim, device=device)
                
                interpolated_samples = interpolate_samples(model, z1, z2, num_steps, device)
                
                # Create grid
                interp_grid = vutils.make_grid(interpolated_samples, nrow=num_steps, normalize=True)
                
                # Convert to numpy for display
                interp_grid_np = interp_grid.permute(1, 2, 0).cpu().numpy()
                
                st.image(interp_grid_np, caption=f"Interpolation with {num_steps} steps", use_column_width=True)
                
                # Download button
                import io
                from PIL import Image
                
                # Convert tensor to PIL Image
                interp_pil = transforms.ToPILImage()(interp_grid)
                
                # Save to bytes
                img_buffer = io.BytesIO()
                interp_pil.save(img_buffer, format='PNG')
                img_buffer.seek(0)
                
                st.download_button(
                    label="Download Interpolation",
                    data=img_buffer.getvalue(),
                    file_name=f"interpolation_{model_type}_{num_steps}.png",
                    mime="image/png"
                )
        
        with col2:
            st.info("""
            **Interpolation:**
            This shows how the model interpolates between two random points in latent space.
            Each step represents a linear interpolation between the two latent vectors.
            
            **Tips:**
            - Try different seed combinations for interesting interpolations
            - More steps create smoother transitions
            - The interpolation shows the learned manifold structure
            """)
    
    with tab3:
        st.header("Model Information")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Model Details")
            st.write(f"**Type:** {model_type}")
            st.write(f"**Epoch:** {checkpoint['epoch']}")
            st.write(f"**Device:** {device}")
            st.write(f"**Parameters:** {sum(p.numel() for p in model.parameters()):,}")
            
            if 'loss' in checkpoint:
                st.write(f"**Training Loss:** {checkpoint['loss']:.4f}")
        
        with col2:
            st.subheader("Architecture")
            if model_type == "RealNVP":
                st.write("""
                **RealNVP (Real-valued Non-Volume Preserving):**
                - Uses coupling layers with checkerboard/channel masking
                - Computes scale and shift transformations
                - Invertible transformations with tractable Jacobian
                """)
            elif model_type == "Glow":
                st.write("""
                **Glow:**
                - Uses ActNorm, invertible 1x1 convolutions, and affine coupling
                - Multi-scale architecture with squeeze operations
                - State-of-the-art image generation quality
                """)
        
        st.subheader("About Normalizing Flows")
        st.write("""
        Normalizing flows are a class of generative models that learn invertible transformations 
        between a simple base distribution (e.g., Gaussian) and a complex data distribution.
        
        **Key advantages:**
        - Exact likelihood computation
        - Efficient sampling
        - Invertible transformations
        - No mode collapse (unlike GANs)
        
        **Applications:**
        - Image generation
        - Density estimation
        - Data augmentation
        - Anomaly detection
        """)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Gradio demo for normalizing flows."""

import gradio as gr
import torch
import numpy as np
import torchvision.utils as vutils
from pathlib import Path
import sys
import os
from PIL import Image
import io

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


def generate_samples(model, num_samples: int, device: torch.device, seed: int = 42):
    """Generate samples from model."""
    set_seed(seed)
    
    with torch.no_grad():
        samples = model.sample(num_samples, device)
        
        # Reshape to image format (CIFAR-10: 3x32x32)
        samples = samples.view(num_samples, 3, 32, 32)
        
        # Denormalize (assuming normalization to [-1, 1])
        samples = (samples + 1) / 2
        samples = torch.clamp(samples, 0, 1)
        
        return samples


def interpolate_samples(model, seed1: int, seed2: int, num_steps: int, device: torch.device):
    """Interpolate between two latent vectors."""
    set_seed(seed1)
    z1 = torch.randn(1, model.input_dim, device=device)
    
    set_seed(seed2)
    z2 = torch.randn(1, model.input_dim, device=device)
    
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


def tensor_to_pil(tensor):
    """Convert tensor to PIL Image."""
    # Convert to numpy and transpose
    if tensor.dim() == 4:  # Batch of images
        tensor = tensor[0]  # Take first image
    
    # Convert to PIL
    tensor = tensor.cpu()
    if tensor.dim() == 3:
        tensor = tensor.permute(1, 2, 0)
    
    # Convert to numpy and scale to 0-255
    img_np = tensor.numpy()
    img_np = (img_np * 255).astype(np.uint8)
    
    return Image.fromarray(img_np)


def create_gradio_interface():
    """Create Gradio interface."""
    
    # Check if checkpoints exist
    checkpoint_dir = "assets/checkpoints"
    if not os.path.exists(checkpoint_dir):
        return gr.Interface(
            fn=None,
            inputs=[],
            outputs=gr.Textbox("No checkpoints found. Please train a model first."),
            title="Normalizing Flows Demo",
            description="Generate and explore samples from trained normalizing flow models"
        )
    
    checkpoint_files = [f for f in os.listdir(checkpoint_dir) if f.endswith('.ckpt')]
    if not checkpoint_files:
        return gr.Interface(
            fn=None,
            inputs=[],
            outputs=gr.Textbox("No checkpoints found. Please train a model first."),
            title="Normalizing Flows Demo",
            description="Generate and explore samples from trained normalizing flow models"
        )
    
    def generate_samples_fn(model_type, checkpoint_file, num_samples, seed):
        """Generate samples function for Gradio."""
        try:
            device = get_device("auto")
            checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
            model, checkpoint = load_model(model_type, checkpoint_path, device)
            
            samples = generate_samples(model, num_samples, device, seed)
            
            # Create grid
            grid = vutils.make_grid(samples, nrow=int(np.sqrt(num_samples)), normalize=True)
            
            # Convert to PIL Image
            pil_image = tensor_to_pil(grid)
            
            return pil_image, f"Generated {num_samples} samples from {model_type} (Epoch {checkpoint['epoch']})"
            
        except Exception as e:
            return None, f"Error: {str(e)}"
    
    def interpolate_fn(model_type, checkpoint_file, seed1, seed2, num_steps):
        """Interpolation function for Gradio."""
        try:
            device = get_device("auto")
            checkpoint_path = os.path.join(checkpoint_dir, checkpoint_file)
            model, checkpoint = load_model(model_type, checkpoint_path, device)
            
            interpolated_samples = interpolate_samples(model, seed1, seed2, num_steps, device)
            
            # Create grid
            grid = vutils.make_grid(interpolated_samples, nrow=num_steps, normalize=True)
            
            # Convert to PIL Image
            pil_image = tensor_to_pil(grid)
            
            return pil_image, f"Interpolation with {num_steps} steps from {model_type} (Epoch {checkpoint['epoch']})"
            
        except Exception as e:
            return None, f"Error: {str(e)}"
    
    # Create tabs
    with gr.Blocks(title="Normalizing Flows Demo") as demo:
        gr.Markdown("# 🌊 Normalizing Flows Demo")
        gr.Markdown("Generate and explore samples from trained normalizing flow models")
        
        with gr.Tabs():
            with gr.TabItem("Generate Samples"):
                with gr.Row():
                    with gr.Column():
                        model_type = gr.Dropdown(
                            choices=["RealNVP", "Glow"],
                            value="RealNVP",
                            label="Model Type",
                            info="Choose the normalizing flow model architecture"
                        )
                        checkpoint_file = gr.Dropdown(
                            choices=checkpoint_files,
                            value=checkpoint_files[0],
                            label="Checkpoint",
                            info="Select a trained model checkpoint"
                        )
                        num_samples = gr.Slider(
                            minimum=1,
                            maximum=64,
                            value=16,
                            step=1,
                            label="Number of Samples",
                            info="Number of samples to generate"
                        )
                        seed = gr.Number(
                            value=42,
                            label="Random Seed",
                            info="Random seed for reproducible generation"
                        )
                        generate_btn = gr.Button("Generate Samples", variant="primary")
                    
                    with gr.Column():
                        output_image = gr.Image(label="Generated Samples")
                        output_text = gr.Textbox(label="Status")
                
                generate_btn.click(
                    fn=generate_samples_fn,
                    inputs=[model_type, checkpoint_file, num_samples, seed],
                    outputs=[output_image, output_text]
                )
            
            with gr.TabItem("Interpolation"):
                with gr.Row():
                    with gr.Column():
                        model_type_interp = gr.Dropdown(
                            choices=["RealNVP", "Glow"],
                            value="RealNVP",
                            label="Model Type"
                        )
                        checkpoint_file_interp = gr.Dropdown(
                            choices=checkpoint_files,
                            value=checkpoint_files[0],
                            label="Checkpoint"
                        )
                        seed1 = gr.Number(
                            value=42,
                            label="Seed 1",
                            info="Random seed for first latent vector"
                        )
                        seed2 = gr.Number(
                            value=123,
                            label="Seed 2",
                            info="Random seed for second latent vector"
                        )
                        num_steps = gr.Slider(
                            minimum=5,
                            maximum=20,
                            value=10,
                            step=1,
                            label="Interpolation Steps",
                            info="Number of interpolation steps"
                        )
                        interpolate_btn = gr.Button("Generate Interpolation", variant="primary")
                    
                    with gr.Column():
                        interp_image = gr.Image(label="Interpolation")
                        interp_text = gr.Textbox(label="Status")
                
                interpolate_btn.click(
                    fn=interpolate_fn,
                    inputs=[model_type_interp, checkpoint_file_interp, seed1, seed2, num_steps],
                    outputs=[interp_image, interp_text]
                )
            
            with gr.TabItem("About"):
                gr.Markdown("""
                ## About Normalizing Flows
                
                Normalizing flows are a class of generative models that learn invertible transformations 
                between a simple base distribution (e.g., Gaussian) and a complex data distribution.
                
                ### Key Advantages:
                - **Exact likelihood computation**: Unlike GANs, flows provide exact log-likelihood
                - **Efficient sampling**: Direct sampling from the learned distribution
                - **Invertible transformations**: Can go from data to latent space and back
                - **No mode collapse**: Unlike GANs, flows don't suffer from mode collapse
                
                ### Model Architectures:
                - **RealNVP**: Uses coupling layers with checkerboard/channel masking
                - **Glow**: Uses ActNorm, invertible 1x1 convolutions, and affine coupling
                
                ### Applications:
                - Image generation
                - Density estimation
                - Data augmentation
                - Anomaly detection
                """)
    
    return demo


if __name__ == "__main__":
    demo = create_gradio_interface()
    demo.launch(share=True)

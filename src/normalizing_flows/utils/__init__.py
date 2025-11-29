"""Utility functions for normalizing flows."""

import torch
import random
import numpy as np
import os
from typing import Optional, Union, Dict, Any
import yaml
from omegaconf import OmegaConf


def set_seed(seed: int):
    """Set random seed for reproducibility.
    
    Args:
        seed: Random seed
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(device: str = "auto") -> torch.device:
    """Get appropriate device.
    
    Args:
        device: Device specification ("auto", "cpu", "cuda", "mps")
        
    Returns:
        PyTorch device
    """
    if device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    else:
        return torch.device(device)


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def save_config(config: Dict[str, Any], config_path: str):
    """Save configuration to YAML file.
    
    Args:
        config: Configuration dictionary
        config_path: Path to save configuration
    """
    os.makedirs(os.path.dirname(config_path), exist_ok=True)
    with open(config_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)


def create_directories(paths: list):
    """Create directories if they don't exist.
    
    Args:
        paths: List of directory paths
    """
    for path in paths:
        os.makedirs(path, exist_ok=True)


def count_parameters(model: torch.nn.Module) -> int:
    """Count number of trainable parameters in model.
    
    Args:
        model: PyTorch model
        
    Returns:
        Number of trainable parameters
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_model_size(model: torch.nn.Module) -> str:
    """Get human-readable model size.
    
    Args:
        model: PyTorch model
        
    Returns:
        Model size string
    """
    num_params = count_parameters(model)
    
    if num_params < 1e3:
        return f"{num_params} parameters"
    elif num_params < 1e6:
        return f"{num_params/1e3:.1f}K parameters"
    elif num_params < 1e9:
        return f"{num_params/1e6:.1f}M parameters"
    else:
        return f"{num_params/1e9:.1f}B parameters"


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
    loss: float,
    checkpoint_path: str,
    **kwargs
):
    """Save model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        epoch: Current epoch
        loss: Current loss
        checkpoint_path: Path to save checkpoint
        **kwargs: Additional data to save
    """
    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
    
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        **kwargs
    }
    
    torch.save(checkpoint, checkpoint_path)


def load_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    checkpoint_path: str,
    device: torch.device
) -> Dict[str, Any]:
    """Load model checkpoint.
    
    Args:
        model: PyTorch model
        optimizer: Optimizer
        checkpoint_path: Path to checkpoint
        device: Device to load checkpoint on
        
    Returns:
        Checkpoint data
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    return checkpoint


def interpolate_latent(
    model: torch.nn.Module,
    z1: torch.Tensor,
    z2: torch.Tensor,
    num_steps: int = 10
) -> torch.Tensor:
    """Interpolate between two latent vectors.
    
    Args:
        model: Normalizing flow model
        z1: First latent vector
        z2: Second latent vector
        num_steps: Number of interpolation steps
        
    Returns:
        Interpolated samples
    """
    model.eval()
    
    # Create interpolation weights
    alpha = torch.linspace(0, 1, num_steps, device=z1.device)
    
    # Interpolate latent vectors
    interpolated_z = []
    for a in alpha:
        z_interp = (1 - a) * z1 + a * z2
        interpolated_z.append(z_interp)
    
    interpolated_z = torch.stack(interpolated_z)
    
    # Generate samples
    with torch.no_grad():
        samples, _ = model.inverse(interpolated_z)
    
    return samples


def compute_gradient_norm(model: torch.nn.Module) -> float:
    """Compute gradient norm of model parameters.
    
    Args:
        model: PyTorch model
        
    Returns:
        Gradient norm
    """
    total_norm = 0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** (1. / 2)


def clip_gradients(model: torch.nn.Module, max_norm: float = 1.0):
    """Clip gradients to prevent exploding gradients.
    
    Args:
        model: PyTorch model
        max_norm: Maximum gradient norm
    """
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)

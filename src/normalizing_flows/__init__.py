"""Normalizing flows implementation for generative modeling."""

from .models import (
    NormalizingFlow,
    FlowLayer,
    RealNVP,
    CouplingLayer,
    Glow,
    GlowStep,
    ActNorm,
    Invertible1x1Conv,
    AffineCoupling,
)
from .data import CIFAR10DataModule
from .training import FlowTrainer
from .evaluation import FlowEvaluator, ModelLeaderboard
from .utils import (
    set_seed,
    get_device,
    load_config,
    save_config,
    create_directories,
    count_parameters,
    get_model_size,
    save_checkpoint,
    load_checkpoint,
    interpolate_latent,
    compute_gradient_norm,
    clip_gradients,
)

__version__ = "0.1.0"

__all__ = [
    # Models
    "NormalizingFlow",
    "FlowLayer",
    "RealNVP",
    "CouplingLayer",
    "Glow",
    "GlowStep",
    "ActNorm",
    "Invertible1x1Conv",
    "AffineCoupling",
    # Data
    "CIFAR10DataModule",
    # Training
    "FlowTrainer",
    # Evaluation
    "FlowEvaluator",
    "ModelLeaderboard",
    # Utils
    "set_seed",
    "get_device",
    "load_config",
    "save_config",
    "create_directories",
    "count_parameters",
    "get_model_size",
    "save_checkpoint",
    "load_checkpoint",
    "interpolate_latent",
    "compute_gradient_norm",
    "clip_gradients",
]

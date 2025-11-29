"""Glow normalizing flow implementation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional
from torch import Tensor

from .base import NormalizingFlow, FlowLayer


class ActNorm(FlowLayer):
    """Activation normalization layer."""

    def __init__(self, num_features: int):
        """Initialize ActNorm layer.
        
        Args:
            num_features: Number of features
        """
        super().__init__()
        self.num_features = num_features
        self.scale = nn.Parameter(torch.ones(num_features))
        self.bias = nn.Parameter(torch.zeros(num_features))
        self.initialized = False

    def _initialize(self, x: Tensor):
        """Initialize parameters based on first batch.
        
        Args:
            x: Input tensor
        """
        with torch.no_grad():
            mean = x.mean(dim=0)
            std = x.std(dim=0)
            self.bias.data = -mean
            self.scale.data = 1.0 / (std + 1e-6)
            self.initialized = True

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass through ActNorm.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (output, log_det_jacobian)
        """
        if not self.initialized:
            self._initialize(x)
        
        z = x * self.scale + self.bias
        log_det_jacobian = self.scale.abs().log().sum()
        return z, log_det_jacobian

    def inverse(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """Inverse pass through ActNorm.
        
        Args:
            z: Input tensor
            
        Returns:
            Tuple of (output, log_det_jacobian)
        """
        x = (z - self.bias) / self.scale
        log_det_jacobian = -self.scale.abs().log().sum()
        return x, log_det_jacobian


class Invertible1x1Conv(FlowLayer):
    """Invertible 1x1 convolution layer."""

    def __init__(self, num_channels: int):
        """Initialize invertible 1x1 convolution.
        
        Args:
            num_channels: Number of channels
        """
        super().__init__()
        self.num_channels = num_channels
        
        # Initialize with random orthogonal matrix
        w = torch.randn(num_channels, num_channels)
        q, r = torch.qr(w)
        w = q @ torch.diag(torch.sign(torch.diag(r)))
        self.weight = nn.Parameter(w)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass through invertible 1x1 conv.
        
        Args:
            x: Input tensor of shape (batch, channels, height, width)
            
        Returns:
            Tuple of (output, log_det_jacobian)
        """
        batch_size, channels, height, width = x.shape
        x_flat = x.view(batch_size, channels, -1)
        
        # Apply convolution
        z_flat = torch.matmul(self.weight, x_flat)
        z = z_flat.view(batch_size, channels, height, width)
        
        # Compute log determinant
        log_det_jacobian = height * width * torch.logdet(self.weight)
        
        return z, log_det_jacobian

    def inverse(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """Inverse pass through invertible 1x1 conv.
        
        Args:
            z: Input tensor of shape (batch, channels, height, width)
            
        Returns:
            Tuple of (output, log_det_jacobian)
        """
        batch_size, channels, height, width = z.shape
        z_flat = z.view(batch_size, channels, -1)
        
        # Apply inverse convolution
        x_flat = torch.matmul(self.weight.inverse(), z_flat)
        x = x_flat.view(batch_size, channels, height, width)
        
        # Compute log determinant
        log_det_jacobian = -height * width * torch.logdet(self.weight)
        
        return x, log_det_jacobian


class AffineCoupling(FlowLayer):
    """Affine coupling layer for Glow."""

    def __init__(
        self,
        in_channels: int,
        hidden_channels: int,
        num_blocks: int = 2,
        activation: str = "relu",
    ):
        """Initialize affine coupling layer.
        
        Args:
            in_channels: Number of input channels
            hidden_channels: Number of hidden channels
            num_blocks: Number of blocks in the neural network
            activation: Activation function
        """
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_blocks = num_blocks

        # Neural network for computing log_s and t
        layers = []
        current_channels = in_channels // 2
        
        for i in range(num_blocks):
            layers.append(nn.Conv2d(current_channels, hidden_channels, 3, padding=1))
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "gelu":
                layers.append(nn.GELU())
            elif activation == "swish":
                layers.append(nn.SiLU())
            else:
                raise ValueError(f"Unknown activation: {activation}")
            
            current_channels = hidden_channels

        # Output layer
        layers.append(nn.Conv2d(hidden_channels, in_channels, 3, padding=1))
        self.network = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass through affine coupling.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (output, log_det_jacobian)
        """
        x_a, x_b = x.chunk(2, dim=1)
        
        # Compute log_s and t
        log_s_t = self.network(x_a)
        log_s, t = log_s_t.chunk(2, dim=1)
        
        # Apply transformation
        s = torch.exp(log_s)
        z_b = x_b * s + t
        z = torch.cat([x_a, z_b], dim=1)
        
        # Compute log determinant
        log_det_jacobian = log_s.sum(dim=[1, 2, 3])
        
        return z, log_det_jacobian

    def inverse(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """Inverse pass through affine coupling.
        
        Args:
            z: Input tensor
            
        Returns:
            Tuple of (output, log_det_jacobian)
        """
        z_a, z_b = z.chunk(2, dim=1)
        
        # Compute log_s and t
        log_s_t = self.network(z_a)
        log_s, t = log_s_t.chunk(2, dim=1)
        
        # Apply inverse transformation
        s = torch.exp(log_s)
        x_b = (z_b - t) / s
        x = torch.cat([z_a, x_b], dim=1)
        
        # Compute log determinant
        log_det_jacobian = -log_s.sum(dim=[1, 2, 3])
        
        return x, log_det_jacobian


class GlowStep(nn.Module):
    """Single step in Glow model."""

    def __init__(
        self,
        num_channels: int,
        hidden_channels: int,
        num_blocks: int = 2,
        activation: str = "relu",
    ):
        """Initialize Glow step.
        
        Args:
            num_channels: Number of channels
            hidden_channels: Number of hidden channels
            num_blocks: Number of blocks in coupling layer
            activation: Activation function
        """
        super().__init__()
        self.actnorm = ActNorm(num_channels)
        self.inv_conv = Invertible1x1Conv(num_channels)
        self.coupling = AffineCoupling(
            num_channels, hidden_channels, num_blocks, activation
        )

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass through Glow step.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (output, log_det_jacobian)
        """
        log_det_jacobian = 0
        
        # ActNorm
        x, log_det = self.actnorm(x)
        log_det_jacobian += log_det
        
        # Invertible 1x1 conv
        x, log_det = self.inv_conv(x)
        log_det_jacobian += log_det
        
        # Affine coupling
        x, log_det = self.coupling(x)
        log_det_jacobian += log_det
        
        return x, log_det_jacobian

    def inverse(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """Inverse pass through Glow step.
        
        Args:
            z: Input tensor
            
        Returns:
            Tuple of (output, log_det_jacobian)
        """
        log_det_jacobian = 0
        
        # Affine coupling (inverse)
        z, log_det = self.coupling.inverse(z)
        log_det_jacobian += log_det
        
        # Invertible 1x1 conv (inverse)
        z, log_det = self.inv_conv.inverse(z)
        log_det_jacobian += log_det
        
        # ActNorm (inverse)
        z, log_det = self.actnorm.inverse(z)
        log_det_jacobian += log_det
        
        return z, log_det_jacobian


class Glow(NormalizingFlow):
    """Glow normalizing flow model."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        num_scales: int = 3,
        num_steps_per_scale: int = 4,
        num_channels: int = 3,
        activation: str = "relu",
    ):
        """Initialize Glow model.
        
        Args:
            input_dim: Input dimension (total pixels)
            hidden_dim: Hidden dimension for neural networks
            num_scales: Number of scales
            num_steps_per_scale: Number of steps per scale
            num_channels: Number of channels
            activation: Activation function
        """
        super().__init__(input_dim)
        self.hidden_dim = hidden_dim
        self.num_scales = num_scales
        self.num_steps_per_scale = num_steps_per_scale
        self.num_channels = num_channels
        self.activation = activation

        # Compute image dimensions
        self.image_size = int((input_dim // num_channels) ** 0.5)
        assert self.image_size * self.image_size * num_channels == input_dim

        # Create flow steps
        self.steps = nn.ModuleList()
        current_channels = num_channels
        
        for scale in range(num_scales):
            for step in range(num_steps_per_scale):
                self.steps.append(GlowStep(
                    current_channels, hidden_dim, activation=activation
                ))
            
            # Squeeze operation (increase channels, decrease spatial dimensions)
            if scale < num_scales - 1:
                current_channels *= 4

    def _squeeze(self, x: Tensor) -> Tensor:
        """Squeeze operation to increase channels.
        
        Args:
            x: Input tensor
            
        Returns:
            Squeezed tensor
        """
        batch_size, channels, height, width = x.shape
        x = x.view(batch_size, channels, height // 2, 2, width // 2, 2)
        x = x.permute(0, 1, 3, 5, 2, 4).contiguous()
        x = x.view(batch_size, channels * 4, height // 2, width // 2)
        return x

    def _unsqueeze(self, x: Tensor) -> Tensor:
        """Unsqueeze operation to decrease channels.
        
        Args:
            x: Input tensor
            
        Returns:
            Unsqueezed tensor
        """
        batch_size, channels, height, width = x.shape
        x = x.view(batch_size, channels // 4, 2, 2, height, width)
        x = x.permute(0, 1, 4, 2, 5, 3).contiguous()
        x = x.view(batch_size, channels // 4, height * 2, width * 2)
        return x

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass through Glow.
        
        Args:
            x: Input tensor of shape (batch, channels, height, width)
            
        Returns:
            Tuple of (z, log_det_jacobian)
        """
        # Reshape to image format
        batch_size = x.shape[0]
        x = x.view(batch_size, self.num_channels, self.image_size, self.image_size)
        
        log_det_jacobian = 0
        z = x
        
        step_idx = 0
        for scale in range(self.num_scales):
            for step in range(self.num_steps_per_scale):
                z, log_det = self.steps[step_idx](z)
                log_det_jacobian += log_det
                step_idx += 1
            
            # Squeeze operation
            if scale < self.num_scales - 1:
                z = self._squeeze(z)
        
        # Flatten to vector
        z = z.view(batch_size, -1)
        
        return z, log_det_jacobian

    def inverse(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """Inverse pass through Glow.
        
        Args:
            z: Latent tensor
            
        Returns:
            Tuple of (x, log_det_jacobian)
        """
        batch_size = z.shape[0]
        
        # Reshape to image format
        current_channels = self.num_channels
        current_size = self.image_size
        
        for scale in range(self.num_scales - 1):
            current_channels *= 4
            current_size //= 2
        
        z = z.view(batch_size, current_channels, current_size, current_size)
        
        log_det_jacobian = 0
        x = z
        
        step_idx = len(self.steps) - 1
        for scale in reversed(range(self.num_scales)):
            # Unsqueeze operation
            if scale < self.num_scales - 1:
                x = self._unsqueeze(x)
            
            for step in reversed(range(self.num_steps_per_scale)):
                x, log_det = self.steps[step_idx].inverse(x)
                log_det_jacobian += log_det
                step_idx -= 1
        
        # Reshape to vector
        x = x.view(batch_size, -1)
        
        return x, log_det_jacobian

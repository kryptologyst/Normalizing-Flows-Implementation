"""RealNVP (Real-valued Non-Volume Preserving) normalizing flow implementation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, List, Optional
from torch import Tensor

from .base import NormalizingFlow, FlowLayer


class CouplingLayer(FlowLayer):
    """Coupling layer for RealNVP."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int,
        mask: Tensor,
        num_blocks: int = 2,
        use_batch_norm: bool = True,
        activation: str = "relu",
    ):
        """Initialize coupling layer.
        
        Args:
            input_dim: Input dimension
            hidden_dim: Hidden dimension for neural network
            mask: Binary mask for coupling
            num_blocks: Number of blocks in the neural network
            use_batch_norm: Whether to use batch normalization
            activation: Activation function
        """
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.mask = mask
        self.num_blocks = num_blocks
        self.use_batch_norm = use_batch_norm
        self.activation = activation

        # Neural network for computing scale and shift
        layers = []
        current_dim = input_dim
        
        for i in range(num_blocks):
            layers.append(nn.Linear(current_dim, hidden_dim))
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            if activation == "relu":
                layers.append(nn.ReLU())
            elif activation == "gelu":
                layers.append(nn.GELU())
            elif activation == "swish":
                layers.append(nn.SiLU())
            else:
                raise ValueError(f"Unknown activation: {activation}")
            
            current_dim = hidden_dim

        # Output layers for scale and shift
        layers.append(nn.Linear(hidden_dim, input_dim))
        self.network = nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass through coupling layer.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (output, log_det_jacobian)
        """
        masked_x = x * self.mask
        log_s_t = self.network(masked_x)
        log_s, t = log_s_t.chunk(2, dim=-1)
        
        # Apply transformation
        s = torch.exp(log_s)
        z = masked_x + (1 - self.mask) * (x * s + t)
        
        # Compute log determinant of Jacobian
        log_det_jacobian = ((1 - self.mask) * log_s).sum(dim=-1)
        
        return z, log_det_jacobian

    def inverse(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """Inverse pass through coupling layer.
        
        Args:
            z: Input tensor
            
        Returns:
            Tuple of (output, log_det_jacobian)
        """
        masked_z = z * self.mask
        log_s_t = self.network(masked_z)
        log_s, t = log_s_t.chunk(2, dim=-1)
        
        # Apply inverse transformation
        s = torch.exp(log_s)
        x = masked_z + (1 - self.mask) * ((z - t) / s)
        
        # Compute log determinant of Jacobian
        log_det_jacobian = -((1 - self.mask) * log_s).sum(dim=-1)
        
        return x, log_det_jacobian


class RealNVP(NormalizingFlow):
    """RealNVP normalizing flow model."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 512,
        num_layers: int = 8,
        num_blocks_per_layer: int = 2,
        mask_type: str = "checkerboard",
        use_batch_norm: bool = True,
        activation: str = "relu",
        init_scale: float = 0.1,
        init_bias: float = 0.0,
    ):
        """Initialize RealNVP model.
        
        Args:
            input_dim: Input dimension
            hidden_dim: Hidden dimension for neural networks
            num_layers: Number of coupling layers
            num_blocks_per_layer: Number of blocks per coupling layer
            mask_type: Type of mask ("checkerboard" or "channel")
            use_batch_norm: Whether to use batch normalization
            activation: Activation function
            init_scale: Initial scale for weights
            init_bias: Initial bias
        """
        super().__init__(input_dim)
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_blocks_per_layer = num_blocks_per_layer
        self.mask_type = mask_type
        self.use_batch_norm = use_batch_norm
        self.activation = activation

        # Create coupling layers
        self.layers = nn.ModuleList()
        for i in range(num_layers):
            mask = self._create_mask(input_dim, i)
            layer = CouplingLayer(
                input_dim=input_dim,
                hidden_dim=hidden_dim,
                mask=mask,
                num_blocks=num_blocks_per_layer,
                use_batch_norm=use_batch_norm,
                activation=activation,
            )
            self.layers.append(layer)

        # Initialize weights
        self._initialize_weights(init_scale, init_bias)

    def _create_mask(self, input_dim: int, layer_idx: int) -> Tensor:
        """Create mask for coupling layer.
        
        Args:
            input_dim: Input dimension
            layer_idx: Layer index
            
        Returns:
            Binary mask tensor
        """
        if self.mask_type == "checkerboard":
            # Checkerboard pattern
            mask = torch.zeros(input_dim)
            mask[::2] = 1
            if layer_idx % 2 == 1:
                mask = 1 - mask
        elif self.mask_type == "channel":
            # Channel-wise masking
            mask = torch.zeros(input_dim)
            mask[:input_dim//2] = 1
            if layer_idx % 2 == 1:
                mask = 1 - mask
        else:
            raise ValueError(f"Unknown mask type: {self.mask_type}")
        
        return mask

    def _initialize_weights(self, init_scale: float, init_bias: float):
        """Initialize network weights.
        
        Args:
            init_scale: Initial scale for weights
            init_bias: Initial bias
        """
        for layer in self.layers:
            for module in layer.modules():
                if isinstance(module, nn.Linear):
                    nn.init.normal_(module.weight, 0, init_scale)
                    nn.init.constant_(module.bias, init_bias)

    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass through RealNVP.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (z, log_det_jacobian)
        """
        log_det_jacobian = 0
        z = x
        
        for layer in self.layers:
            z, log_det = layer(z)
            log_det_jacobian += log_det
        
        return z, log_det_jacobian

    def inverse(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """Inverse pass through RealNVP.
        
        Args:
            z: Latent tensor
            
        Returns:
            Tuple of (x, log_det_jacobian)
        """
        log_det_jacobian = 0
        x = z
        
        for layer in reversed(self.layers):
            x, log_det = layer.inverse(x)
            log_det_jacobian += log_det
        
        return x, log_det_jacobian

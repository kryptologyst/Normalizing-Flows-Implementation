"""Base classes for normalizing flow models."""

from abc import ABC, abstractmethod
from typing import Tuple, Optional, Dict, Any
import torch
import torch.nn as nn
from torch import Tensor


class FlowLayer(nn.Module, ABC):
    """Abstract base class for flow layers."""

    @abstractmethod
    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass through the flow layer.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (output, log_det_jacobian)
        """
        pass

    @abstractmethod
    def inverse(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """Inverse pass through the flow layer.
        
        Args:
            z: Input tensor
            
        Returns:
            Tuple of (output, log_det_jacobian)
        """
        pass


class NormalizingFlow(nn.Module, ABC):
    """Abstract base class for normalizing flow models."""

    def __init__(self, input_dim: int, **kwargs):
        """Initialize the normalizing flow model.
        
        Args:
            input_dim: Input dimension
            **kwargs: Additional arguments
        """
        super().__init__()
        self.input_dim = input_dim

    @abstractmethod
    def forward(self, x: Tensor) -> Tuple[Tensor, Tensor]:
        """Forward pass through the flow.
        
        Args:
            x: Input tensor
            
        Returns:
            Tuple of (z, log_det_jacobian)
        """
        pass

    @abstractmethod
    def inverse(self, z: Tensor) -> Tuple[Tensor, Tensor]:
        """Inverse pass through the flow.
        
        Args:
            z: Latent tensor
            
        Returns:
            Tuple of (x, log_det_jacobian)
        """
        pass

    def log_prob(self, x: Tensor) -> Tensor:
        """Compute log probability of input data.
        
        Args:
            x: Input tensor
            
        Returns:
            Log probability tensor
        """
        z, log_det_jacobian = self.forward(x)
        # Log probability of standard Gaussian
        log_prob_z = -0.5 * (z**2).sum(dim=-1) - 0.5 * z.shape[-1] * torch.log(2 * torch.pi)
        return log_prob_z + log_det_jacobian

    def sample(self, num_samples: int, device: Optional[torch.device] = None) -> Tensor:
        """Sample from the model.
        
        Args:
            num_samples: Number of samples to generate
            device: Device to generate samples on
            
        Returns:
            Generated samples
        """
        if device is None:
            device = next(self.parameters()).device
        
        # Sample from standard Gaussian
        z = torch.randn(num_samples, self.input_dim, device=device)
        x, _ = self.inverse(z)
        return x

    def bits_per_dimension(self, x: Tensor) -> Tensor:
        """Compute bits per dimension.
        
        Args:
            x: Input tensor
            
        Returns:
            Bits per dimension tensor
        """
        log_prob = self.log_prob(x)
        return -log_prob / (x.shape[-1] * torch.log(torch.tensor(2.0)))

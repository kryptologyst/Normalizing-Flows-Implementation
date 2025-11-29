"""Tests for normalizing flows."""

import pytest
import torch
import numpy as np
from pathlib import Path
import sys

# Add src to path
sys.path.append(str(Path(__file__).parent.parent / "src"))

from normalizing_flows import (
    RealNVP,
    Glow,
    CouplingLayer,
    ActNorm,
    Invertible1x1Conv,
    AffineCoupling,
    set_seed,
    get_device,
)


class TestRealNVP:
    """Test RealNVP model."""
    
    def test_forward_inverse(self):
        """Test forward and inverse passes."""
        model = RealNVP(input_dim=100, hidden_dim=64, num_layers=4)
        x = torch.randn(10, 100)
        
        # Forward pass
        z, log_det_jacobian = model.forward(x)
        
        # Inverse pass
        x_reconstructed, log_det_jacobian_inv = model.inverse(z)
        
        # Check shapes
        assert z.shape == x.shape
        assert x_reconstructed.shape == x.shape
        assert log_det_jacobian.shape == (10,)
        assert log_det_jacobian_inv.shape == (10,)
        
        # Check reconstruction (should be close)
        assert torch.allclose(x, x_reconstructed, atol=1e-5)
        
        # Check log determinant consistency
        assert torch.allclose(log_det_jacobian, -log_det_jacobian_inv, atol=1e-5)
    
    def test_log_prob(self):
        """Test log probability computation."""
        model = RealNVP(input_dim=100, hidden_dim=64, num_layers=4)
        x = torch.randn(10, 100)
        
        log_prob = model.log_prob(x)
        
        assert log_prob.shape == (10,)
        assert torch.isfinite(log_prob).all()
    
    def test_sample(self):
        """Test sampling."""
        model = RealNVP(input_dim=100, hidden_dim=64, num_layers=4)
        num_samples = 20
        
        samples = model.sample(num_samples)
        
        assert samples.shape == (num_samples, 100)
        assert torch.isfinite(samples).all()
    
    def test_bits_per_dimension(self):
        """Test bits per dimension computation."""
        model = RealNVP(input_dim=100, hidden_dim=64, num_layers=4)
        x = torch.randn(10, 100)
        
        bpd = model.bits_per_dimension(x)
        
        assert bpd.shape == (10,)
        assert torch.isfinite(bpd).all()
        assert (bpd >= 0).all()


class TestGlow:
    """Test Glow model."""
    
    def test_forward_inverse(self):
        """Test forward and inverse passes."""
        model = Glow(input_dim=3072, hidden_dim=64, num_scales=2, num_steps_per_scale=2, num_channels=3)
        x = torch.randn(2, 3072)
        
        # Forward pass
        z, log_det_jacobian = model.forward(x)
        
        # Inverse pass
        x_reconstructed, log_det_jacobian_inv = model.inverse(z)
        
        # Check shapes
        assert z.shape == x.shape
        assert x_reconstructed.shape == x.shape
        assert log_det_jacobian.shape == (2,)
        assert log_det_jacobian_inv.shape == (2,)
        
        # Check reconstruction (should be close)
        assert torch.allclose(x, x_reconstructed, atol=1e-4)
        
        # Check log determinant consistency
        assert torch.allclose(log_det_jacobian, -log_det_jacobian_inv, atol=1e-4)
    
    def test_log_prob(self):
        """Test log probability computation."""
        model = Glow(input_dim=3072, hidden_dim=64, num_scales=2, num_steps_per_scale=2, num_channels=3)
        x = torch.randn(2, 3072)
        
        log_prob = model.log_prob(x)
        
        assert log_prob.shape == (2,)
        assert torch.isfinite(log_prob).all()
    
    def test_sample(self):
        """Test sampling."""
        model = Glow(input_dim=3072, hidden_dim=64, num_scales=2, num_steps_per_scale=2, num_channels=3)
        num_samples = 4
        
        samples = model.sample(num_samples)
        
        assert samples.shape == (num_samples, 3072)
        assert torch.isfinite(samples).all()


class TestCouplingLayer:
    """Test CouplingLayer."""
    
    def test_forward_inverse(self):
        """Test forward and inverse passes."""
        input_dim = 100
        mask = torch.zeros(input_dim)
        mask[::2] = 1
        
        layer = CouplingLayer(input_dim, 64, mask)
        x = torch.randn(10, input_dim)
        
        # Forward pass
        z, log_det_jacobian = layer.forward(x)
        
        # Inverse pass
        x_reconstructed, log_det_jacobian_inv = layer.inverse(z)
        
        # Check shapes
        assert z.shape == x.shape
        assert x_reconstructed.shape == x.shape
        assert log_det_jacobian.shape == (10,)
        assert log_det_jacobian_inv.shape == (10,)
        
        # Check reconstruction (should be close)
        assert torch.allclose(x, x_reconstructed, atol=1e-5)
        
        # Check log determinant consistency
        assert torch.allclose(log_det_jacobian, -log_det_jacobian_inv, atol=1e-5)


class TestActNorm:
    """Test ActNorm layer."""
    
    def test_forward_inverse(self):
        """Test forward and inverse passes."""
        layer = ActNorm(100)
        x = torch.randn(10, 100)
        
        # Forward pass
        z, log_det_jacobian = layer.forward(x)
        
        # Inverse pass
        x_reconstructed, log_det_jacobian_inv = layer.inverse(z)
        
        # Check shapes
        assert z.shape == x.shape
        assert x_reconstructed.shape == x.shape
        assert log_det_jacobian.shape == (10,)
        assert log_det_jacobian_inv.shape == (10,)
        
        # Check reconstruction (should be close)
        assert torch.allclose(x, x_reconstructed, atol=1e-5)
        
        # Check log determinant consistency
        assert torch.allclose(log_det_jacobian, -log_det_jacobian_inv, atol=1e-5)


class TestInvertible1x1Conv:
    """Test Invertible1x1Conv layer."""
    
    def test_forward_inverse(self):
        """Test forward and inverse passes."""
        layer = Invertible1x1Conv(3)
        x = torch.randn(2, 3, 32, 32)
        
        # Forward pass
        z, log_det_jacobian = layer.forward(x)
        
        # Inverse pass
        x_reconstructed, log_det_jacobian_inv = layer.inverse(z)
        
        # Check shapes
        assert z.shape == x.shape
        assert x_reconstructed.shape == x.shape
        assert log_det_jacobian.shape == (2,)
        assert log_det_jacobian_inv.shape == (2,)
        
        # Check reconstruction (should be close)
        assert torch.allclose(x, x_reconstructed, atol=1e-5)
        
        # Check log determinant consistency
        assert torch.allclose(log_det_jacobian, -log_det_jacobian_inv, atol=1e-5)


class TestAffineCoupling:
    """Test AffineCoupling layer."""
    
    def test_forward_inverse(self):
        """Test forward and inverse passes."""
        layer = AffineCoupling(6, 64)  # 6 channels for coupling
        x = torch.randn(2, 6, 32, 32)
        
        # Forward pass
        z, log_det_jacobian = layer.forward(x)
        
        # Inverse pass
        x_reconstructed, log_det_jacobian_inv = layer.inverse(z)
        
        # Check shapes
        assert z.shape == x.shape
        assert x_reconstructed.shape == x.shape
        assert log_det_jacobian.shape == (2,)
        assert log_det_jacobian_inv.shape == (2,)
        
        # Check reconstruction (should be close)
        assert torch.allclose(x, x_reconstructed, atol=1e-5)
        
        # Check log determinant consistency
        assert torch.allclose(log_det_jacobian, -log_det_jacobian_inv, atol=1e-5)


class TestUtils:
    """Test utility functions."""
    
    def test_set_seed(self):
        """Test seed setting."""
        set_seed(42)
        x1 = torch.randn(10)
        
        set_seed(42)
        x2 = torch.randn(10)
        
        assert torch.allclose(x1, x2)
    
    def test_get_device(self):
        """Test device selection."""
        device = get_device("auto")
        assert isinstance(device, torch.device)
        
        device_cpu = get_device("cpu")
        assert device_cpu == torch.device("cpu")
    
    def test_model_parameters(self):
        """Test model parameter counting."""
        model = RealNVP(input_dim=100, hidden_dim=64, num_layers=4)
        
        # Count parameters
        num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        assert num_params > 0
        assert isinstance(num_params, int)

"""Evaluation metrics for normalizing flows."""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from torch import Tensor
import torchvision.models as models
from torchvision.models import Inception_V3_Weights
from torchmetrics.image import FrechetInceptionDistance, InceptionScore
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
import lpips
from clean_fid import fid


class FlowEvaluator:
    """Evaluator for normalizing flow models."""

    def __init__(
        self,
        device: torch.device,
        num_samples: int = 10000,
        batch_size: int = 64,
        feature_extractor: str = "inception_v3",
        lpips_net: str = "alex",
    ):
        """Initialize evaluator.
        
        Args:
            device: Device to run evaluation on
            num_samples: Number of samples for evaluation
            batch_size: Batch size for evaluation
            feature_extractor: Feature extractor for FID
            lpips_net: Network for LPIPS
        """
        self.device = device
        self.num_samples = num_samples
        self.batch_size = batch_size
        self.feature_extractor = feature_extractor
        self.lpips_net = lpips_net

        # Initialize metrics
        self.fid_metric = FrechetInceptionDistance(feature=feature_extractor)
        self.is_metric = InceptionScore()
        self.lpips_metric = LearnedPerceptualImagePatchSimilarity(
            net=lpips_net, normalize=True
        )

    def evaluate_model(
        self,
        model: nn.Module,
        dataloader: torch.utils.data.DataLoader,
        metrics: List[str] = None,
    ) -> Dict[str, float]:
        """Evaluate model on given metrics.
        
        Args:
            model: Normalizing flow model
            dataloader: Data loader for real data
            metrics: List of metrics to compute
            
        Returns:
            Dictionary of metric values
        """
        if metrics is None:
            metrics = ["fid", "is", "bits_per_dim", "lpips"]

        results = {}
        
        # Generate samples
        generated_samples = self._generate_samples(model)
        
        # Get real samples
        real_samples = self._get_real_samples(dataloader)
        
        # Compute metrics
        if "fid" in metrics:
            results["fid"] = self._compute_fid(generated_samples, real_samples)
        
        if "is" in metrics:
            results["is"] = self._compute_inception_score(generated_samples)
        
        if "bits_per_dim" in metrics:
            results["bits_per_dim"] = self._compute_bits_per_dimension(model, dataloader)
        
        if "lpips" in metrics:
            results["lpips"] = self._compute_lpips(generated_samples)
        
        return results

    def _generate_samples(self, model: nn.Module) -> Tensor:
        """Generate samples from model.
        
        Args:
            model: Normalizing flow model
            
        Returns:
            Generated samples tensor
        """
        model.eval()
        samples = []
        
        with torch.no_grad():
            for _ in range(0, self.num_samples, self.batch_size):
                batch_size = min(self.batch_size, self.num_samples - len(samples))
                batch_samples = model.sample(batch_size, self.device)
                
                # Reshape to image format (assuming CIFAR-10: 3x32x32)
                batch_samples = batch_samples.view(batch_size, 3, 32, 32)
                
                # Denormalize (assuming normalization to [-1, 1])
                batch_samples = (batch_samples + 1) / 2
                batch_samples = torch.clamp(batch_samples, 0, 1)
                
                samples.append(batch_samples)
        
        return torch.cat(samples, dim=0)

    def _get_real_samples(self, dataloader: torch.utils.data.DataLoader) -> Tensor:
        """Get real samples from dataloader.
        
        Args:
            dataloader: Data loader for real data
            
        Returns:
            Real samples tensor
        """
        samples = []
        count = 0
        
        for batch, _ in dataloader:
            if count >= self.num_samples:
                break
            
            batch_size = min(batch.shape[0], self.num_samples - count)
            batch_samples = batch[:batch_size]
            
            # Denormalize (assuming normalization to [-1, 1])
            batch_samples = (batch_samples + 1) / 2
            batch_samples = torch.clamp(batch_samples, 0, 1)
            
            samples.append(batch_samples)
            count += batch_size
        
        return torch.cat(samples, dim=0)

    def _compute_fid(self, generated: Tensor, real: Tensor) -> float:
        """Compute FID score.
        
        Args:
            generated: Generated samples
            real: Real samples
            
        Returns:
            FID score
        """
        # Move to CPU for FID computation
        generated_cpu = generated.cpu()
        real_cpu = real.cpu()
        
        # Convert to numpy
        generated_np = generated_cpu.numpy()
        real_np = real_cpu.numpy()
        
        # Compute FID using clean-fid
        fid_score = fid.compute_fid(
            real_np, generated_np, batch_size=self.batch_size
        )
        
        return float(fid_score)

    def _compute_inception_score(self, generated: Tensor) -> float:
        """Compute Inception Score.
        
        Args:
            generated: Generated samples
            
        Returns:
            Inception Score
        """
        # Move to CPU
        generated_cpu = generated.cpu()
        
        # Compute IS
        is_score = self.is_metric(generated_cpu)
        
        return float(is_score)

    def _compute_bits_per_dimension(self, model: nn.Module, dataloader: torch.utils.data.DataLoader) -> float:
        """Compute bits per dimension.
        
        Args:
            model: Normalizing flow model
            dataloader: Data loader for real data
            
        Returns:
            Bits per dimension
        """
        model.eval()
        total_bpd = 0
        total_samples = 0
        
        with torch.no_grad():
            for batch, _ in dataloader:
                batch = batch.view(batch.shape[0], -1).to(self.device)
                bpd = model.bits_per_dimension(batch)
                total_bpd += bpd.sum().item()
                total_samples += batch.shape[0]
        
        return total_bpd / total_samples

    def _compute_lpips(self, generated: Tensor) -> float:
        """Compute LPIPS diversity.
        
        Args:
            generated: Generated samples
            
        Returns:
            LPIPS diversity score
        """
        # Move to CPU
        generated_cpu = generated.cpu()
        
        # Compute LPIPS diversity (average pairwise distance)
        total_lpips = 0
        count = 0
        
        for i in range(len(generated_cpu)):
            for j in range(i + 1, len(generated_cpu)):
                lpips_score = self.lpips_metric(
                    generated_cpu[i:i+1], generated_cpu[j:j+1]
                )
                total_lpips += lpips_score.item()
                count += 1
        
        return total_lpips / count if count > 0 else 0.0


class ModelLeaderboard:
    """Leaderboard for comparing different models."""

    def __init__(self):
        """Initialize leaderboard."""
        self.results = {}

    def add_model(self, model_name: str, metrics: Dict[str, float]):
        """Add model results to leaderboard.
        
        Args:
            model_name: Name of the model
            metrics: Dictionary of metric values
        """
        self.results[model_name] = metrics

    def get_leaderboard(self, metric: str = "fid") -> List[Tuple[str, float]]:
        """Get leaderboard sorted by metric.
        
        Args:
            metric: Metric to sort by
            
        Returns:
            List of (model_name, metric_value) tuples
        """
        if metric not in ["fid", "is", "bits_per_dim", "lpips"]:
            raise ValueError(f"Unknown metric: {metric}")
        
        # Sort by metric (lower is better for FID and bits_per_dim, higher is better for IS and LPIPS)
        reverse = metric in ["is", "lpips"]
        
        sorted_results = sorted(
            self.results.items(),
            key=lambda x: x[1].get(metric, float('inf') if not reverse else 0),
            reverse=reverse
        )
        
        return [(name, metrics.get(metric, float('inf'))) for name, metrics in sorted_results]

    def print_leaderboard(self, metric: str = "fid"):
        """Print leaderboard.
        
        Args:
            metric: Metric to display
        """
        leaderboard = self.get_leaderboard(metric)
        
        print(f"\n{'='*50}")
        print(f"LEADERBOARD - {metric.upper()}")
        print(f"{'='*50}")
        
        for i, (model_name, score) in enumerate(leaderboard, 1):
            print(f"{i:2d}. {model_name:<20} {score:.4f}")
        
        print(f"{'='*50}\n")

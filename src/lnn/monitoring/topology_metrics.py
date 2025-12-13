"""
TopologyMetricsCalculator - Topology Health Metrics for Dynamic Networks.

This module provides comprehensive metrics for assessing the health of
dynamically evolving network topologies, including Fisher entropy,
layer-level entropy, and the Topology Health Score (THS).

Key Features:
    - Fisher Information Entropy: Measures neuron-level importance distribution
    - Layer Entropy: Measures layer-level contribution balance
    - Multi-scale Fisher Tracking: Short-term and long-term importance trends
    - Topology Health Score (THS): Composite health metric

Reference:
    LNN Advanced Optimization Strategies v2.4, Section 2
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Union, Tuple, Optional
from collections import defaultdict


class TopologyMetricsCalculator:
    """
    Topology Metrics Calculator for Dynamic Sparse Networks.
    
    Computes various metrics to assess the health and balance of network
    topology during dynamic evolution (pruning/growth).
    
    Key Metrics:
        - Fisher Entropy: -sum(p_i * log(p_i)) where p_i = F_i / sum(F)
        - Layer Entropy: Same formula but aggregated per layer
        - THS: Weighted combination of entropy and gradient flow
    
    Args:
        life_layers: List of LifeLinear/LifeConv2d layers to monitor
        enable_multiscale: Enable multi-timescale Fisher tracking (default: False)
        beta_short: Short-term EMA decay factor (default: 0.9)
        beta_long: Long-term EMA decay factor (default: 0.999)
    
    Example:
        >>> layers = [model.layer1, model.layer2, model.layer3]
        >>> metrics = TopologyMetricsCalculator(layers, enable_multiscale=True)
        >>> 
        >>> # During training
        >>> metrics.update_multiscale_fisher()
        >>> 
        >>> # Compute THS
        >>> min_grad_flow = gradient_monitor.get_min_gradient_flow()
        >>> ths = metrics.compute_topology_health_score(min_grad_flow)
    """
    
    def __init__(
        self,
        life_layers: List[nn.Module],
        enable_multiscale: bool = False,
        beta_short: float = 0.9,
        beta_long: float = 0.999
    ):
        self.life_layers = life_layers
        self.enable_multiscale = enable_multiscale
        self.beta_short = beta_short
        self.beta_long = beta_long
        
        # Multi-timescale Fisher storage
        if enable_multiscale:
            self.fisher_short: Dict[int, torch.Tensor] = {}
            self.fisher_long: Dict[int, torch.Tensor] = {}
            self.fisher_m2: Dict[int, torch.Tensor] = {}  # For variance
            self._init_multiscale_storage()
    
    def _init_multiscale_storage(self):
        """Initialize multi-timescale Fisher storage."""
        for layer in self.life_layers:
            layer_id = id(layer)
            
            # Determine size
            if hasattr(layer, 'out_features'):
                size = layer.out_features
            elif hasattr(layer, 'out_channels'):
                size = layer.out_channels
            else:
                continue
            
            device = layer.weight.device
            self.fisher_short[layer_id] = torch.zeros(size, device=device)
            self.fisher_long[layer_id] = torch.zeros(size, device=device)
            self.fisher_m2[layer_id] = torch.zeros(size, device=device)
    
    @torch.no_grad()
    def compute_fisher_entropy(self) -> float:
        """
        Compute neuron-level Fisher information entropy.
        
        H_FI = -sum(p_i * log(p_i))
        where p_i = F_i / sum(F_j)
        
        Higher entropy indicates more balanced importance distribution.
        Maximum entropy = log(N) when all neurons equally important.
        
        Returns:
            Fisher entropy value in [0, log(N)]
        """
        all_fisher_scores = []
        
        for layer in self.life_layers:
            if hasattr(layer, 'evaluator'):
                scores = layer.evaluator.get_score()
                all_fisher_scores.append(scores)
        
        if not all_fisher_scores:
            return 0.0
        
        # Global normalization
        flat_scores = torch.cat(all_fisher_scores)
        if flat_scores.sum() < 1e-10:
            return 0.0
        
        # Probability distribution
        p = flat_scores / (flat_scores.sum() + 1e-10)
        
        # Entropy (avoid log(0))
        p_safe = torch.clamp(p, min=1e-10)
        entropy = -(p * torch.log(p_safe)).sum()
        
        return entropy.item()
    
    @torch.no_grad()
    def compute_layer_entropy(self) -> float:
        """
        Compute layer-level Fisher entropy.
        
        Measures how balanced the total importance is across layers.
        High entropy = all layers equally important.
        Low entropy = some layers dominate.
        
        Returns:
            Layer entropy value in [0, log(L)]
        """
        layer_fisher_sums = []
        
        for layer in self.life_layers:
            if hasattr(layer, 'evaluator'):
                scores = layer.evaluator.get_score()
                layer_fisher_sums.append(scores.sum().item())
        
        if not layer_fisher_sums:
            return 0.0
        
        # Convert to probability distribution
        total = sum(layer_fisher_sums) + 1e-10
        layer_probs = np.array(layer_fisher_sums) / total
        
        # Entropy
        layer_probs = np.clip(layer_probs, 1e-10, 1.0)
        entropy = -np.sum(layer_probs * np.log(layer_probs))
        
        return float(entropy)
    
    @torch.no_grad()
    def compute_layer_importance_distribution(self) -> Dict[str, float]:
        """
        Get per-layer Fisher importance ratios.
        
        Returns:
            Dictionary mapping layer names to their share of total importance
        """
        layer_importance = {}
        total_fisher = 0.0
        
        # First pass: compute totals
        for i, layer in enumerate(self.life_layers):
            if hasattr(layer, 'evaluator'):
                scores = layer.evaluator.get_score()
                layer_sum = scores.sum().item()
                layer_importance[f'layer_{i}'] = layer_sum
                total_fisher += layer_sum
        
        # Second pass: normalize
        if total_fisher > 0:
            for key in layer_importance:
                layer_importance[key] /= total_fisher
        
        return layer_importance
    
    @torch.no_grad()
    def update_multiscale_fisher(self):
        """
        Update multi-timescale Fisher statistics.
        
        Should be called after each backward pass to track short-term
        and long-term importance trends.
        """
        if not self.enable_multiscale:
            return
        
        for layer in self.life_layers:
            layer_id = id(layer)
            
            if not hasattr(layer, 'evaluator'):
                continue
            
            # Get current Fisher score
            current_fisher = layer.evaluator.get_score()
            current_size = current_fisher.size(0)
            
            # Check if size matches (may change after surgery)
            need_reinit = False
            if layer_id in self.fisher_short:
                if self.fisher_short[layer_id].size(0) != current_size:
                    need_reinit = True
            else:
                need_reinit = True
            
            # Reinitialize if size changed
            if need_reinit:
                device = current_fisher.device
                self.fisher_short[layer_id] = current_fisher.clone()
                self.fisher_long[layer_id] = current_fisher.clone()
                self.fisher_m2[layer_id] = torch.zeros_like(current_fisher)
                continue
            
            # Update short-term EMA
            self.fisher_short[layer_id] = (
                self.beta_short * self.fisher_short[layer_id] +
                (1 - self.beta_short) * current_fisher
            )
            
            # Update long-term EMA
            self.fisher_long[layer_id] = (
                self.beta_long * self.fisher_long[layer_id] +
                (1 - self.beta_long) * current_fisher
            )
            
            # Update second moment for variance
            delta = current_fisher - self.fisher_long[layer_id]
            self.fisher_m2[layer_id] += delta ** 2
    
    @torch.no_grad()
    def compute_fisher_variance(self, layer_id: int) -> torch.Tensor:
        """
        Compute Fisher score variance (stability indicator).
        
        Args:
            layer_id: Layer ID from id(layer)
            
        Returns:
            Per-neuron Fisher variance tensor
        """
        if not self.enable_multiscale or layer_id not in self.fisher_m2:
            return torch.zeros(1)
        
        # Welford's online algorithm for variance
        variance = self.fisher_m2[layer_id] / (torch.abs(self.fisher_long[layer_id]) + 1e-8)
        return torch.sqrt(torch.clamp(variance, min=0.0))
    
    @torch.no_grad()
    def compute_pruning_priority(
        self,
        layer_id: int,
        use_variance: bool = True
    ) -> torch.Tensor:
        """
        Compute pruning priority scores.
        
        PruneScore = F_mean / (F_std + epsilon)
        Low score + low variance = stable unimportant = high pruning priority
        
        Args:
            layer_id: Layer ID from id(layer)
            use_variance: Whether to use variance adjustment
            
        Returns:
            Priority scores (lower = should prune first)
        """
        if not self.enable_multiscale or layer_id not in self.fisher_long:
            return torch.ones(1)
        
        f_mean = self.fisher_long[layer_id]
        
        if use_variance and layer_id in self.fisher_m2:
            f_std = self.compute_fisher_variance(layer_id)
            priority = f_mean / (f_std + 1e-6)
        else:
            priority = f_mean
        
        return priority
    
    @torch.no_grad()
    def compute_ths(
        self,
        life_layers: List[nn.Module],
        layer_grads: Dict[str, float],
        w1: float = 0.5,
        w2: float = 0.3,
        w3: float = 0.2
    ) -> float:
        """
        Compute Topology Health Score (THS).
        
        Convenience method that accepts gradient flow dictionary.
        
        Args:
            life_layers: List of layers (for API compatibility)
            layer_grads: Dictionary of gradient flow values
            w1, w2, w3: Weights for entropy, layer entropy, and gradient flow
            
        Returns:
            THS value in [0, 1]
        """
        if layer_grads:
            min_gradient_flow = min(layer_grads.values())
        else:
            min_gradient_flow = 0.0
        
        return self.compute_topology_health_score(min_gradient_flow, w1, w2, w3)
    
    @torch.no_grad()
    def compute_topology_health_score(
        self,
        min_gradient_flow: float,
        w1: float = 0.5,
        w2: float = 0.3,
        w3: float = 0.2
    ) -> float:
        """
        Compute Topology Health Score (THS).
        
        THS = w1 * (H_FI / log(N)) + w2 * (H_layer / log(L)) + w3 * GFS_min
        
        Args:
            min_gradient_flow: Minimum gradient flow strength
            w1: Weight for Fisher entropy (default: 0.5)
            w2: Weight for layer entropy (default: 0.3)
            w3: Weight for gradient flow (default: 0.2)
            
        Returns:
            THS value in [0, 1]
        """
        # Compute normalized Fisher entropy
        fisher_entropy = self.compute_fisher_entropy()
        total_neurons = sum(
            layer.out_features if hasattr(layer, 'out_features') else layer.out_channels
            for layer in self.life_layers
        )
        max_fisher_entropy = np.log(total_neurons) if total_neurons > 0 else 1.0
        normalized_fisher_entropy = fisher_entropy / max_fisher_entropy
        
        # Compute normalized layer entropy
        layer_entropy = self.compute_layer_entropy()
        num_layers = len(self.life_layers)
        max_layer_entropy = np.log(num_layers) if num_layers > 0 else 1.0
        normalized_layer_entropy = layer_entropy / max_layer_entropy
        
        # Gradient flow (assumed pre-normalized to [0, 1])
        normalized_gfs = min_gradient_flow
        
        # Combined score
        ths = (
            w1 * normalized_fisher_entropy +
            w2 * normalized_layer_entropy +
            w3 * normalized_gfs
        )
        
        return float(ths)
    
    @torch.no_grad()
    def get_multiscale_fisher_scores(
        self,
        layer: nn.Module
    ) -> Dict[str, torch.Tensor]:
        """
        Get multi-timescale Fisher scores for a layer.
        
        Args:
            layer: The layer to query
            
        Returns:
            Dictionary with 'short', 'long', 'variance', 'priority' tensors
        """
        if not self.enable_multiscale:
            return {}
        
        layer_id = id(layer)
        
        return {
            'short': self.fisher_short.get(layer_id, torch.zeros(1)),
            'long': self.fisher_long.get(layer_id, torch.zeros(1)),
            'variance': self.compute_fisher_variance(layer_id),
            'priority': self.compute_pruning_priority(layer_id)
        }
    
    @torch.no_grad()
    def should_prune_neuron_multiscale(
        self,
        layer: nn.Module,
        neuron_idx: int,
        threshold_short: float = 0.01,
        threshold_long: float = 0.01
    ) -> bool:
        """
        Dual-gated pruning decision based on multi-timescale Fisher.
        
        Only prune if BOTH short-term AND long-term importance are low.
        This prevents pruning neurons that are temporarily inactive.
        
        Args:
            layer: The layer to query
            neuron_idx: Index of the neuron to check
            threshold_short: Short-term threshold
            threshold_long: Long-term threshold
            
        Returns:
            True if neuron should be pruned
        """
        if not self.enable_multiscale:
            return False
        
        layer_id = id(layer)
        
        if layer_id not in self.fisher_short or layer_id not in self.fisher_long:
            return False
        
        f_short = self.fisher_short[layer_id][neuron_idx].item()
        f_long = self.fisher_long[layer_id][neuron_idx].item()
        
        # Dual gate: short-term low AND long-term low
        return (f_short < threshold_short) and (f_long < threshold_long)
    
    def get_summary_stats(self) -> Dict[str, float]:
        """
        Get summary statistics for all metrics.
        
        Returns:
            Dictionary with fisher_entropy, layer_entropy, total_neurons, etc.
        """
        total_neurons = sum(
            layer.out_features if hasattr(layer, 'out_features') else layer.out_channels
            for layer in self.life_layers
        )
        
        stats = {
            'fisher_entropy': self.compute_fisher_entropy(),
            'layer_entropy': self.compute_layer_entropy(),
            'total_neurons': total_neurons,
            'num_layers': len(self.life_layers)
        }
        
        # Add layer importance distribution
        layer_dist = self.compute_layer_importance_distribution()
        for key, value in layer_dist.items():
            stats[f'importance_{key}'] = value
        
        return stats
    
    def reset_multiscale_stats(self):
        """Reset multi-timescale statistics (call after surgery)."""
        if self.enable_multiscale:
            self._init_multiscale_storage()


# Alias for backward compatibility
TopologyHealthMonitor = TopologyMetricsCalculator


__all__ = ['TopologyMetricsCalculator', 'TopologyHealthMonitor']

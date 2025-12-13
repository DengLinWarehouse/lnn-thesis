"""
MitosisTracker - Neuron Differentiation Health Monitoring.

This module tracks the health of neuron pairs created through mitosis
(neuron splitting/growth). It computes the Differentiation Health Index (DHI)
to identify whether split neurons successfully differentiate or remain redundant.

Key Features:
    - Track parent-child neuron pairs after mitosis
    - Compute DHI using cosine similarity, CKA, and gradient divergence
    - Compute EDHI with utility gating for importance-aware evaluation
    - Maintain blacklist of failed differentiations for priority pruning

Reference:
    LNN Advanced Optimization Strategies v2.4, Section 1 (Mitosis & DHI)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import numpy as np


class MitosisTracker:
    """
    Neuron Differentiation Health Tracker.
    
    After mitosis (neuron growth through splitting), tracks whether the new
    neuron pair successfully differentiates or remains redundant. Uses the
    Differentiation Health Index (DHI) as the primary metric.
    
    DHI Components:
        - Cosine Similarity: Weight vector similarity (lower = more differentiated)
        - CKA: Centered Kernel Alignment of activations (lower = more differentiated)
        - Gradient Divergence: Divergence in gradient directions (higher = more differentiated)
    
    DHI = alpha * (1 - |CosSim|) + beta * (1 - CKA) + gamma * GradDiv
    
    Args:
        dhi_threshold_fail: DHI below this indicates failed differentiation (default: 0.4)
        dhi_threshold_success: DHI above this indicates successful differentiation (default: 0.7)
        track_duration: Number of steps to track a pair (default: 200)
        alpha: Weight for cosine similarity term (default: 0.2)
        beta: Weight for CKA term (default: 0.5)
        gamma: Weight for gradient divergence term (default: 0.3)
    
    Example:
        >>> tracker = MitosisTracker()
        >>> tracker.register_hooks(model)
        >>> 
        >>> # After mitosis growth
        >>> tracker.register_pair(layer_idx=0, parent_idx=10, child_idx=20, step=1000)
        >>> 
        >>> # During training
        >>> tracker.enable_caching()
        >>> output = model(input)
        >>> loss.backward()
        >>> tracker.update(model, life_layers, layer_evaluators)
        >>> tracker.disable_caching()  # Save memory
        >>> 
        >>> # Check blacklist for pruning
        >>> blacklist = tracker.get_low_dhi_neurons()
    """
    
    def __init__(
        self,
        dhi_threshold_fail: float = 0.4,
        dhi_threshold_success: float = 0.7,
        track_duration: int = 200,
        alpha: float = 0.2,
        beta: float = 0.5,
        gamma: float = 0.3
    ):
        self.dhi_threshold_fail = dhi_threshold_fail
        self.dhi_threshold_success = dhi_threshold_success
        self.track_duration = track_duration
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        
        # Storage for pairs: {(layer_idx, parent_idx, child_idx): birth_step}
        self.pairs: Dict[Tuple[int, int, int], int] = {}
        
        # DHI history: {pair_id: List[dhi_values]}
        self.dhi_history: Dict[Tuple[int, int, int], List[float]] = defaultdict(list)
        
        # Pair status: {pair_id: 'tracking'/'success'/'failed'/'pruned'}
        self.pair_status: Dict[Tuple[int, int, int], str] = {}
        
        # Failed differentiation blacklist: {(layer_idx, neuron_idx)}
        self.low_dhi_neurons: set = set()
        
        # Current global step
        self.current_step = 0
        
        # Activation cache for CKA computation
        self.activation_cache: Dict[int, torch.Tensor] = {}
        self.hooks: List[torch.utils.hooks.RemovableHandle] = []
        self.enable_activation_cache = False
    
    def register_hooks(self, model: nn.Module):
        """
        Register forward hooks to capture activations for CKA computation.
        
        Args:
            model: The neural network model
        """
        self.remove_hooks()
        self.activation_cache.clear()
        
        # Import here to avoid circular imports
        from lnn.modules.life_linear import LifeLinear
        from lnn.modules.life_conv import LifeConv2d
        
        def get_activation_hook(module_id):
            def hook(module, input, output):
                if self.enable_activation_cache:
                    self.activation_cache[module_id] = output.detach()
            return hook
        
        for module in model.modules():
            if isinstance(module, (LifeLinear, LifeConv2d)):
                handle = module.register_forward_hook(get_activation_hook(id(module)))
                self.hooks.append(handle)
        
        print(f"[MitosisTracker] Registered {len(self.hooks)} activation hooks")
    
    def remove_hooks(self):
        """Remove all registered hooks."""
        for handle in self.hooks:
            handle.remove()
        self.hooks.clear()
        self.activation_cache.clear()
    
    def register_pair(
        self,
        layer_idx: int,
        parent_idx: int,
        child_idx: int,
        step: Optional[int] = None
    ):
        """
        Register a new mitosis pair for tracking.
        
        Args:
            layer_idx: Index of the layer containing the pair
            parent_idx: Index of the parent neuron
            child_idx: Index of the child neuron (newly created)
            step: Step at which mitosis occurred (default: current_step)
        """
        if step is None:
            step = self.current_step
        
        pair_id = (layer_idx, parent_idx, child_idx)
        self.pairs[pair_id] = step
        self.pair_status[pair_id] = 'tracking'
        
        print(f"[MitosisTracker] Registered pair: Layer {layer_idx}, "
              f"Parent {parent_idx}, Child {child_idx} at step {step}")
    
    def enable_caching(self):
        """Enable activation caching for CKA computation."""
        self.enable_activation_cache = True
    
    def disable_caching(self):
        """Disable activation caching to save memory."""
        self.enable_activation_cache = False
        self.activation_cache.clear()
    
    @torch.no_grad()
    def compute_cosine_similarity(
        self,
        layer: nn.Module,
        idx1: int,
        idx2: int
    ) -> float:
        """
        Compute cosine similarity between two neurons' weight vectors.
        
        Args:
            layer: The layer module (LifeLinear or LifeConv2d)
            idx1: First neuron index
            idx2: Second neuron index
            
        Returns:
            Cosine similarity in range [-1, 1]
        """
        from lnn.modules.life_linear import LifeLinear
        from lnn.modules.life_conv import LifeConv2d
        
        if isinstance(layer, LifeLinear):
            w1 = layer.weight[idx1]
            w2 = layer.weight[idx2]
        elif isinstance(layer, LifeConv2d):
            w1 = layer.weight[idx1]  # [C_in, K, K]
            w2 = layer.weight[idx2]
        else:
            return 0.0
        
        w1_flat = w1.flatten()
        w2_flat = w2.flatten()
        
        cos_sim = F.cosine_similarity(w1_flat.unsqueeze(0), w2_flat.unsqueeze(0), dim=1)
        return cos_sim.item()
    
    @torch.no_grad()
    def compute_cka(
        self,
        activation1: torch.Tensor,
        activation2: torch.Tensor
    ) -> float:
        """
        Compute Centered Kernel Alignment (CKA) between two activation patterns.
        
        Args:
            activation1: First activation tensor
            activation2: Second activation tensor
            
        Returns:
            CKA value in range [0, 1]
        """
        # Flatten to [B]
        if activation1.dim() > 1:
            activation1 = activation1.flatten(1).mean(1)
        if activation2.dim() > 1:
            activation2 = activation2.flatten(1).mean(1)
        
        # Center activations
        a1 = activation1 - activation1.mean()
        a2 = activation2 - activation2.mean()
        
        # CKA formula
        numerator = (a1 * a2).sum() ** 2
        denominator = (a1 ** 2).sum() * (a2 ** 2).sum()
        
        if denominator < 1e-10:
            return 1.0  # Both are zero, consider identical
        
        cka = (numerator / denominator).item()
        return float(np.clip(cka, 0.0, 1.0))
    
    @torch.no_grad()
    def compute_gradient_divergence(
        self,
        layer: nn.Module,
        idx1: int,
        idx2: int
    ) -> float:
        """
        Compute gradient divergence between two neurons.
        
        GradDiv = 1 - cos(grad_w1, grad_w2)
        
        Args:
            layer: The layer module
            idx1: First neuron index
            idx2: Second neuron index
            
        Returns:
            Gradient divergence in range [0, 2]
        """
        from lnn.modules.life_linear import LifeLinear
        from lnn.modules.life_conv import LifeConv2d
        
        if not hasattr(layer, 'weight') or layer.weight.grad is None:
            return 0.0
        
        if isinstance(layer, LifeLinear):
            g1 = layer.weight.grad[idx1]
            g2 = layer.weight.grad[idx2]
        elif isinstance(layer, LifeConv2d):
            g1 = layer.weight.grad[idx1]
            g2 = layer.weight.grad[idx2]
        else:
            return 0.0
        
        g1_flat = g1.flatten()
        g2_flat = g2.flatten()
        
        cos_sim = F.cosine_similarity(g1_flat.unsqueeze(0), g2_flat.unsqueeze(0), dim=1)
        grad_div = 1.0 - cos_sim.item()
        
        return float(grad_div)
    
    @torch.no_grad()
    def compute_dhi(
        self,
        layer: nn.Module,
        idx1: int,
        idx2: int
    ) -> float:
        """
        Compute Differentiation Health Index (DHI).
        
        DHI = alpha * (1 - |CosSim|) + beta * (1 - CKA) + gamma * GradDiv
        
        Args:
            layer: The layer module
            idx1: First neuron index
            idx2: Second neuron index
            
        Returns:
            DHI value (higher = better differentiation)
        """
        # 1. Cosine similarity term
        cos_sim = self.compute_cosine_similarity(layer, idx1, idx2)
        cos_term = 1.0 - abs(cos_sim)
        
        # 2. CKA term (if activation cache available)
        cka_term = 0.0
        if self.enable_activation_cache and id(layer) in self.activation_cache:
            activations = self.activation_cache[id(layer)]
            if activations.shape[1] > max(idx1, idx2):
                act1 = activations[:, idx1]
                act2 = activations[:, idx2]
                cka = self.compute_cka(act1, act2)
                cka_term = 1.0 - cka
        
        # 3. Gradient divergence term
        grad_div = self.compute_gradient_divergence(layer, idx1, idx2)
        
        # Combined score
        dhi = self.alpha * cos_term + self.beta * cka_term + self.gamma * grad_div
        
        return float(dhi)
    
    def compute_edhi(
        self,
        layer: nn.Module,
        idx1: int,
        idx2: int,
        fisher_score: Optional[torch.Tensor] = None,
        warmup_steps: int = 500
    ) -> Tuple[float, float, float]:
        """
        Compute Effective Differentiation Health Index (EDHI).
        
        EDHI = DHI * UtilityGate
        
        The utility gate penalizes pairs where the child neuron has low
        importance (as measured by Fisher information).
        
        Args:
            layer: The layer module
            idx1: First neuron index
            idx2: Second neuron index (typically the child)
            fisher_score: Fisher importance scores for the layer
            warmup_steps: Steps before applying utility gate
            
        Returns:
            Tuple of (dhi, utility_gate, edhi)
        """
        # 1. Compute base DHI
        dhi = self.compute_dhi(layer, idx1, idx2)
        
        # 2. Compute Utility Gate
        utility_gate = 1.0
        
        if fisher_score is not None and fisher_score.numel() > max(idx1, idx2):
            baseline = fisher_score.mean().item() + 1e-8
            child_score = fisher_score[idx2].item()
            
            # Sigmoid gate
            relative_score = (child_score - 0.5 * baseline) / (0.5 * baseline)
            utility_gate = 1 / (1 + np.exp(-2.0 * relative_score))
        
        # 3. Final EDHI
        edhi = dhi * utility_gate
        
        return dhi, utility_gate, edhi
    
    def update(
        self,
        model: nn.Module,
        life_layers: List[nn.Module],
        layer_evaluators: Optional[Dict[nn.Module, object]] = None
    ):
        """
        Update all tracked pairs' DHI/EDHI.
        
        Args:
            model: The model (unused, kept for API compatibility)
            life_layers: List of Life layers in order
            layer_evaluators: Optional dict mapping layers to FisherImportanceEvaluators
        """
        self.current_step += 1
        
        pairs_to_remove = []
        
        for pair_id, birth_step in self.pairs.items():
            age = self.current_step - birth_step
            
            # Stop tracking after duration
            if age > self.track_duration:
                pairs_to_remove.append(pair_id)
                continue
            
            # Skip already judged pairs
            if self.pair_status[pair_id] != 'tracking':
                continue
            
            layer_idx, idx1, idx2 = pair_id
            
            if layer_idx >= len(life_layers):
                continue
            
            layer = life_layers[layer_idx]
            
            # Check indices validity
            current_size = (
                layer.out_features if hasattr(layer, 'out_features') 
                else layer.out_channels
            )
            if idx1 >= current_size or idx2 >= current_size:
                pairs_to_remove.append(pair_id)
                self.pair_status[pair_id] = 'pruned'
                continue
            
            # Get Fisher score if available
            fisher_score = None
            if layer_evaluators and layer in layer_evaluators:
                fisher_score = layer_evaluators[layer].get_score()
            
            # Compute EDHI (warmup protection)
            is_warmup = age < 100
            dhi, utility, edhi = self.compute_edhi(
                layer, idx1, idx2,
                fisher_score=fisher_score if not is_warmup else None
            )
            
            self.dhi_history[pair_id].append(edhi)
            
            # Judge status after sufficient tracking
            if age >= 50:
                avg_edhi = np.mean(self.dhi_history[pair_id][-20:])
                
                if avg_edhi >= self.dhi_threshold_success:
                    self.pair_status[pair_id] = 'success'
                    print(f"[MitosisTracker] Pair {pair_id} SUCCESS "
                          f"(EDHI={avg_edhi:.3f}, DHI={dhi:.3f}, Util={utility:.3f})")
                
                elif avg_edhi < self.dhi_threshold_fail and not is_warmup:
                    self.pair_status[pair_id] = 'failed'
                    self.low_dhi_neurons.add((layer_idx, idx1))
                    self.low_dhi_neurons.add((layer_idx, idx2))
                    print(f"[MitosisTracker] Pair {pair_id} FAILED "
                          f"(EDHI={avg_edhi:.3f}, DHI={dhi:.3f}, Util={utility:.3f})")
        
        for pair_id in pairs_to_remove:
            del self.pairs[pair_id]
        
        self.activation_cache.clear()
    
    def get_low_dhi_neurons(self) -> set:
        """Get neurons that failed differentiation (pruning priority)."""
        return self.low_dhi_neurons
    
    def is_neuron_blacklisted(self, layer_idx: int, neuron_idx: int) -> bool:
        """Check if a neuron is in the failed differentiation blacklist."""
        return (layer_idx, neuron_idx) in self.low_dhi_neurons
    
    def get_summary(self) -> Dict:
        """Get tracking summary statistics."""
        status_count = defaultdict(int)
        for status in self.pair_status.values():
            status_count[status] += 1
        
        return {
            'total_pairs_tracked': len(self.pairs) + len([
                s for s in self.pair_status.values() if s != 'tracking'
            ]),
            'currently_tracking': status_count['tracking'],
            'successful': status_count['success'],
            'failed': status_count['failed'],
            'blacklisted_neurons': len(self.low_dhi_neurons),
            'current_step': self.current_step
        }
    
    def print_report(self):
        """Print a formatted differentiation tracking report."""
        summary = self.get_summary()
        
        print("\n" + "=" * 60)
        print("Mitosis Differentiation Tracking Report")
        print("=" * 60)
        print(f"Current Step: {summary['current_step']}")
        print(f"Total Pairs Tracked: {summary['total_pairs_tracked']}")
        print(f"  Currently Tracking: {summary['currently_tracking']}")
        print(f"  [OK] Successful: {summary['successful']}")
        print(f"  [!] Failed: {summary['failed']}")
        print(f"Blacklisted Neurons: {summary['blacklisted_neurons']}")
        
        if summary['failed'] > 0:
            print(f"\nRecommendation: Prioritize pruning {summary['blacklisted_neurons']} "
                  "blacklisted neurons in next surgery")
        
        print("=" * 60 + "\n")
    
    def reset(self):
        """Reset all tracking state."""
        self.pairs.clear()
        self.dhi_history.clear()
        self.pair_status.clear()
        self.low_dhi_neurons.clear()
        self.activation_cache.clear()
        self.current_step = 0


__all__ = ['MitosisTracker']

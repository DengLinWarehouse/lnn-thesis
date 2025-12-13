"""
Fisher Information-based Importance Evaluator
=============================================

This module provides neuron/filter importance scoring based on Fisher
information approximation. The importance score helps decide which
neurons to prune (low importance) or which to use as mitosis parents
(high importance).

The Fisher information approximates how sensitive the loss is to small
perturbations of each neuron's output. Neurons with high Fisher scores
contribute more to the loss landscape and should be preserved.

Mathematical Background:
    Fisher Information: F_i = E[(∂L/∂z_i)²]
    
    We approximate this using the Taylor expansion:
    Importance_i ≈ (z_i × g_i)² 
    
    where z_i is the activation and g_i = ∂L/∂z_i is its gradient.

Example:
    >>> evaluator = FisherImportanceEvaluator(layer, beta=0.99)
    >>> evaluator.attach()  # Start collecting statistics
    >>> 
    >>> # Train for a while...
    >>> 
    >>> scores = evaluator.get_score()  # Get importance scores
    >>> low_importance = scores.argsort()[:10]  # 10 least important neurons
"""

import torch
import torch.nn as nn
from typing import Optional, Dict


class FisherImportanceEvaluator:
    """
    Fisher information-based neuron importance evaluator.
    
    Uses hooks to capture activations and gradients during training,
    computing importance scores without requiring separate forward passes.
    
    The scores are smoothed using exponential moving average (EMA) to
    reduce batch-to-batch variance.
    
    Attributes:
        layer (nn.Module): The layer being monitored
        beta (float): EMA smoothing coefficient (higher = more history)
        accumulated_score (Tensor): EMA-smoothed importance scores
        raw_score (Tensor): Most recent batch's scores
        
    Note:
        Call attach() before training and detach() during evaluation
        to manage GPU memory properly.
    """
    
    def __init__(self, layer: nn.Module, beta: float = 0.99):
        """
        Initialize the evaluator.
        
        Args:
            layer: The layer to monitor (LifeLinear or LifeConv2d)
            beta: EMA coefficient (0.9-0.999). Higher values give more
                  weight to historical scores, reducing noise but
                  reacting slower to changes.
        """
        self.layer = layer
        self.beta = beta
        
        # Score storage
        self.raw_score: Optional[torch.Tensor] = None
        self.accumulated_score: Optional[torch.Tensor] = None
        
        # Hook handles
        self.forward_handle = None
        self.backward_handle = None
        self.hook_handle = None  # Compatibility alias
        
        # Temporary activation storage
        self._activation: Optional[torch.Tensor] = None

    def attach(self) -> None:
        """
        Register forward and backward hooks to start collecting statistics.
        
        Safe to call multiple times (idempotent).
        """
        if self.forward_handle is not None:
            return  # Already attached
            
        # Forward hook: capture activations
        self.forward_handle = self.layer.register_forward_hook(self._forward_hook)
        self.hook_handle = self.forward_handle  # Sync alias
        
        # Backward hook: capture gradients and compute scores
        self.backward_handle = self.layer.register_full_backward_hook(self._backward_hook)

    def detach(self) -> None:
        """
        Remove hooks to stop collecting statistics and free memory.
        
        Should be called during evaluation or when not training.
        """
        if self.forward_handle:
            self.forward_handle.remove()
            self.forward_handle = None
            self.hook_handle = None
            
        if self.backward_handle:
            self.backward_handle.remove()
            self.backward_handle = None
            
        # Clear temporary storage
        self._activation = None

    def reset(self) -> None:
        """
        Clear accumulated scores.
        
        Should be called after structural changes (pruning/growth)
        since the score buffer dimensions may no longer match.
        """
        self.accumulated_score = None
        self.raw_score = None
        self._activation = None

    def get_score(self) -> torch.Tensor:
        """
        Get current importance scores for all neurons.
        
        Returns:
            1D tensor of importance scores, one per output neuron/channel.
            If no data has been processed yet, returns all ones (safe default).
        """
        if self.accumulated_score is None:
            # Return safe default to avoid division by zero
            if hasattr(self.layer, 'out_features'):
                n = self.layer.out_features
            elif hasattr(self.layer, 'out_channels'):
                n = self.layer.out_channels
            else:
                n = self.layer.weight.shape[0]
            return torch.ones(n, device=self.layer.weight.device)
        
        return self.accumulated_score

    def _forward_hook(self, module, input, output):
        """Capture activation for later use in backward hook."""
        self._activation = output

    def _backward_hook(self, module, grad_input, grad_output):
        """
        Compute Fisher scores using activations and gradients.
        
        Score = mean((activation × gradient)²) over batch and spatial dims
        """
        if self._activation is None:
            return
            
        grad = grad_output[0]  # Gradient w.r.t. output
        act = self._activation
        
        # Shape mismatch check
        if grad.shape != act.shape:
            self._activation = None
            return

        # Taylor approximation: (z × g)²
        product = act * grad
        score = product.pow(2)
        
        # Reduce over batch and spatial dimensions
        if score.dim() == 2:  # Linear: [B, N] -> [N]
            batch_score = score.mean(dim=0)
        elif score.dim() == 4:  # Conv2d: [B, C, H, W] -> [C]
            batch_score = score.mean(dim=[0, 2, 3])
        else:
            batch_score = score.mean(dim=0)

        # Update EMA
        if self.accumulated_score is None:
            self.accumulated_score = batch_score
        else:
            # Handle shape mismatch after structural changes
            if self.accumulated_score.shape != batch_score.shape:
                self.accumulated_score = batch_score
            else:
                self.accumulated_score = (
                    self.beta * self.accumulated_score + 
                    (1 - self.beta) * batch_score
                )
            
        self.raw_score = batch_score
        self._activation = None  # Free memory


def compute_fisher_score_for_model(
    model: nn.Module, 
    inputs: torch.Tensor, 
    targets: torch.Tensor, 
    criterion: nn.Module
) -> Dict[nn.Module, torch.Tensor]:
    """
    Compute Fisher scores for all Life layers in a single forward-backward pass.
    
    This is useful for getting a snapshot of importance scores before
    performing surgery.
    
    Args:
        model: Model containing Life layers with attached evaluators
        inputs: Input batch
        targets: Target labels
        criterion: Loss function
        
    Returns:
        Dictionary mapping layers to their importance scores
        
    Example:
        >>> scores = compute_fisher_score_for_model(model, x, y, nn.CrossEntropyLoss())
        >>> for layer, score in scores.items():
        ...     print(f"{layer}: min={score.min():.4f}, max={score.max():.4f}")
    """
    model.eval()
    model.zero_grad()
    
    # Forward pass
    outputs = model(inputs)
    loss = criterion(outputs, targets)
    
    # Backward pass - hooks will capture gradients
    loss.backward()
    
    # Collect scores from all layers with evaluators
    scores = {}
    for module in model.modules():
        if hasattr(module, 'evaluator') and isinstance(module.evaluator, FisherImportanceEvaluator):
            scores[module] = module.evaluator.get_score()
            
    return scores

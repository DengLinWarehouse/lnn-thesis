"""
Optimizer State Hot-Patcher
===========================

This module provides utilities to seamlessly migrate optimizer states when
layer parameters undergo physical shape changes (pruning/regrowth).

The key challenge in dynamic sparsity is maintaining optimizer momentum and
variance states. When a weight tensor changes shape, the corresponding
optimizer states (exp_avg, exp_avg_sq for Adam, momentum_buffer for SGD)
must be resized accordingly to prevent RuntimeErrors.

Example:
    >>> # After pruning a layer
    >>> OptimizerPatcher.patch_optimizer(
    ...     optimizer, old_weight, new_weight, keep_indices, dim=0
    ... )
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import List, Dict, Any


class OptimizerPatcher:
    """
    Optimizer State Hot-Patcher.
    
    Handles the critical task of migrating optimizer internal states when
    layer parameters undergo physical shape changes during pruning or regrowth.
    
    This class provides static methods for two main operations:
    1. Pruning: Slice optimizer states to match reduced parameter dimensions
    2. Growth: Extend optimizer states with appropriate initialization
    
    Note:
        This is a stateless utility class. All methods are static.
    """
    
    @staticmethod
    def patch_optimizer(
        optimizer: Optimizer, 
        old_param: nn.Parameter, 
        new_param: nn.Parameter, 
        keep_indices: torch.Tensor,
        dim: int = 0
    ) -> None:
        """
        Migrate optimizer state after pruning operation.
        
        When neurons/channels are pruned, the optimizer's internal buffers
        (momentum, variance) must be sliced to match the new parameter shape.
        
        Args:
            optimizer: The optimizer containing state for old_param
            old_param: The original parameter (will be removed from optimizer)
            new_param: The new, smaller parameter (will be added to optimizer)
            keep_indices: 1D LongTensor of indices to keep
            dim: Dimension along which pruning occurred (0=output, 1=input)
            
        Example:
            >>> # Prune output neurons (rows of weight matrix)
            >>> keep_indices = torch.tensor([0, 2, 4, 7])
            >>> OptimizerPatcher.patch_optimizer(
            ...     optimizer, old_weight, new_weight, keep_indices, dim=0
            ... )
        """
        # Check if optimizer has state for this parameter
        if old_param not in optimizer.state:
            # No state to migrate, just update param_groups reference
            OptimizerPatcher._replace_param_in_groups(optimizer, old_param, new_param)
            return

        # Extract and slice the state
        old_state = optimizer.state[old_param]
        new_state = {}
        
        # Copy step counter (scalar, not affected by shape change)
        if 'step' in old_state:
            new_state['step'] = old_state['step']
            
        # Slice tensor states (exp_avg, exp_avg_sq, momentum_buffer, etc.)
        for key, value in old_state.items():
            if isinstance(value, torch.Tensor):
                # Handle scalar tensors (e.g., step counter stored as tensor)
                if value.dim() == 0:
                    new_state[key] = value.clone()
                    continue

                # Ensure indices are on the same device
                if value.device != keep_indices.device:
                    keep_indices = keep_indices.to(value.device)
                
                # Perform slicing along the specified dimension
                if dim == 0:
                    new_state[key] = value.index_select(0, keep_indices).clone()
                elif dim == 1:
                    if value.dim() > 1:
                        new_state[key] = value.index_select(1, keep_indices).clone()
                    else:
                        # 1D tensor (e.g., bias state), dim=1 doesn't apply
                        new_state[key] = value.clone()
            else:
                # Non-tensor state, copy as-is
                new_state[key] = value

        # Inject new state and remove old
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
        
        # Update param_groups reference
        OptimizerPatcher._replace_param_in_groups(optimizer, old_param, new_param)

    @staticmethod
    def patch_optimizer_growth(
        optimizer: Optimizer,
        old_param: nn.Parameter,
        new_param: nn.Parameter,
        n_new: int,
        dim: int = 0
    ) -> None:
        """
        Migrate optimizer state after growth operation.
        
        When new neurons/channels are added, optimizer states must be extended.
        The strategy is:
        - Old part: Preserve existing momentum/variance
        - New part: Initialize appropriately (zero for momentum, mean for variance)
        
        The variance initialization is critical to avoid the "variance trap" where
        new neurons receive disproportionately large updates due to small variance
        estimates.
        
        Args:
            optimizer: The optimizer containing state for old_param
            old_param: The original parameter
            new_param: The new, larger parameter  
            n_new: Number of new neurons/channels added
            dim: Dimension along which growth occurred
            
        Example:
            >>> # Add 10 new output neurons
            >>> OptimizerPatcher.patch_optimizer_growth(
            ...     optimizer, old_weight, new_weight, n_new=10, dim=0
            ... )
        """
        if old_param not in optimizer.state:
            OptimizerPatcher._replace_param_in_groups(optimizer, old_param, new_param)
            return

        old_state = optimizer.state[old_param]
        new_state = {}
        
        if 'step' in old_state:
            new_state['step'] = old_state['step']
            
        for key, value in old_state.items():
            if isinstance(value, torch.Tensor):
                # Handle scalar tensors
                if value.dim() == 0:
                    new_state[key] = value.clone()
                    continue

                # Compute padding shape
                pad_shape = list(value.shape)
                try:
                    if dim >= len(pad_shape):
                        # Dimension out of range for this tensor
                        new_state[key] = value.clone()
                        continue
                    pad_shape[dim] = n_new
                except IndexError:
                    new_state[key] = value.clone()
                    continue
                
                # Initialize padding based on state type
                if 'exp_avg_sq' in key:
                    # CRITICAL: Variance trap fix
                    # Initialize with layer mean variance to prevent huge initial updates
                    current_mean = value.mean(dim=dim, keepdim=True)
                    repeat_shape = [1] * len(pad_shape)
                    repeat_shape[dim] = n_new
                    padding = current_mean.repeat(repeat_shape)
                else:
                    # Momentum (exp_avg) starts at zero - new neurons have no direction yet
                    padding = torch.zeros(pad_shape, device=value.device, dtype=value.dtype)
                
                # Concatenate old and new
                new_state[key] = torch.cat([value, padding], dim=dim)
            else:
                new_state[key] = value
                
        # Inject new state
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
        OptimizerPatcher._replace_param_in_groups(optimizer, old_param, new_param)

    @staticmethod
    def _replace_param_in_groups(
        optimizer: Optimizer, 
        old_param: nn.Parameter, 
        new_param: nn.Parameter
    ) -> None:
        """
        Replace parameter reference in optimizer's param_groups.
        
        Args:
            optimizer: Target optimizer
            old_param: Parameter to find and replace
            new_param: Replacement parameter
        """
        for group in optimizer.param_groups:
            params = group['params']
            for i, p in enumerate(params):
                # Must use 'is' for object identity check
                if p is old_param:
                    params[i] = new_param
                    return  # Each param should only appear once
        # If not found, the old_param might not be in optimizer (e.g., new layer)

"""
LifeBatchNorm2d - Dynamic Batch Normalization
=============================================

A BatchNorm2d layer that can dynamically resize when paired with sparse
convolutional layers. Automatically syncs its statistics and parameters
when the preceding conv layer changes shape.

Example:
    >>> conv = LifeConv2d(64, 128, 3)
    >>> bn = LifeBatchNorm2d(128)
    >>> 
    >>> # After pruning conv's output channels
    >>> keep_indices = torch.tensor([...])
    >>> conv.prune_out_channels(optimizer, keep_indices)
    >>> bn.prune_channels(keep_indices, optimizer)  # Sync BN
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer

from lnn.core.optimizer_patch import OptimizerPatcher


class LifeBatchNorm2d(nn.BatchNorm2d):
    """
    BatchNorm2d with dynamic channel resizing capabilities.
    
    Extends PyTorch's BatchNorm2d to support pruning and growing channels,
    maintaining consistency with sparse conv layers in the network.
    
    This layer manages:
    - Learnable parameters (weight/gamma, bias/beta) if affine=True
    - Running statistics (running_mean, running_var) if track_running_stats=True
    
    All are properly resized during structural changes.
    """
    
    def __init__(
        self, 
        num_features: int, 
        eps: float = 1e-5, 
        momentum: float = 0.1, 
        affine: bool = True, 
        track_running_stats: bool = True
    ):
        """
        Initialize LifeBatchNorm2d.
        
        Args:
            num_features: Number of features/channels (C from input shape [N,C,H,W])
            eps: Value added to denominator for numerical stability
            momentum: Running stats momentum (None for cumulative average)
            affine: If True, has learnable scale and shift parameters
            track_running_stats: If True, tracks running mean and variance
        """
        super().__init__(num_features, eps, momentum, affine, track_running_stats)
        
    @torch.no_grad()
    def prune_channels(
        self, 
        keep_indices: torch.Tensor, 
        optimizer: Optimizer
    ) -> None:
        """
        Prune channels to match a preceding sparse conv layer.
        
        Should be called immediately after the conv layer's prune_out_channels.
        
        Args:
            keep_indices: Channel indices to keep
            optimizer: Optimizer for affine parameter state migration
        """
        if keep_indices.numel() == self.num_features:
            return
            
        device = self.weight.device if self.affine else self.running_mean.device
        keep_indices = keep_indices.to(device)
        
        # 1. Prune affine parameters
        if self.affine:
            old_weight = self.weight
            old_bias = self.bias
            
            new_weight_data = old_weight.data.index_select(0, keep_indices).clone()
            new_bias_data = old_bias.data.index_select(0, keep_indices).clone()
            
            self.num_features = keep_indices.numel()
            self.weight = nn.Parameter(new_weight_data)
            self.bias = nn.Parameter(new_bias_data)
            
            # Migrate optimizer state
            OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=0)
            OptimizerPatcher.patch_optimizer(optimizer, old_bias, self.bias, keep_indices, dim=0)
            
            del old_weight, old_bias
        else:
            self.num_features = keep_indices.numel()
        
        # 2. Prune running statistics
        if self.track_running_stats:
            self.running_mean = self.running_mean.index_select(0, keep_indices).clone()
            self.running_var = self.running_var.index_select(0, keep_indices).clone()
            
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def grow_channels(
        self, 
        n_new: int, 
        optimizer: Optimizer
    ) -> None:
        """
        Grow channels to match a preceding sparse conv layer.
        
        Should be called immediately after the conv layer's grow_out_channels.
        New parameters are initialized to identity transform (scale=1, shift=0).
        
        Args:
            n_new: Number of new channels to add
            optimizer: Optimizer for affine parameter state migration
        """
        if n_new <= 0:
            return
        
        device = self.weight.device if self.affine else self.running_mean.device
        
        # 1. Grow affine parameters
        if self.affine:
            old_weight = self.weight
            old_bias = self.bias
            
            # Initialize: scale=1 (no change to variance), shift=0 (no change to mean)
            ext_weight = torch.ones(n_new, device=device)
            ext_bias = torch.zeros(n_new, device=device)
            
            new_weight_data = torch.cat([old_weight.data, ext_weight], dim=0)
            new_bias_data = torch.cat([old_bias.data, ext_bias], dim=0)
            
            self.num_features += n_new
            self.weight = nn.Parameter(new_weight_data)
            self.bias = nn.Parameter(new_bias_data)
            
            # Migrate optimizer state
            OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=0)
            OptimizerPatcher.patch_optimizer_growth(optimizer, old_bias, self.bias, n_new, dim=0)
            
            del old_weight, old_bias
        else:
            self.num_features += n_new
            
        # 2. Grow running statistics
        if self.track_running_stats:
            # Initialize: mean=0 (assuming normalized data), var=1
            ext_mean = torch.zeros(n_new, device=device)
            ext_var = torch.ones(n_new, device=device)
            
            self.running_mean = torch.cat([self.running_mean, ext_mean], dim=0)
            self.running_var = torch.cat([self.running_var, ext_var], dim=0)
            
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

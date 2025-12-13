"""
LifeResNetBlock - Dynamic Sparse Residual Block with Mandatory Adapter.

This module provides residual building blocks that support dynamic structural
changes during training. The mandatory adapter pattern ensures that skip
connections remain compatible after pruning/growth operations.

Key Design:
    - LifeAdapter: 1x1 projection layer that passively syncs with main branch
    - LifeResNetBlock: Complete residual block with internal and interface pruning

Reference:
    LNN Advanced Optimization Strategies v2.4, Section 1.3
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Union, List

from lnn.modules.life_conv import LifeConv2d
from lnn.modules.life_batchnorm import LifeBatchNorm2d
from lnn.core.optimizer_patch import OptimizerPatcher


class LifeAdapter(nn.Module):
    """
    Mandatory Adapter for ResNet Skip Connections.
    
    This adapter acts as a "firewall" that decouples internal block dimension 
    changes from external inputs. It is always present (even when in_channels == 
    out_channels) to support dynamic structural evolution.
    
    Roles:
        1. Decouple internal block dimension changes from external inputs
        2. Always present (not optional like standard ResNet shortcut)
        3. Passively syncs with main branch's output pruning/growth
    
    Initialization Strategy:
        - If in_channels == out_channels and stride == 1: Identity initialization
        - Otherwise: Kaiming initialization (standard projection)
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels  
        stride: Stride for spatial downsampling (default: 1)
    
    Example:
        >>> adapter = LifeAdapter(64, 128, stride=2)
        >>> x = torch.randn(4, 64, 32, 32)
        >>> out = adapter(x)  # Shape: [4, 128, 16, 16]
        >>> 
        >>> # Sync with main branch pruning
        >>> keep_indices = torch.tensor([0, 2, 4, 6])
        >>> adapter.sync_prune_output(optimizer, keep_indices)
    """
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        
        # Use LifeConv2d 1x1 for the projection
        self.projection = LifeConv2d(
            in_channels, out_channels, kernel_size=1, stride=stride, bias=False
        )
        
        self._init_weights()
    
    def _init_weights(self):
        """Initialize weights based on channel configuration."""
        if self.in_channels == self.out_channels and self.stride == 1:
            # Identity initialization - preserve signal through skip connection
            # Weight shape: [out_channels, in_channels, 1, 1]
            nn.init.zeros_(self.projection.weight)
            for i in range(min(self.in_channels, self.out_channels)):
                self.projection.weight.data[i, i, 0, 0] = 1.0
        else:
            # Standard Kaiming initialization for projections
            nn.init.kaiming_normal_(
                self.projection.weight, mode='fan_out', nonlinearity='relu'
            )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the adapter projection.
        
        Args:
            x: Input tensor of shape [B, in_channels, H, W]
            
        Returns:
            Projected tensor of shape [B, out_channels, H', W']
        """
        return self.projection(x)
    
    def sync_prune_output(
        self, 
        optimizer: torch.optim.Optimizer, 
        keep_indices: torch.Tensor
    ):
        """
        Synchronize with main branch output pruning.
        
        When the main branch (Conv2) prunes output channels, the adapter MUST
        prune the same indices to maintain dimensional compatibility.
        
        Args:
            optimizer: The optimizer to update state for
            keep_indices: Indices of channels to keep (from main branch)
        """
        self.projection.prune_out_channels(optimizer, keep_indices)
        self.out_channels = self.projection.out_channels
    
    def sync_grow_output(self, optimizer: torch.optim.Optimizer, n_new: int):
        """
        Synchronize with main branch output growth.
        
        When the main branch grows N channels, the adapter MUST grow N rows.
        New weights are initialized with small noise (from LifeConv2d default).
        
        Args:
            optimizer: The optimizer to update state for
            n_new: Number of new channels to add
        """
        self.projection.grow_out_channels(optimizer, n_new)
        self.out_channels = self.projection.out_channels
    
    def sync_prune_input(
        self, 
        optimizer: torch.optim.Optimizer, 
        keep_indices: torch.Tensor
    ):
        """
        Synchronize with previous layer's output pruning.
        
        When the previous layer prunes outputs, adapter must prune input channels.
        
        Args:
            optimizer: The optimizer to update state for
            keep_indices: Indices of input channels to keep
        """
        self.projection.prune_in_channels(optimizer, keep_indices)
        self.in_channels = self.projection.in_channels
    
    def sync_grow_input(self, optimizer: torch.optim.Optimizer, n_new: int):
        """
        Synchronize with previous layer's output growth.
        
        Args:
            optimizer: The optimizer to update state for  
            n_new: Number of new input channels
        """
        self.projection.grow_in_channels(optimizer, n_new)
        self.in_channels = self.projection.in_channels


class LifeResNetBlock(nn.Module):
    """
    Dynamic Sparse Residual Block with Mandatory Adapter.
    
    Structure::
    
        Input -> [Conv1-BN-ReLU] -> [Conv2-BN] -> (+) -> ReLU -> Output
                  |                               ^
                  |__________[Adapter]____________|
    
    Pruning/Growth Constraints:
        1. Internal Pruning (Conv1 Output): Free evolution within the block
        2. Interface Pruning (Conv2 Output):
           - Master: Conv2 (determines output dimension)
           - Slave: Adapter (must sync with Conv2)
           - Both must prune/grow the same indices
    
    Args:
        in_channels: Number of input channels
        out_channels: Number of output channels (block output dimension)
        stride: Stride for spatial downsampling (default: 1)
    
    Example:
        >>> block = LifeResNetBlock(64, 128, stride=2)
        >>> x = torch.randn(4, 64, 32, 32)
        >>> out = block(x)  # Shape: [4, 128, 16, 16]
    
    Note:
        The adapter is MANDATORY (not optional) to support dynamic evolution.
        Even when in_channels == out_channels, the adapter is present.
    """
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        
        # Main Branch
        self.conv1 = LifeConv2d(
            in_channels, out_channels, kernel_size=3, 
            stride=stride, padding=1, bias=False
        )
        self.bn1 = LifeBatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = LifeConv2d(
            out_channels, out_channels, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = LifeBatchNorm2d(out_channels)
        
        # Skip Connection (Mandatory Adapter)
        self.adapter = LifeAdapter(in_channels, out_channels, stride=stride)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the residual block.
        
        Args:
            x: Input tensor of shape [B, in_channels, H, W]
            
        Returns:
            Output tensor of shape [B, out_channels, H', W']
        """
        identity = x
        
        # Main branch
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Skip connection through adapter
        identity = self.adapter(identity)
        
        # Residual addition
        out = out + identity
        out = self.relu(out)
        
        return out
    
    @property
    def internal_channels(self) -> int:
        """Number of channels between Conv1 and Conv2."""
        return self.conv1.out_channels
    
    @property 
    def output_channels(self) -> int:
        """Number of output channels of the block."""
        return self.conv2.out_channels


__all__ = ['LifeAdapter', 'LifeResNetBlock']

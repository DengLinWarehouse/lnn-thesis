"""
LifeConv2d - Dynamic Physical Sparse Convolutional Layer
========================================================

A 2D convolution layer with physical sparsity capabilities, supporting
filter pruning (output channels) and channel pruning (input channels).

Example:
    >>> conv = LifeConv2d(64, 128, kernel_size=3, padding=1)
    >>> optimizer = torch.optim.Adam(conv.parameters())
    >>> 
    >>> # Prune 30% of output filters
    >>> keep_indices = torch.tensor([...])  # filters to keep
    >>> conv.prune_out_channels(optimizer, keep_indices)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Union, Tuple, Optional, List

from lnn.core.optimizer_patch import OptimizerPatcher
from lnn.utils.fisher import FisherImportanceEvaluator


class LifeConv2d(nn.Module):
    """
    A 2D convolution layer with dynamic physical sparsity capabilities.
    
    Supports filter pruning (removing output channels/filters) and channel
    pruning (removing input channels). All operations physically change
    tensor shapes for real memory savings.
    
    Attributes:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels (filters)
        kernel_size (tuple): Size of convolution kernel
        weight (nn.Parameter): Weight tensor [out_channels, in_channels, kH, kW]
        bias (nn.Parameter): Bias vector [out_channels], or None
        
    Note:
        Currently only supports groups=1 (standard convolution).
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: Union[int, Tuple[int, int]], 
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        dilation: Union[int, Tuple[int, int]] = 1,
        groups: int = 1,
        bias: bool = True,
        fisher_beta: float = 0.99
    ):
        """
        Initialize LifeConv2d layer.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels (filters)
            kernel_size: Size of the convolution kernel
            stride: Stride of the convolution
            padding: Zero-padding added to input
            dilation: Spacing between kernel elements
            groups: Number of blocked connections (only 1 supported)
            bias: If True, adds a learnable bias
            fisher_beta: EMA smoothing for Fisher scores
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        
        # Currently only support standard convolution
        assert groups == 1, "LifeConv2d currently only supports groups=1"
        
        # Parameter: [Out, In, K, K]
        self.weight = nn.Parameter(torch.Tensor(
            out_channels, in_channels, *self.kernel_size
        ))
        
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
            
        # Kaiming initialization for ReLU
        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')
        if self.bias is not None:
            nn.init.zeros_(self.bias)
            
        # Fisher importance evaluator
        self.evaluator = FisherImportanceEvaluator(self, beta=fisher_beta)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with automatic hook management.
        
        Args:
            input: Input tensor [batch, in_channels, height, width]
            
        Returns:
            Output tensor [batch, out_channels, out_height, out_width]
        """
        if self.training and self.evaluator.hook_handle is None:
            self.evaluator.attach()
        elif not self.training and self.evaluator.hook_handle is not None:
            self.evaluator.detach()
            
        return F.conv2d(
            input, self.weight, self.bias, 
            self.stride, self.padding, self.dilation, self.groups
        )

    @torch.no_grad()
    def prune_out_channels(
        self, 
        optimizer: Optimizer, 
        keep_indices: Union[torch.Tensor, List[int]]
    ) -> int:
        """
        Physically prune output channels (filter pruning).
        
        Removes entire filters from the weight tensor, reducing both
        the number of parameters and output feature map channels.
        
        Args:
            optimizer: Optimizer for state migration
            keep_indices: Filter indices to keep
            
        Returns:
            New number of output channels
        """
        if isinstance(keep_indices, list):
            keep_indices = torch.tensor(keep_indices, dtype=torch.long)

        if keep_indices.numel() == self.out_channels:
            return self.out_channels
            
        device = self.weight.device
        keep_indices = keep_indices.to(device)
        
        old_weight = self.weight
        old_bias = self.bias
        
        # Slice along dim=0 (output channels)
        new_weight_data = old_weight.data.index_select(0, keep_indices).clone()
        new_bias_data = None
        if old_bias is not None:
            new_bias_data = old_bias.data.index_select(0, keep_indices).clone()
            
        # Sync Fisher score
        if hasattr(self.evaluator, 'accumulated_score') and self.evaluator.accumulated_score is not None:
            self.evaluator.accumulated_score = self.evaluator.accumulated_score.index_select(
                0, keep_indices
            ).clone()
            
        # Update parameters
        self.out_channels = keep_indices.numel()
        self.weight = nn.Parameter(new_weight_data)
        if old_bias is not None:
            self.bias = nn.Parameter(new_bias_data)
            
        # Migrate optimizer state
        OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=0)
        if old_bias is not None:
            OptimizerPatcher.patch_optimizer(optimizer, old_bias, self.bias, keep_indices, dim=0)
            
        del old_weight, old_bias
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return self.out_channels

    @torch.no_grad()
    def prune_in_channels(
        self, 
        optimizer: Optimizer, 
        keep_indices: Union[torch.Tensor, List[int]]
    ) -> None:
        """
        Physically prune input channels.
        
        Typically triggered by the previous layer's output channel pruning.
        Removes columns from each filter.
        
        Args:
            optimizer: Optimizer for state migration
            keep_indices: Input channel indices to keep
        """
        if isinstance(keep_indices, list):
            keep_indices = torch.tensor(keep_indices, dtype=torch.long)

        device = self.weight.device
        keep_indices = keep_indices.to(device)
        
        old_weight = self.weight
        
        # Slice along dim=1 (input channels)
        new_weight_data = old_weight.data.index_select(1, keep_indices).clone()
        
        self.in_channels = keep_indices.numel()
        self.weight = nn.Parameter(new_weight_data)
        
        OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=1)
        
        # Bias not affected by input channel changes
        
        del old_weight
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def grow_out_channels(
        self, 
        optimizer: Optimizer, 
        n_new: int, 
        strategy: str = 'noise',
        parent_indices: Optional[torch.Tensor] = None,
        noise_scale: float = 0.01
    ) -> int:
        """
        Physically grow output channels by adding new filters.
        
        Args:
            optimizer: Optimizer for state migration
            n_new: Number of new filters to add
            strategy: 'noise' or 'mitosis'
            parent_indices: For mitosis, which filters to split
            noise_scale: Perturbation magnitude for new filters
            
        Returns:
            New number of output channels
        """
        if n_new <= 0:
            return self.out_channels
        
        device = self.weight.device
        old_weight = self.weight
        old_bias = self.bias
        
        if parent_indices is not None and len(parent_indices) == n_new:
            # === Mitosis: Symmetric Orthogonal Noise ===
            parent_indices = parent_indices.to(device)
            parent_weights = old_weight.data.index_select(0, parent_indices)
            
            noise = torch.randn_like(parent_weights)
            
            # Flatten for orthogonality: [N, D] where D = In*K*K
            w_flat = parent_weights.flatten(1)
            n_flat = noise.flatten(1)
            
            dot_nw = (n_flat * w_flat).sum(dim=1, keepdim=True)
            dot_ww = (w_flat * w_flat).sum(dim=1, keepdim=True) + 1e-8
            
            proj = (dot_nw / dot_ww) * w_flat
            noise_ortho = (n_flat - proj).view_as(parent_weights)
            
            # Scale noise
            w_norm = w_flat.norm(dim=1, keepdim=True).view(-1, 1, 1, 1)
            n_norm = noise_ortho.flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1) + 1e-8
            
            final_noise = noise_ortho * (noise_scale * w_norm / n_norm)
            
            extension_weight = parent_weights + final_noise
            parent_new_weights = parent_weights - final_noise
            
            if old_bias is not None:
                extension_bias = old_bias.data.index_select(0, parent_indices)
            else:
                extension_bias = None
                
            # Update parents and concatenate
            updated_old_weight = old_weight.data.clone()
            updated_old_weight.index_copy_(0, parent_indices, parent_new_weights)
            new_weight_data = torch.cat([updated_old_weight, extension_weight], dim=0)
            
        else:
            # === Random Init ===
            ext_shape = (n_new, self.in_channels, *self.kernel_size)
            extension_weight = torch.randn(ext_shape, device=device) * 1e-6
            new_weight_data = torch.cat([old_weight.data, extension_weight], dim=0)
        
            if old_bias is not None:
                extension_bias = torch.zeros(n_new, device=device)
            else:
                extension_bias = None
        
        # Handle bias
        if old_bias is not None:
            new_bias_data = torch.cat([old_bias.data, extension_bias], dim=0)
        else:
            new_bias_data = None
            
        # Extend Fisher score
        if hasattr(self.evaluator, 'accumulated_score') and self.evaluator.accumulated_score is not None:
            ext_score = torch.zeros(n_new, device=device)
            self.evaluator.accumulated_score = torch.cat(
                [self.evaluator.accumulated_score, ext_score], dim=0
            )
            
        # Update parameters
        self.out_channels += n_new
        self.weight = nn.Parameter(new_weight_data)
        if old_bias is not None:
            self.bias = nn.Parameter(new_bias_data)
            
        # Migrate optimizer
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=0)
        if old_bias is not None:
            OptimizerPatcher.patch_optimizer_growth(optimizer, old_bias, self.bias, n_new, dim=0)
            
        del old_weight, old_bias
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return self.out_channels

    @torch.no_grad()
    def grow_in_channels(
        self, 
        optimizer: Optimizer, 
        n_new: int, 
        strategy: str = 'noise',
        parent_indices: Optional[torch.Tensor] = None
    ) -> None:
        """
        Grow input channels to match previous layer's growth.
        
        Args:
            optimizer: Optimizer for state migration
            n_new: Number of new input channels
            strategy: 'noise' or 'mitosis'
            parent_indices: For mitosis, which input channels to split
        """
        if n_new <= 0:
            return
        
        device = self.weight.device
        old_weight = self.weight
        
        if parent_indices is not None and len(parent_indices) == n_new:
            # === Mitosis: Weight Halving ===
            parent_indices = parent_indices.to(device)
            extension_weight = old_weight.data.index_select(1, parent_indices) / 2.0
            
            updated_old_weight = old_weight.data.clone()
            parent_cols = updated_old_weight.index_select(1, parent_indices) / 2.0
            updated_old_weight.index_copy_(1, parent_indices, parent_cols)
            
            new_weight_data = torch.cat([updated_old_weight, extension_weight], dim=1)
        else:
            # === Random Growth ===
            ext_shape = (self.out_channels, n_new, *self.kernel_size)
            extension_weight = torch.randn(ext_shape, device=device) * 1e-6
            new_weight_data = torch.cat([old_weight.data, extension_weight], dim=1)
        
        self.in_channels += n_new
        self.weight = nn.Parameter(new_weight_data)
        
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=1)
        
        del old_weight
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def extra_repr(self) -> str:
        """String representation."""
        return (f'{self.in_channels}, {self.out_channels}, kernel_size={self.kernel_size}, '
                f'stride={self.stride}, padding={self.padding}')

"""
LifeLinear - Dynamic Physical Sparse Linear Layer
=================================================

A fully connected layer with the ability to physically resize its weight matrix
during training, enabling true memory savings through structural sparsity.

Unlike mask-based pruning which keeps pruned weights in memory (just zeroed out),
LifeLinear actually removes rows/columns from the weight tensor, reducing both
memory footprint and computation.

Example:
    >>> layer = LifeLinear(784, 256)
    >>> optimizer = torch.optim.Adam(layer.parameters())
    >>> 
    >>> # Train for a while...
    >>> 
    >>> # Prune 20% of neurons based on importance
    >>> keep_indices = torch.tensor([0, 1, 3, 5, ...])  # indices to keep
    >>> layer.prune_out_dim(optimizer, keep_indices)
    >>> 
    >>> # Layer now has fewer neurons and uses less memory!
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Optional, Tuple, Union, List

from lnn.core.optimizer_patch import OptimizerPatcher
from lnn.utils.fisher import FisherImportanceEvaluator


class LifeLinear(nn.Module):
    """
    A linear layer with dynamic physical sparsity capabilities.
    
    This layer supports:
    1. Physical pruning: Remove neurons by actually shrinking the weight matrix
    2. Physical regrowth: Add neurons by expanding the weight matrix (mitosis)
    3. Automatic optimizer state migration: Keep training momentum intact
    4. Fisher information-based importance scoring
    
    The key innovation is that all operations physically change the tensor shape,
    unlike mask-based methods that merely zero out weights.
    
    Attributes:
        in_features (int): Size of input dimension
        out_features (int): Size of output dimension (can change during training)
        weight (nn.Parameter): Weight matrix [out_features, in_features]
        bias (nn.Parameter): Bias vector [out_features], or None
        evaluator (FisherImportanceEvaluator): Importance scorer for pruning decisions
        
    Note:
        When pruning/growing, always pass the optimizer to ensure state migration.
    """
    
    def __init__(
        self, 
        in_features: int, 
        out_features: int, 
        bias: bool = True,
        fisher_beta: float = 0.99
    ):
        """
        Initialize LifeLinear layer.
        
        Args:
            in_features: Number of input features
            out_features: Number of output features (neurons)
            bias: If True, adds a learnable bias
            fisher_beta: EMA smoothing factor for Fisher score (0.9-0.999)
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Standard parameter definition
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
            
        # Initialize weights (Kaiming Normal for ReLU networks)
        nn.init.kaiming_normal_(self.weight, nonlinearity='relu')
        if self.bias is not None:
            nn.init.zeros_(self.bias)
            
        # Importance evaluator for pruning decisions
        self.evaluator = FisherImportanceEvaluator(self, beta=fisher_beta)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with automatic hook management.
        
        During training, Fisher importance hooks are attached to collect
        gradient statistics. During evaluation, hooks are detached.
        
        Args:
            input: Input tensor of shape [batch_size, in_features]
            
        Returns:
            Output tensor of shape [batch_size, out_features]
        """
        # Auto-manage hooks based on training mode
        if self.training and self.evaluator.hook_handle is None:
            self.evaluator.attach()
        elif not self.training and self.evaluator.hook_handle is not None:
            self.evaluator.detach()
            
        return F.linear(input, self.weight, self.bias)

    @torch.no_grad()
    def prune_out_dim(
        self, 
        optimizer: Optimizer, 
        keep_indices: Union[torch.Tensor, List[int]]
    ) -> int:
        """
        Physically prune output neurons (rows of weight matrix).
        
        This operation:
        1. Removes rows from weight matrix corresponding to pruned neurons
        2. Shrinks bias vector accordingly
        3. Migrates optimizer states to match new shapes
        4. Updates Fisher score buffer
        
        Args:
            optimizer: The optimizer (required for state migration)
            keep_indices: Indices of neurons to KEEP (not remove)
            
        Returns:
            New number of output features after pruning
            
        Example:
            >>> # Keep only neurons 0, 2, 4, 7
            >>> keep = torch.tensor([0, 2, 4, 7])
            >>> new_size = layer.prune_out_dim(optimizer, keep)
            >>> print(f"Layer now has {new_size} neurons")
        """
        if isinstance(keep_indices, list):
            keep_indices = torch.tensor(keep_indices, dtype=torch.long)

        # No-op if keeping everything
        if keep_indices.numel() == self.out_features:
            return self.out_features
            
        device = self.weight.device
        keep_indices = keep_indices.to(device)
        
        # 1. Save old parameters for optimizer lookup
        old_weight = self.weight
        old_bias = self.bias
        
        # 2. Physical slicing - this is where actual memory is freed
        new_weight_data = old_weight.data.index_select(0, keep_indices).clone()
        new_bias_data = None
        if old_bias is not None:
            new_bias_data = old_bias.data.index_select(0, keep_indices).clone()
            
        # Sync Fisher score buffer if exists
        if hasattr(self.evaluator, 'accumulated_score') and self.evaluator.accumulated_score is not None:
            self.evaluator.accumulated_score = self.evaluator.accumulated_score.index_select(
                0, keep_indices
            ).clone()
            
        # 3. Create new Parameter objects (new memory allocation)
        self.out_features = keep_indices.numel()
        self.weight = nn.Parameter(new_weight_data)
        if old_bias is not None:
            self.bias = nn.Parameter(new_bias_data)
            
        # 4. Migrate optimizer state (critical for training continuity)
        OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=0)
        if old_bias is not None:
            OptimizerPatcher.patch_optimizer(optimizer, old_bias, self.bias, keep_indices, dim=0)
            
        # 5. Cleanup (help garbage collector)
        del old_weight
        del old_bias
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return self.out_features

    @torch.no_grad()
    def grow_out_dim(
        self, 
        optimizer: Optimizer, 
        n_new: int, 
        strategy: str = 'noise',
        parent_indices: Optional[torch.Tensor] = None,
        noise_scale: float = 0.01
    ) -> int:
        """
        Physically grow output dimension by adding new neurons.
        
        Supports two strategies:
        1. 'noise': Random initialization with small weights
        2. 'mitosis': Split existing neurons with symmetric perturbation
        
        Mitosis creates a child neuron from a parent by adding orthogonal
        noise, maintaining functional equivalence while enabling differentiation.
        
        Args:
            optimizer: The optimizer (required for state migration)
            n_new: Number of new neurons to add
            strategy: 'noise' or 'mitosis'
            parent_indices: For mitosis, which neurons to split (must have len=n_new)
            noise_scale: Magnitude of perturbation for new neurons
            
        Returns:
            New number of output features after growth
            
        Example:
            >>> # Add 10 new neurons via mitosis from top-scoring parents
            >>> scores = layer.evaluator.get_score()
            >>> parents = torch.topk(scores, 10).indices
            >>> new_size = layer.grow_out_dim(optimizer, 10, 'mitosis', parents)
        """
        if n_new <= 0:
            return self.out_features
            
        device = self.weight.device
        old_weight = self.weight
        old_bias = self.bias
        
        # Prepare extension weights based on strategy
        if parent_indices is not None and len(parent_indices) == n_new:
            # === Mitosis Strategy: Symmetric Orthogonal Noise ===
            parent_indices = parent_indices.to(device)
            parent_weights = old_weight.data.index_select(0, parent_indices)
            
            # Generate orthogonal noise
            noise = torch.randn_like(parent_weights)
            w_flat = parent_weights.flatten(1)
            n_flat = noise.flatten(1)
            
            # Gram-Schmidt orthogonalization: noise = noise - proj(noise, w)
            dot_nw = (n_flat * w_flat).sum(dim=1, keepdim=True)
            dot_ww = (w_flat * w_flat).sum(dim=1, keepdim=True) + 1e-8
            proj = (dot_nw / dot_ww) * w_flat
            noise_ortho = (n_flat - proj).view_as(parent_weights)
            
            # Scale noise relative to parent weight norm
            w_norm = w_flat.norm(dim=1, keepdim=True)
            n_norm = noise_ortho.flatten(1).norm(dim=1, keepdim=True) + 1e-8
            scale = (noise_scale * w_norm / n_norm)
            final_noise = noise_ortho * scale
            
            # Child = Parent + noise, Parent = Parent - noise (symmetric)
            extension_weight = parent_weights + final_noise
            parent_new_weights = parent_weights - final_noise
            
            # Bias: copy from parent
            if old_bias is not None:
                extension_bias = old_bias.data.index_select(0, parent_indices)
            else:
                extension_bias = None
                
            # Update parent weights and concatenate
            updated_old_weight = old_weight.data.clone()
            updated_old_weight.index_copy_(0, parent_indices, parent_new_weights)
            new_weight_data = torch.cat([updated_old_weight, extension_weight], dim=0)
            
        else:
            # === Random Growth Strategy ===
            extension_weight = torch.randn(n_new, self.in_features, device=device) * 1e-6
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
            
        # Extend Fisher score buffer
        if hasattr(self.evaluator, 'accumulated_score') and self.evaluator.accumulated_score is not None:
            ext_score = torch.zeros(n_new, device=device)
            self.evaluator.accumulated_score = torch.cat(
                [self.evaluator.accumulated_score, ext_score], dim=0
            )
            
        # Create new parameters
        self.out_features += n_new
        self.weight = nn.Parameter(new_weight_data)
        if old_bias is not None:
            self.bias = nn.Parameter(new_bias_data)
            
        # Migrate optimizer state
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=0)
        if old_bias is not None:
            OptimizerPatcher.patch_optimizer_growth(optimizer, old_bias, self.bias, n_new, dim=0)
            
        # Cleanup
        del old_weight
        del old_bias
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        return self.out_features

    @torch.no_grad()
    def prune_in_dim(
        self, 
        optimizer: Optimizer, 
        keep_indices: Union[torch.Tensor, List[int]]
    ) -> None:
        """
        Prune input dimension (columns of weight matrix).
        
        This is typically called in cascade mode when the previous layer
        has pruned its output neurons.
        
        Args:
            optimizer: The optimizer for state migration
            keep_indices: Indices of input features to keep
        """
        if isinstance(keep_indices, list):
            keep_indices = torch.tensor(keep_indices, dtype=torch.long)
             
        device = self.weight.device
        keep_indices = keep_indices.to(device)
        
        old_weight = self.weight
        new_weight_data = old_weight.data.index_select(1, keep_indices).clone()
        
        self.in_features = keep_indices.numel()
        self.weight = nn.Parameter(new_weight_data)
        
        OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=1)
        
        # Bias is not affected by input dimension changes
        
        del old_weight
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def grow_in_dim(
        self, 
        optimizer: Optimizer, 
        n_new: int, 
        strategy: str = 'noise',
        parent_indices: Optional[torch.Tensor] = None
    ) -> None:
        """
        Grow input dimension (columns of weight matrix).
        
        Called in cascade mode when the previous layer has grown neurons.
        For mitosis, uses weight halving to maintain functional equivalence.
        
        Args:
            optimizer: The optimizer for state migration
            n_new: Number of new input features
            strategy: 'noise' or 'mitosis'
            parent_indices: For mitosis, which input columns to split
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
            extension_weight = torch.randn(self.out_features, n_new, device=device) * 1e-6
            new_weight_data = torch.cat([old_weight.data, extension_weight], dim=1)
        
        self.in_features += n_new
        self.weight = nn.Parameter(new_weight_data)
        
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=1)
        
        del old_weight
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def extra_repr(self) -> str:
        """String representation for print(layer)."""
        return f'in_features={self.in_features}, out_features={self.out_features}, bias={self.bias is not None}'

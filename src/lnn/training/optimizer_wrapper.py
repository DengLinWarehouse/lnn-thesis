"""
Evolutionary Optimizer Wrapper
==============================

High-level wrapper that coordinates pruning and growth across all
sparse layers in a model, handling cascade synchronization and
optimizer state management.

Example:
    >>> model = MySparseMLP()
    >>> optimizer = torch.optim.Adam(model.parameters())
    >>> evo = EvolutionaryOptimizer(optimizer, model)
    >>> 
    >>> # Set up layer dependencies
    >>> evo.chain_layers(model.layer1, model.layer2)
    >>> evo.chain_layers(model.layer2, model.layer3)
    >>> 
    >>> # Training loop
    >>> for epoch in range(100):
    ...     # Normal training
    ...     for batch in dataloader:
    ...         evo.zero_grad()
    ...         loss = criterion(model(x), y)
    ...         loss.backward()
    ...         evo.step()
    ...     
    ...     # Periodic surgery
    ...     if epoch % 5 == 0:
    ...         evo.attach_hooks()
    ...         # ... train one epoch to collect Fisher stats ...
    ...         stats = evo.prune_global(prune_ratio=0.1)
    ...         evo.detach_hooks()
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import List, Dict, Union, Optional, Any

from lnn.modules.life_linear import LifeLinear
from lnn.modules.life_conv import LifeConv2d
from lnn.modules.life_batchnorm import LifeBatchNorm2d
from lnn.utils.fisher import FisherImportanceEvaluator


class EvolutionaryOptimizer:
    """
    Evolutionary optimizer wrapper for coordinating dynamic sparsity.
    
    This wrapper:
    1. Discovers and manages all sparse layers in the model
    2. Coordinates cascade synchronization between connected layers
    3. Handles global pruning/growth decisions
    4. Manages Fisher score collection via hooks
    
    Attributes:
        optimizer (Optimizer): The wrapped base optimizer
        model (nn.Module): The model being trained
        life_layers (list): All discovered sparse layers
        evaluators (dict): Fisher evaluators for each layer
        chain_map (dict): Layer connectivity for cascade sync
        bn_map (dict): BatchNorm associations
    """
    
    def __init__(
        self, 
        optimizer: Optimizer, 
        model: nn.Module, 
        fisher_beta: float = 0.99
    ):
        """
        Initialize the evolutionary optimizer.
        
        Args:
            optimizer: Base optimizer (Adam, SGD, etc.)
            model: Model containing Life layers
            fisher_beta: EMA coefficient for Fisher scores
        """
        self.optimizer = optimizer
        self.model = model
        
        # Layer discovery
        self.life_layers: List[Union[LifeLinear, LifeConv2d]] = []
        self.evaluators: Dict[nn.Module, FisherImportanceEvaluator] = {}
        
        # Dependency maps for cascade synchronization
        self.chain_map: Dict[nn.Module, List[nn.Module]] = {}  # prev -> [next]
        self.bn_map: Dict[nn.Module, LifeBatchNorm2d] = {}     # conv -> bn
        self.adapter_map: Dict[nn.Module, nn.Module] = {}      # layer -> adapter
        
        # Mitosis tracker (optional, for differentiation monitoring)
        self.mitosis_tracker = None
        
        self._register_layers(model, fisher_beta)
        
    def _register_layers(self, model: nn.Module, beta: float) -> None:
        """Discover and register all sparse layers in the model."""
        for name, module in model.named_modules():
            if isinstance(module, (LifeLinear, LifeConv2d)):
                self.life_layers.append(module)
                self.evaluators[module] = FisherImportanceEvaluator(module, beta=beta)
    
    def chain_layers(self, prev_layer: nn.Module, next_layer: nn.Module) -> None:
        """
        Register layer dependency for cascade synchronization.
        
        When prev_layer is pruned/grown, next_layer's input dimension
        will be automatically synchronized.
        
        Args:
            prev_layer: The layer whose output changes
            next_layer: The layer whose input must be synchronized
        """
        if prev_layer not in self.chain_map:
            self.chain_map[prev_layer] = []
        if next_layer not in self.chain_map[prev_layer]:
            self.chain_map[prev_layer].append(next_layer)
        
    def register_bn(self, layer: nn.Module, bn: LifeBatchNorm2d) -> None:
        """Register a BatchNorm to synchronize with a conv layer."""
        self.bn_map[layer] = bn
        
    def register_adapter(self, layer: nn.Module, adapter: nn.Module) -> None:
        """Register an adapter/skip connection to synchronize."""
        self.adapter_map[layer] = adapter
        # Remove adapter's internal layers from independent evolution
        if hasattr(adapter, 'projection') and isinstance(adapter.projection, LifeConv2d):
            if adapter.projection in self.life_layers:
                self.life_layers.remove(adapter.projection)
                if adapter.projection in self.evaluators:
                    del self.evaluators[adapter.projection]
    
    def set_mitosis_tracker(self, tracker) -> None:
        """
        Set the mitosis tracker for differentiation monitoring.
        
        The tracker will automatically register mitosis pairs when
        neurons are grown, enabling DHI/EDHI monitoring.
        
        Args:
            tracker: MitosisTracker instance
        """
        self.mitosis_tracker = tracker
                
    # ========== Optimizer Interface ==========
    
    def zero_grad(self) -> None:
        """Clear gradients."""
        self.optimizer.zero_grad()
        
    def step(self) -> None:
        """Perform optimization step."""
        self.optimizer.step()
        
    # ========== Hook Management ==========
        
    def attach_hooks(self) -> None:
        """Attach Fisher score collection hooks to all layers."""
        for evaluator in self.evaluators.values():
            evaluator.attach()
            
    def detach_hooks(self) -> None:
        """Detach hooks to save memory during normal training."""
        for evaluator in self.evaluators.values():
            evaluator.detach()
            
    def reset_fisher_stats(self) -> None:
        """Reset accumulated Fisher scores (call after surgery)."""
        for evaluator in self.evaluators.values():
            evaluator.reset()

    # ========== Surgery Operations ==========
        
    def prune_global(
        self, 
        prune_ratio: float = 0.1,
        min_neurons: int = 8,  # FIX: 增加最小神经元数量，防止层退化
        min_keep_ratio: float = 0.1  # FIX: 每层至少保留 10% 的神经元
    ) -> Dict[str, Any]:
        """
        Perform global pruning across all layers.
        
        Uses normalized Fisher scores to select which neurons to prune,
        ensuring the least important neurons are removed first regardless
        of which layer they're in.
        
        Args:
            prune_ratio: Fraction of total neurons to prune
            min_neurons: Minimum neurons to keep per layer (default: 8)
            min_keep_ratio: Minimum fraction of neurons to keep per layer (default: 0.1)
            
        Returns:
            Statistics dictionary with pruning details
        """
        if prune_ratio <= 0:
            return {'total_pruned': 0}
            
        total_pruned = 0
        layer_stats = {}
        
        # 1. Collect and normalize scores
        all_scores = []
        layer_score_map = {}
        
        for layer in self.life_layers:
            # Skip tiny layers
            n_out = layer.out_features if isinstance(layer, LifeLinear) else layer.out_channels
            if n_out <= min_neurons:
                continue
            
            raw_score = self.evaluators[layer].get_score()
            
            # Normalize per layer for fair comparison
            norm = torch.norm(raw_score) + 1e-8
            normalized_score = raw_score / norm
            
            # Add tiny noise to break ties
            noise = torch.rand_like(normalized_score) * 1e-7
            normalized_score = normalized_score + noise
            
            layer_score_map[layer] = normalized_score
            all_scores.append(normalized_score)
        
        if not all_scores:
            return {'total_pruned': 0}
    
        # 2. Find global threshold
        flat_scores = torch.cat(all_scores)
        k = int(flat_scores.numel() * prune_ratio)
        
        if k == 0:
            return {'total_pruned': 0}
        
        threshold = torch.topk(flat_scores, k, largest=False).values.max()
        
        # 3. Apply pruning to each layer
        for i, layer in enumerate(self.life_layers):
            if layer not in layer_score_map:
                continue
            
            scores = layer_score_map[layer]
            n_current = layer.out_features if isinstance(layer, LifeLinear) else layer.out_channels
            
            # FIX: 计算该层的最小保留数量（综合 min_neurons 和 min_keep_ratio）
            min_keep_count = max(min_neurons, int(n_current * min_keep_ratio))
            
            # Determine which to keep
            keep_mask = scores >= threshold
            keep_indices = torch.nonzero(keep_mask).squeeze(1)
            
            # FIX: 确保至少保留 min_keep_count 个神经元
            if keep_indices.numel() < min_keep_count:
                # 保留分数最高的 min_keep_count 个神经元
                top_k = min(min_keep_count, n_current)
                keep_indices = torch.topk(scores, top_k).indices.sort().values
            
            # Only prune if there's actual change
            if keep_indices.numel() < n_current:
                # Prune the master layer
                if isinstance(layer, LifeConv2d):
                    layer.prune_out_channels(self.optimizer, keep_indices)
                else:
                    layer.prune_out_dim(self.optimizer, keep_indices)
                self.evaluators[layer].reset()
                
                # Sync BatchNorm
                if layer in self.bn_map:
                    self.bn_map[layer].prune_channels(keep_indices, self.optimizer)

                # Sync adapter
                if layer in self.adapter_map:
                    adapter = self.adapter_map[layer]
                    if hasattr(adapter, 'sync_prune_output'):
                        adapter.sync_prune_output(self.optimizer, keep_indices)
                
                # Sync successor layers (cascade)
                if layer in self.chain_map:
                    for next_layer in self.chain_map[layer]:
                        if isinstance(next_layer, LifeConv2d):
                            next_layer.prune_in_channels(self.optimizer, keep_indices)
                        elif isinstance(next_layer, LifeLinear):
                            next_layer.prune_in_dim(self.optimizer, keep_indices)
                
                # FIX: 统计代码移出 chain_map 检查块，确保所有层的剪枝都被正确计数
                pruned_count = n_current - keep_indices.numel()
                total_pruned += pruned_count
                layer_stats[f'layer_{i}'] = pruned_count
                    
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            
        return {'total_pruned': total_pruned, 'layer_details': layer_stats}

    def grow_global(
        self, 
        grow_ratio: float = 0.1, 
        max_neurons: int = 1000,
        use_mitosis: bool = True
    ) -> Dict[str, Any]:
        """
        Perform global growth across all layers.
        
        Args:
            grow_ratio: Fraction of current size to grow by
            max_neurons: Hard cap on neurons per layer
            use_mitosis: If True, use mitosis (split high-scoring neurons)
            
        Returns:
            Statistics dictionary with growth details
        """
        if grow_ratio <= 0:
            return {'total_grown': 0}
            
        total_grown = 0
        layer_stats = {}
        
        for i, layer in enumerate(self.life_layers):
            n_current = layer.out_features if isinstance(layer, LifeLinear) else layer.out_channels
            
            # Check hard cap
            if n_current >= max_neurons:
                continue
                
            n_new = max(1, int(n_current * grow_ratio))
            
            # Respect cap
            if n_current + n_new > max_neurons:
                n_new = max_neurons - n_current
                
            if n_new <= 0:
                continue
                
            # Select parents for mitosis
            parent_indices = None
            if use_mitosis:
                try:
                    raw_score = self.evaluators[layer].get_score()
                    if raw_score.numel() >= n_new:
                        parent_indices = torch.topk(raw_score, n_new).indices
                        parent_indices = parent_indices.to(layer.weight.device)
                except Exception:
                    parent_indices = None
            
            # Grow the master layer
            old_n_out = n_current
            if isinstance(layer, LifeConv2d):
                layer.grow_out_channels(self.optimizer, n_new, 
                                       strategy='mitosis' if parent_indices is not None else 'noise',
                                       parent_indices=parent_indices)
            else:
                layer.grow_out_dim(self.optimizer, n_new,
                                  strategy='mitosis' if parent_indices is not None else 'noise', 
                                  parent_indices=parent_indices)
            
            self.evaluators[layer].reset()
            
            # Register mitosis pairs with tracker if available
            if self.mitosis_tracker is not None and parent_indices is not None:
                for j, parent_idx in enumerate(parent_indices):
                    child_idx = old_n_out + j
                    self.mitosis_tracker.register_pair(
                        layer_idx=i,
                        parent_idx=parent_idx.item() if hasattr(parent_idx, 'item') else parent_idx,
                        child_idx=child_idx
                    )
            
            # Sync BatchNorm
            if layer in self.bn_map:
                self.bn_map[layer].grow_channels(n_new, self.optimizer)
                
            # Sync adapter
            if layer in self.adapter_map:
                adapter = self.adapter_map[layer]
                if hasattr(adapter, 'sync_grow_output'):
                    adapter.sync_grow_output(self.optimizer, n_new)
            
            # Sync successors
            if layer in self.chain_map:
                for next_layer in self.chain_map[layer]:
                    if isinstance(next_layer, LifeConv2d):
                        next_layer.grow_in_channels(self.optimizer, n_new,
                                                   strategy='mitosis' if parent_indices is not None else 'noise',
                                                   parent_indices=parent_indices)
                    else:
                        next_layer.grow_in_dim(self.optimizer, n_new,
                                              strategy='mitosis' if parent_indices is not None else 'noise',
                                              parent_indices=parent_indices)
            
            total_grown += n_new
            layer_stats[f'layer_{i}'] = n_new
             
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
             
        return {'total_grown': total_grown, 'layer_details': layer_stats}

    def get_model_stats(self) -> Dict[str, Any]:
        """
        Get current model statistics.
        
        Returns:
            Dictionary with neuron counts and layer info
        """
        stats = {
            'total_neurons': 0,
            'total_parameters': 0,
            'layers': []
        }
        
        for i, layer in enumerate(self.life_layers):
            if isinstance(layer, LifeLinear):
                n_out = layer.out_features
                n_params = layer.weight.numel()
                if layer.bias is not None:
                    n_params += layer.bias.numel()
                layer_info = {
                    'index': i,
                    'type': 'LifeLinear',
                    'in': layer.in_features,
                    'out': layer.out_features,
                    'params': n_params
                }
            else:
                n_out = layer.out_channels
                n_params = layer.weight.numel()
                if layer.bias is not None:
                    n_params += layer.bias.numel()
                layer_info = {
                    'index': i,
                    'type': 'LifeConv2d',
                    'in': layer.in_channels,
                    'out': layer.out_channels,
                    'kernel': layer.kernel_size,
                    'params': n_params
                }
            
            stats['total_neurons'] += n_out
            stats['total_parameters'] += n_params
            stats['layers'].append(layer_info)
        
        return stats

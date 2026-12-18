# -*- coding: utf-8 -*-
"""
LNN 进化包装器 - 兼容性模块
===========================

此模块为向后兼容保留。

建议直接使用 training.LNNTrainer 进行训练，
它内部会自动管理进化过程。

创建日期: 2025-12-25
"""

import warnings
import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Dict, List, Optional, Union

from .core import (
    UnifiedLifeConv2d, 
    UnifiedLifeLinear,
    SparseLifeConv2d,
    SparseLifeLinear,
    ConnectionImportanceEvaluator,
)


class SparseEvolutionaryWrapper:
    """
    稀疏进化包装器
    
    管理模型中所有进化层的进化操作。
    
    建议使用 training.LNNTrainer 代替直接使用此类。
    """
    
    def __init__(self, optimizer: Optimizer, model: nn.Module,
                 importance_beta: float = 0.99,
                 min_connections_ratio: float = 0.05,
                 min_filters: int = 8):
        self.optimizer = optimizer
        self.model = model
        self.importance_beta = importance_beta
        self.min_connections_ratio = min_connections_ratio
        self.min_filters = min_filters
        
        # 发现所有进化层
        self.evolution_layers: List[nn.Module] = []
        self._discover_layers(model)
        
        # 统计
        self.total_pruned_connections = 0
        self.total_grown_connections = 0
        self.total_pruned_neurons = 0
        self.total_grown_neurons = 0
    
    def _discover_layers(self, model: nn.Module):
        """发现所有进化层"""
        for module in model.modules():
            if isinstance(module, (UnifiedLifeConv2d, UnifiedLifeLinear,
                                   SparseLifeConv2d, SparseLifeLinear)):
                self.evolution_layers.append(module)
    
    def attach_hooks(self):
        """挂载重要性评估钩子"""
        for layer in self.evolution_layers:
            if hasattr(layer, 'attach_importance_hooks'):
                layer.attach_importance_hooks()
    
    def detach_hooks(self):
        """移除钩子"""
        for layer in self.evolution_layers:
            if hasattr(layer, 'detach_importance_hooks'):
                layer.detach_importance_hooks()
    
    @torch.no_grad()
    def evolve(self, prune_ratio: float = 0.1, grow_ratio: float = 0.05,
               filter_prune_ratio: float = 0.1, filter_grow_ratio: float = 0.05,
               enable_neuron_death: bool = True) -> Dict:
        """执行进化操作"""
        stats = {
            'total_pruned_connections': 0,
            'total_grown_connections': 0,
            'total_pruned_neurons': 0,
            'total_grown_neurons': 0,
            'layer_stats': [],
        }
        
        for layer in self.evolution_layers:
            if hasattr(layer, 'evolve'):
                layer_stats = layer.evolve(
                    self.optimizer,
                    filter_prune_ratio=filter_prune_ratio,
                    connection_prune_ratio=prune_ratio,
                    filter_grow_ratio=filter_grow_ratio,
                    connection_grow_ratio=grow_ratio,
                )
                stats['layer_stats'].append(layer_stats)
                stats['total_pruned_connections'] += layer_stats.get('pruned_connections', 0)
                stats['total_grown_connections'] += layer_stats.get('grown_connections', 0)
                stats['total_pruned_neurons'] += layer_stats.get('pruned_filters_active', 0) + \
                                                  layer_stats.get('pruned_filters_passive', 0)
                stats['total_grown_neurons'] += layer_stats.get('grown_filters', 0)
        
        self.total_pruned_connections += stats['total_pruned_connections']
        self.total_grown_connections += stats['total_grown_connections']
        self.total_pruned_neurons += stats['total_pruned_neurons']
        self.total_grown_neurons += stats['total_grown_neurons']
        
        return stats
    
    def get_summary(self) -> Dict:
        """获取进化总结"""
        return {
            'num_evolution_layers': len(self.evolution_layers),
            'total_pruned_connections': self.total_pruned_connections,
            'total_grown_connections': self.total_grown_connections,
            'total_pruned_neurons': self.total_pruned_neurons,
            'total_grown_neurons': self.total_grown_neurons,
        }


class HybridEvolutionaryWrapper(SparseEvolutionaryWrapper):
    """
    混合进化包装器 - SparseEvolutionaryWrapper 的别名
    
    [已废弃] 建议使用 SparseEvolutionaryWrapper 或 training.LNNTrainer
    """
    
    def __init__(self, *args, **kwargs):
        warnings.warn(
            "HybridEvolutionaryWrapper 已废弃，建议使用 SparseEvolutionaryWrapper。",
            DeprecationWarning,
            stacklevel=2
        )
        super().__init__(*args, **kwargs)


__all__ = [
    'SparseEvolutionaryWrapper',
    'HybridEvolutionaryWrapper',
    'ConnectionImportanceEvaluator',
]

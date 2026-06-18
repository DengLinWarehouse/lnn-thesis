# -*- coding: utf-8 -*-
"""
进化优化系统
============

支持神经元级和连接级剪枝的DPPHybrid 双粒度进化框架。

主要组件：
- EvolutionaryOptimizerWrapper: 进化优化器包装器
- DPPHybridEvolutionWrapper: DPPHybrid 进化包装器

注意：调度器已移至 schedulers 模块，请使用：
- schedulers.AdaptiveEvolutionScheduler

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import List, Dict, Optional

# 从 core 导入层
from .core import (
    DPPUnitLinear, DPPUnitConv2d, DPPUnitBatchNorm2d, DPPUnitAdapter,
    DPPConnectionLinear, DPPConnectionConv2d, DPPConnectionBatchNorm2d, DPPConnectionAdapter,
    DPPHybridConv2d, DPPHybridLinear, DPPHybridBatchNorm2d, DPPHybridAdapter,
    FisherImportanceEvaluator, ConnectionImportanceEvaluator,
)

# 从 blocks 导入
from .blocks import (
    DPPUnitBottleneck,
    DPPConnectionBottleneck,
    DPPHybridBottleneck,
)


class EvolutionaryOptimizerWrapper:
    """
    进化优化器包装器
    
    管理模型中所有进化层的进化操作。
    支持神经元级和连接级混合剪枝。
    
    Args:
        optimizer: 优化器
        model: 模型
        prune_ratio: 剪枝比例
        grow_ratio: 生长比例
        importance_beta: 重要性 EMA 系数
    """
    
    def __init__(self, optimizer: Optimizer, model: nn.Module, 
                 prune_ratio: float = 0.1, grow_ratio: float = 0.05,
                 importance_beta: float = 0.99):
        self.optimizer = optimizer
        self.model = model
        self.prune_ratio = prune_ratio
        self.grow_ratio = grow_ratio
        self.importance_beta = importance_beta
        
        # 发现所有进化层
        self.unit_layers = []
        self.connection_layers = []
        self.hybrid_layers = []
        self._discover_layers(model)
        
        # 层间依赖
        self.dependency_map: Dict[nn.Module, List[nn.Module]] = {}
        
        # 统计
        self.evolution_count = 0
        self.total_pruned = 0
        self.total_grown = 0
    
    def _discover_layers(self, model: nn.Module):
        """发现所有进化层"""
        for module in model.modules():
            # 神经元级进化层（排除DPPHybrid 实现，避免重复计数）
            if isinstance(module, (DPPUnitConv2d, DPPUnitLinear)) and not isinstance(
                module, (DPPHybridConv2d, DPPHybridLinear)
            ):
                self.unit_layers.append(module)
                continue

            # 连接级进化层（排除DPPHybrid 实现，避免重复计数）
            if isinstance(module, (DPPConnectionConv2d, DPPConnectionLinear)) and not isinstance(
                module, (DPPHybridConv2d, DPPHybridLinear)
            ):
                self.connection_layers.append(module)
                continue

            # DPPHybrid 双粒度进化层
            if isinstance(module, (DPPHybridConv2d, DPPHybridLinear)):
                self.hybrid_layers.append(module)
    
    def chain(self, prev_layer: nn.Module, next_layer: nn.Module):
        """建立层间依赖"""
        if prev_layer not in self.dependency_map:
            self.dependency_map[prev_layer] = []
        if next_layer not in self.dependency_map[prev_layer]:
            self.dependency_map[prev_layer].append(next_layer)
        
    def attach_hooks(self):
        """挂载重要性评估钩子"""
        for layer in self.unit_layers + self.connection_layers + self.hybrid_layers:
            if hasattr(layer, 'attach_importance_hooks'):
                layer.attach_importance_hooks()
            
    def detach_hooks(self):
        """移除钩子"""
        for layer in self.unit_layers + self.connection_layers + self.hybrid_layers:
            if hasattr(layer, 'detach_importance_hooks'):
                layer.detach_importance_hooks()
    
    @torch.no_grad()
    def evolve(self, prune_ratio: float = None, grow_ratio: float = None) -> Dict:
        """执行进化操作"""
        prune_ratio = prune_ratio or self.prune_ratio
        grow_ratio = grow_ratio or self.grow_ratio
        
        stats = {
            'unit': [],
            'connection': [],
            'hybrid': [],
            'total_pruned': 0,
            'total_grown': 0,
        }
        
        # 神经元级进化
        for layer in self.unit_layers:
            if hasattr(layer, 'evolve'):
                layer_stats = layer.evolve(self.optimizer, prune_ratio, grow_ratio)
                stats['unit'].append(layer_stats)
        
        # 连接级进化
        for layer in self.connection_layers:
            if hasattr(layer, 'evolve'):
                layer_stats = layer.evolve(self.optimizer, prune_ratio=prune_ratio, 
                                          grow_ratio=grow_ratio)
                stats['connection'].append(layer_stats)
        
        # DPPHybrid 双粒度进化
        for layer in self.hybrid_layers:
            if hasattr(layer, 'evolve'):
                layer_stats = layer.evolve(
                    self.optimizer,
                    connection_prune_ratio=prune_ratio,
                    filter_grow_ratio=grow_ratio,
                    connection_grow_ratio=grow_ratio,
                )
                stats['hybrid'].append(layer_stats)
        
        self.evolution_count += 1
        
        return stats
    
    def get_summary(self) -> Dict:
        """获取进化总结"""
        return {
            'num_unit_layers': len(self.unit_layers),
            'num_connection_layers': len(self.connection_layers),
            'num_hybrid_layers': len(self.hybrid_layers),
            'evolution_count': self.evolution_count,
            'total_pruned': self.total_pruned,
            'total_grown': self.total_grown,
        }


class DPPHybridEvolutionWrapper:
    """
    DPPHybrid 进化包装器
    
    专门用于管理DPPHybrid 双粒度进化模型（如 DPPHybridResNet50）的进化操作。
    
    Args:
        model: DPPHybrid 双粒度进化模型
        optimizer: 优化器
    """
    
    def __init__(self, model: nn.Module, optimizer: Optimizer):
        self.model = model
        self.optimizer = optimizer
        self.evolution_count = 0
    
    def attach_hooks(self):
        """挂载重要性评估钩子"""
        if hasattr(self.model, 'attach_importance_hooks'):
            self.model.attach_importance_hooks()
    
    def detach_hooks(self):
        """移除钩子"""
        if hasattr(self.model, 'detach_importance_hooks'):
            self.model.detach_importance_hooks()
    
    @torch.no_grad()
    def evolve(self, connection_prune_ratio: float = 0.1,
               filter_grow_ratio: float = 0.05,
               connection_grow_ratio: float = 0.05,
               target_filter_ratio: float = 0.05,
               target_prune_intensity: float = 0.9) -> Dict:
        """执行DPPHybrid 双粒度进化"""
        if hasattr(self.model, 'evolve'):
            stats = self.model.evolve(
                self.optimizer,
                connection_prune_ratio=connection_prune_ratio,
                filter_grow_ratio=filter_grow_ratio,
                connection_grow_ratio=connection_grow_ratio,
                target_filter_ratio=target_filter_ratio,
                target_prune_intensity=target_prune_intensity,
            )
        else:
            stats = {'error': 'Model does not support evolve method'}
        
        self.evolution_count += 1
        stats['evolution_count'] = self.evolution_count
        
        return stats
    
    def get_summary(self) -> Dict:
        """获取进化总结"""
        if hasattr(self.model, 'get_sparsity_stats'):
            sparsity_stats = self.model.get_sparsity_stats()
        else:
            sparsity_stats = {}
        
        return {
            'evolution_count': self.evolution_count,
            'sparsity_stats': sparsity_stats,
        }


__all__ = [
    'EvolutionaryOptimizerWrapper',
    'DPPHybridEvolutionWrapper',
]

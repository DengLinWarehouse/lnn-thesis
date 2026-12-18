# -*- coding: utf-8 -*-
"""
UnifiedLifeAdapter - 统一进化残差适配器
=======================================

用于ResNet残差连接的维度匹配。
支持被动同步（跟随主分支输出变化）+ 主动进化（连接级稀疏化）。

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Dict, Optional
import math

from .unified_life_conv import UnifiedLifeConv2d
from .unified_life_batchnorm import UnifiedLifeBatchNorm2d


class UnifiedLifeAdapter(nn.Module):
    """
    统一进化版残差适配器
    
    结构：1×1 UnifiedLifeConv + BN
    
    支持：
    - 被动同步：输出/输入维度跟随主分支变化
    - 主动进化：1×1 Conv内部连接级稀疏化
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        stride: 步长（用于下采样）
        use_bn: 是否使用BN层
    """
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1,
                 use_bn: bool = True):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.use_bn = use_bn
        
        self._original_in_channels = in_channels
        self._original_out_channels = out_channels
        
        # 1×1投影卷积
        self.projection = UnifiedLifeConv2d(
            in_channels, out_channels,
            kernel_size=1, stride=stride, padding=0,
            bias=not use_bn
        )
        
        # BN层
        if use_bn:
            self.bn = UnifiedLifeBatchNorm2d(out_channels)
        else:
            self.bn = None
        
        self._init_weights()
        self._sync_count = 0
    
    def _init_weights(self):
        """特殊初始化：如果是恒等映射则初始化为单位阵"""
        if self.in_channels == self.out_channels and self.stride == 1:
            indices = self.projection.connection_indices
            out_c = indices[0]
            in_c = indices[1]
            kh = indices[2]
            kw = indices[3]
            
            new_weights = torch.zeros_like(self.projection.connection_weights.data)
            diagonal_mask = (out_c == in_c) & (kh == 0) & (kw == 0)
            new_weights[diagonal_mask] = 1.0
            
            self.projection.connection_weights.data = new_weights
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.projection(x)
        if self.bn is not None:
            out = self.bn(out)
        return out
    
    @property
    def num_connections(self) -> int:
        return self.projection.num_connections
    
    @property
    def max_connections(self) -> int:
        return self.projection.max_connections
    
    @property
    def sparsity(self) -> float:
        return self.projection.sparsity
    
    @property
    def filter_sparsity(self) -> float:
        return 1.0 - (self.out_channels / self._original_out_channels)
    
    def attach_importance_hooks(self):
        self.projection.attach_importance_hooks()
    
    def detach_importance_hooks(self):
        self.projection.detach_importance_hooks()
    
    # ============================================================
    # 被动同步：输出维度
    # ============================================================
    
    @torch.no_grad()
    def sync_output_prune(self, optimizer: Optimizer, 
                          keep_indices: torch.Tensor) -> int:
        """同步输出维度剪枝"""
        if keep_indices.numel() >= self.out_channels:
            return 0
        
        n_prune = self.out_channels - keep_indices.numel()
        
        self.projection._prune_filters_by_indices(optimizer, keep_indices)
        
        if self.bn is not None:
            self.bn.sync_prune(optimizer, keep_indices)
        
        old_out = self.out_channels
        self.out_channels = self.projection.out_channels
        
        self._sync_count += 1
        
        return n_prune
    
    @torch.no_grad()
    def sync_output_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """同步输出维度生长"""
        if n_new <= 0:
            return 0
        
        old_out = self.out_channels
        
        # 使用随机策略生长
        actual_grown = self.projection.grow_filters(optimizer, n_new, strategy='random')
        
        if self.bn is not None:
            self.bn.sync_grow(optimizer, actual_grown)
        
        self.out_channels = self.projection.out_channels
        self._sync_count += 1
        
        return actual_grown
    
    # ============================================================
    # 被动同步：输入维度
    # ============================================================
    
    @torch.no_grad()
    def sync_input_prune(self, optimizer: Optimizer, 
                         keep_indices: torch.Tensor) -> int:
        """同步输入维度剪枝"""
        if keep_indices.numel() >= self.in_channels:
            return 0
        
        old_in = self.in_channels
        num_removed = self.projection.prune_in_channels(optimizer, keep_indices)
        self.in_channels = self.projection.in_channels
        
        self._sync_count += 1
        
        return num_removed
    
    @torch.no_grad()
    def sync_input_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """同步输入维度生长"""
        if n_new <= 0:
            return 0
        
        old_in = self.in_channels
        num_added = self.projection.grow_in_channels(optimizer, n_new)
        self.in_channels = self.projection.in_channels
        
        self._sync_count += 1
        
        return num_added
    
    # ============================================================
    # 主动进化：连接级稀疏化
    # ============================================================
    
    @torch.no_grad()
    def evolve_connections(self, optimizer: Optimizer,
                          prune_ratio: float = 0.1,
                          grow_ratio: float = 0.05) -> Dict:
        """主动连接级进化"""
        stats = {
            'before_connections': self.projection.num_connections,
            'pruned': 0,
            'grown': 0,
        }
        
        if prune_ratio > 0:
            stats['pruned'] = self.projection.prune_connections(optimizer, prune_ratio)
        
        if grow_ratio > 0 and stats['pruned'] > 0:
            n_grow = max(1, int(stats['pruned'] * grow_ratio))
            stats['grown'] = self.projection.grow_connections(optimizer, n_grow)
        
        stats['after_connections'] = self.projection.num_connections
        stats['sparsity'] = self.projection.sparsity
        
        return stats
    
    def get_stats(self) -> Dict:
        stats = {
            'in_channels': self.in_channels,
            'out_channels': self.out_channels,
            'original_in': self._original_in_channels,
            'original_out': self._original_out_channels,
            'stride': self.stride,
            'use_bn': self.use_bn,
            'num_connections': self.num_connections,
            'max_connections': self.max_connections,
            'connection_sparsity': f'{self.sparsity:.1%}',
            'filter_sparsity': f'{self.filter_sparsity:.1%}',
            'sync_count': self._sync_count,
        }
        
        if self.bn is not None:
            stats['bn_stats'] = self.bn.get_stats()
        
        return stats
    
    def extra_repr(self) -> str:
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'stride={self.stride}, connections={self.num_connections}, '
                f'sparsity={self.sparsity:.1%}, use_bn={self.use_bn}')


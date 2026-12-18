# -*- coding: utf-8 -*-
"""
DPPUnitBottleneck - 神经元级进化 Bottleneck 块
============================================

ResNet-50/101/152 的核心构建块，支持Filter级剪枝与生长。

结构：
  - conv1: 1×1 降维
  - conv2: 3×3 卷积
  - conv3: 1×1 升维
  - downsample/adapter: 残差连接适配

进化策略：
  - mid_channels (conv1.out/conv2.in/out/conv3.in) 自由进化
  - 输入输出通道被动跟随上下游

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Optional, Dict, Tuple

from ..core import DPPUnitConv2d, DPPUnitBatchNorm2d, DPPUnitAdapter


class DPPUnitBottleneck(nn.Module):
    """
    神经元级进化 Bottleneck 块
    
    标准 Bottleneck：
        identity
            |
            v
        -> conv1 (1×1, 降维) -> bn1 -> relu
        -> conv2 (3×3)       -> bn2 -> relu  
        -> conv3 (1×1, 升维) -> bn3
            |
            + (残差连接)
            |
            v
          relu
    
    Args:
        in_channels: 输入通道数
        mid_channels: 中间层通道数
        out_channels: 输出通道数
        stride: 步长（用于下采样）
        groups: 分组卷积组数
        base_width: 基准宽度
    """
    
    expansion = 4
    
    def __init__(
        self,
        in_channels: int,
        mid_channels: int,
        out_channels: int,
        stride: int = 1,
        groups: int = 1,
        base_width: int = 64
    ):
        super().__init__()
        
        # 记录原始维度
        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.out_channels = out_channels
        self._original_mid_channels = mid_channels
        self.stride = stride
        self.groups = groups
        self.base_width = base_width
        
        # 宽度计算
        width = int(mid_channels * (base_width / 64.0)) * groups
        
        # conv1: 1×1 降维
        self.conv1 = DPPUnitConv2d(in_channels, width, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = DPPUnitBatchNorm2d(width)
        
        # conv2: 3×3 卷积
        self.conv2 = DPPUnitConv2d(width, width, kernel_size=3, stride=stride, 
                                 padding=1, groups=groups, bias=False)
        self.bn2 = DPPUnitBatchNorm2d(width)
        
        # conv3: 1×1 升维
        self.conv3 = DPPUnitConv2d(width, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = DPPUnitBatchNorm2d(out_channels)
        
        # 残差适配器
        if stride != 1 or in_channels != out_channels:
            self.downsample = DPPUnitAdapter(in_channels, out_channels, stride=stride, use_bn=True)
        else:
            self.downsample = None
        
        self.relu = nn.ReLU(inplace=True)
        
        # 内部通道数跟踪
        self._width = width
        
        # 进化统计
        self._evolution_count = 0
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out = out + identity
        out = self.relu(out)
        
        return out
    
    def attach_importance_hooks(self):
        """挂载所有卷积层的重要性钩子"""
        self.conv1.attach_importance_hooks()
        self.conv2.attach_importance_hooks()
        self.conv3.attach_importance_hooks()
    
    def detach_importance_hooks(self):
        """移除所有钩子"""
        self.conv1.detach_importance_hooks()
        self.conv2.detach_importance_hooks()
        self.conv3.detach_importance_hooks()
    
    # ============================================================
    # 中间通道进化（主动）
    # ============================================================
    
    @torch.no_grad()
    def evolve_mid_channels(self, optimizer: Optimizer,
                            prune_ratio: float = 0.1,
                            grow_ratio: float = 0.05,
                            min_filters: int = 1) -> Dict:
        """
        进化中间层通道数
        
        mid_channels 控制：
        - conv1.out_channels
        - conv2.in_channels / conv2.out_channels
        - conv3.in_channels
        """
        stats = {
            'before_mid': self.conv1.out_channels,
            'pruned': 0,
            'grown': 0,
        }
        
        # 基于conv2输出的重要性进行剪枝
        if prune_ratio > 0 and self.conv2.out_channels > min_filters:
            importance = self.conv2.get_importance_scores()
            n_prune = max(1, int(self.conv2.out_channels * prune_ratio))
            n_keep = max(min_filters, self.conv2.out_channels - n_prune)
            
            _, keep_indices = torch.topk(importance, n_keep, largest=True)
            keep_indices = keep_indices.sort().values
            
            # 级联剪枝
            self.conv1.prune_out_channels(optimizer, keep_indices)
            self.bn1.sync_prune(optimizer, keep_indices)
            self.conv2.prune_in_channels(optimizer, keep_indices)
            self.conv2.prune_out_channels(optimizer, keep_indices)
            self.bn2.sync_prune(optimizer, keep_indices)
            self.conv3.prune_in_channels(optimizer, keep_indices)
            
            stats['pruned'] = n_prune
        
        # 生长
        if grow_ratio > 0 and stats['pruned'] > 0:
            n_grow = max(1, int(stats['pruned'] * grow_ratio))
            
            old_mid = self.conv1.out_channels
            
            # 级联生长
            self.conv1.grow_out_channels(optimizer, n_grow)
            new_mid = self.conv1.out_channels
            actual_grown = new_mid - old_mid
            
            self.bn1.sync_grow(optimizer, actual_grown)
            self.conv2.grow_in_channels(optimizer, actual_grown)
            self.conv2.grow_out_channels(optimizer, actual_grown)
            self.bn2.sync_grow(optimizer, actual_grown)
            self.conv3.grow_in_channels(optimizer, actual_grown)
            
            stats['grown'] = actual_grown
        
        self.mid_channels = self.conv1.out_channels
        self._width = self.mid_channels
        stats['after_mid'] = self.mid_channels
        
        self._evolution_count += 1
        
        return stats
    
    # ============================================================
    # 输入/输出通道同步（被动）
    # ============================================================
    
    @torch.no_grad()
    def sync_input_prune(self, optimizer: Optimizer, 
                         keep_indices: torch.Tensor) -> int:
        """被动同步输入通道剪枝"""
        old_in = self.in_channels
        
        self.conv1.prune_in_channels(optimizer, keep_indices)
        
        if self.downsample is not None:
            self.downsample.sync_input_prune(optimizer, keep_indices)
        
        self.in_channels = self.conv1.in_channels
        
        return old_in - self.in_channels
    
    @torch.no_grad()
    def sync_input_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """被动同步输入通道生长"""
        old_in = self.in_channels
        
        self.conv1.grow_in_channels(optimizer, n_new)
        
        if self.downsample is not None:
            self.downsample.sync_input_grow(optimizer, n_new)
        
        self.in_channels = self.conv1.in_channels
        
        return self.in_channels - old_in
    
    @torch.no_grad()
    def sync_output_prune(self, optimizer: Optimizer, 
                          keep_indices: torch.Tensor) -> int:
        """被动同步输出通道剪枝"""
        old_out = self.out_channels
        
        self.conv3.prune_out_channels(optimizer, keep_indices)
        self.bn3.sync_prune(optimizer, keep_indices)
        
        if self.downsample is not None:
            self.downsample.sync_output_prune(optimizer, keep_indices)
        
        self.out_channels = self.conv3.out_channels
        
        return old_out - self.out_channels
    
    @torch.no_grad()
    def sync_output_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """被动同步输出通道生长"""
        old_out = self.out_channels
        
        self.conv3.grow_out_channels(optimizer, n_new)
        self.bn3.sync_grow(optimizer, n_new)
        
        if self.downsample is not None:
            self.downsample.sync_output_grow(optimizer, n_new)
        
        self.out_channels = self.conv3.out_channels
        
        return self.out_channels - old_out
    
    # ============================================================
    # 完整进化接口
    # ============================================================
    
    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               prune_ratio: float = 0.1,
               grow_ratio: float = 0.05,
               min_filters: int = 1) -> Dict:
        """完整进化接口"""
        return self.evolve_mid_channels(optimizer, prune_ratio, grow_ratio, min_filters=min_filters)
    
    def get_stats(self) -> Dict:
        return {
            'in_channels': self.in_channels,
            'mid_channels': self.mid_channels,
            'out_channels': self.out_channels,
            'original_mid': self._original_mid_channels,
            'stride': self.stride,
            'has_downsample': self.downsample is not None,
            'conv1_stats': self.conv1.get_stats(),
            'conv2_stats': self.conv2.get_stats(),
            'conv3_stats': self.conv3.get_stats(),
            'evolution_count': self._evolution_count,
        }
    
    def extra_repr(self) -> str:
        return (f'in={self.in_channels}, mid={self.mid_channels}, out={self.out_channels}, '
                f'stride={self.stride}, downsample={self.downsample is not None}')


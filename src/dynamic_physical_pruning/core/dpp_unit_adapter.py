# -*- coding: utf-8 -*-
"""
DPPUnitAdapter - 神经元级进化残差适配器
====================================

用于ResNet残差连接的维度匹配，支持神经元级同步。

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Dict, Optional

from .dpp_unit_conv import DPPUnitConv2d
from .dpp_unit_batchnorm import DPPUnitBatchNorm2d


class DPPUnitAdapter(nn.Module):
    """
    神经元级进化残差适配器
    
    结构：1×1 Conv + BN
    
    用于ResNet Bottleneck的跳跃连接维度匹配。
    支持被动同步（跟随主分支输出变化）。
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        stride: 步长（用于下采样）
    """
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, use_bn: bool = True):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.use_bn = use_bn
        
        self._original_in_channels = in_channels
        self._original_out_channels = out_channels
        
        # 1×1投影卷积
        self.conv = DPPUnitConv2d(
            in_channels, out_channels,
            kernel_size=1, stride=stride, padding=0, bias=False
        )
        
        # 批归一化
        if use_bn:
            self.bn = DPPUnitBatchNorm2d(out_channels)
        else:
            self.bn = None
        
        self._sync_count = 0
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        out = self.conv(x)
        if self.bn is not None:
            out = self.bn(out)
        return out
    
    @property
    def filter_sparsity(self) -> float:
        """Filter稀疏度"""
        return 1.0 - (self.out_channels / self._original_out_channels)
    
    def attach_importance_hooks(self):
        """挂载重要性评估钩子"""
        self.conv.attach_importance_hooks()
    
    def detach_importance_hooks(self):
        """移除重要性评估钩子"""
        self.conv.detach_importance_hooks()
    
    @torch.no_grad()
    def sync_output_prune(self, optimizer: Optimizer, 
                          keep_indices: torch.Tensor) -> int:
        """
        同步输出维度剪枝
        
        当主分支最后一个Conv剪枝后调用。
        
        Args:
            optimizer: 优化器
            keep_indices: 保留的输出通道索引
            
        Returns:
            剪除的Filter数
        """
        if keep_indices.numel() >= self.out_channels:
            return 0
        
        n_prune = self.out_channels - keep_indices.numel()
        
        # 剪枝Conv输出
        self.conv._prune_filters_by_indices(optimizer, keep_indices)
        
        # 同步BN
        if self.bn is not None:
            self.bn.sync_prune(optimizer, keep_indices)
        
        self.out_channels = self.conv.out_channels
        self._sync_count += 1
        
        return n_prune
    
    @torch.no_grad()
    def sync_output_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """
        同步输出维度生长
        
        当主分支最后一个Conv生长后调用。
        
        Args:
            optimizer: 优化器
            n_new: 新增的通道数
            
        Returns:
            实际新增的Filter数
        """
        if n_new <= 0:
            return 0
        
        # 使用随机策略生长（Adapter不需要继承主分支的权重结构）
        actual = self.conv.grow_filters(optimizer, n_new, strategy='random')
        
        # 同步BN
        if self.bn is not None:
            self.bn.sync_grow(optimizer, actual)
        
        self.out_channels = self.conv.out_channels
        self._sync_count += 1
        
        return actual
    
    @torch.no_grad()
    def sync_input_prune(self, optimizer: Optimizer,
                         keep_indices: torch.Tensor) -> int:
        """
        同步输入维度剪枝
        
        当前置层输出变化时调用。
        
        Args:
            optimizer: 优化器
            keep_indices: 保留的输入通道索引
            
        Returns:
            删除的通道数
        """
        if keep_indices.numel() >= self.in_channels:
            return 0
        
        n_prune = self.conv.prune_in_channels(optimizer, keep_indices)
        self.in_channels = self.conv.in_channels
        self._sync_count += 1
        
        return n_prune
    
    @torch.no_grad()
    def sync_input_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """
        同步输入维度生长
        
        Args:
            optimizer: 优化器
            n_new: 新增的输入通道数
            
        Returns:
            新增的通道数
        """
        if n_new <= 0:
            return 0
        
        n_added = self.conv.grow_in_channels(optimizer, n_new)
        self.in_channels = self.conv.in_channels
        self._sync_count += 1
        
        return n_added
    
    def get_stats(self) -> Dict:
        """获取层统计信息"""
        return {
            'in_channels': self.in_channels,
            'out_channels': self.out_channels,
            'stride': self.stride,
            'filter_sparsity': f'{self.filter_sparsity:.1%}',
            'sync_count': self._sync_count,
            'conv_stats': self.conv.get_stats(),
            'bn_stats': self.bn.get_stats(),
        }

    def extra_repr(self) -> str:
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'stride={self.stride}, sparsity={self.filter_sparsity:.1%}')


# -*- coding: utf-8 -*-
"""
DPPUnitBatchNorm2d - 神经元级进化批归一化层
========================================

被动同步层：跟随前置Conv层的维度变化。

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Dict

from .optimizer_utils import OptimizerPatcher


class DPPUnitBatchNorm2d(nn.BatchNorm2d):
    """
    神经元级进化批归一化层
    
    作为被动同步层，跟随前置Conv层的Filter变化。
    
    Args:
        num_features: 特征数（通道数）
        eps: 数值稳定性参数
        momentum: 移动平均的动量
        affine: 是否学习仿射变换参数
        track_running_stats: 是否跟踪运行时统计量
    """
    
    def __init__(self, num_features: int, eps: float = 1e-5, 
                 momentum: float = 0.1, affine: bool = True,
                 track_running_stats: bool = True):
        super().__init__(num_features, eps, momentum, affine, track_running_stats)
        
        self._original_features = num_features
        self._sync_count = 0
    
    @property
    def channel_sparsity(self) -> float:
        """通道稀疏度"""
        return 1.0 - (self.num_features / self._original_features)
    
    @torch.no_grad()
    def sync_prune(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """
        同步剪枝（被动触发）
        
        当前置Conv剪枝Filter后调用。
        
        Args:
            optimizer: 优化器
            keep_indices: 保留的通道索引
            
        Returns:
            剪除的通道数
        """
        if keep_indices.numel() >= self.num_features:
            return 0
        
        n_prune = self.num_features - keep_indices.numel()
        device = self.weight.device if self.affine else self.running_mean.device
        keep_indices = keep_indices.to(device)
        
        # 剪枝可训练参数
        if self.affine:
            old_weight = self.weight
            old_bias = self.bias
            
            new_weight = nn.Parameter(old_weight.data[keep_indices].clone())
            new_bias = nn.Parameter(old_bias.data[keep_indices].clone())
            
            # 迁移优化器状态
            self._migrate_param_state(optimizer, old_weight, new_weight, keep_indices)
            self._migrate_param_state(optimizer, old_bias, new_bias, keep_indices)
            
            self.weight = new_weight
            self.bias = new_bias
        
        # 剪枝运行时统计量
        if self.track_running_stats:
            self.running_mean = self.running_mean[keep_indices].clone()
            self.running_var = self.running_var[keep_indices].clone()
        
        # 更新维度
        old_features = self.num_features
        self.num_features = keep_indices.numel()
        
        self._sync_count += 1
        
        return n_prune
    
    @torch.no_grad()
    def sync_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """
        同步生长（被动触发）
        
        当前置Conv生长Filter后调用。
        
        Args:
            optimizer: 优化器
            n_new: 新增的通道数
            
        Returns:
            实际新增的通道数
        """
        if n_new <= 0:
            return 0
        
        device = self.weight.device if self.affine else self.running_mean.device
        
        # 扩展可训练参数
        if self.affine:
            old_weight = self.weight
            old_bias = self.bias
            
            # 新通道初始化: weight=1, bias=0
            ext_weight = torch.ones(n_new, device=device, dtype=old_weight.dtype)
            ext_bias = torch.zeros(n_new, device=device, dtype=old_bias.dtype)
            
            new_weight = nn.Parameter(torch.cat([old_weight.data, ext_weight]))
            new_bias = nn.Parameter(torch.cat([old_bias.data, ext_bias]))
            
            self._grow_param_state(optimizer, old_weight, new_weight, n_new)
            self._grow_param_state(optimizer, old_bias, new_bias, n_new)
            
            self.weight = new_weight
            self.bias = new_bias
        
        # 扩展运行时统计量
        if self.track_running_stats:
            ext_mean = torch.zeros(n_new, device=device, dtype=self.running_mean.dtype)
            ext_var = torch.ones(n_new, device=device, dtype=self.running_var.dtype)
            
            self.running_mean = torch.cat([self.running_mean, ext_mean])
            self.running_var = torch.cat([self.running_var, ext_var])
        
        self.num_features += n_new
        self._sync_count += 1
        
        return n_new
    
    def _migrate_param_state(self, optimizer: Optimizer,
                             old_param: nn.Parameter, new_param: nn.Parameter,
                             keep_indices: torch.Tensor):
        """迁移优化器状态"""
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_param:
                    group['params'][i] = new_param
                    break
        
        if old_param not in optimizer.state:
            return
        
        old_state = optimizer.state[old_param]
        new_state = {}
        
        for key, value in old_state.items():
            if isinstance(value, torch.Tensor) and value.shape == old_param.shape:
                new_state[key] = value[keep_indices].clone()
            else:
                new_state[key] = value
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    def _grow_param_state(self, optimizer: Optimizer,
                          old_param: nn.Parameter, new_param: nn.Parameter,
                          n_new: int):
        """扩展优化器状态"""
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_param:
                    group['params'][i] = new_param
                    break
        
        if old_param not in optimizer.state:
            return
        
        old_state = optimizer.state[old_param]
        new_state = {}
        device = new_param.device
        
        for key, value in old_state.items():
            if isinstance(value, torch.Tensor) and value.shape == old_param.shape:
                if 'exp_avg' in key:
                    ext = torch.zeros(n_new, device=device, dtype=value.dtype)
                elif 'exp_avg_sq' in key:
                    avg_val = value.mean().item()
                    ext = torch.full((n_new,), avg_val, device=device, dtype=value.dtype)
                else:
                    ext = torch.zeros(n_new, device=device, dtype=value.dtype)
                new_state[key] = torch.cat([value, ext])
            else:
                new_state[key] = value
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    def reset_running_stats(self):
        """重置运行时统计量"""
        if self.track_running_stats:
            self.running_mean.zero_()
            self.running_var.fill_(1)
            self.num_batches_tracked.zero_()
    
    def get_stats(self) -> Dict:
        """获取层统计信息"""
        return {
            'num_features': self.num_features,
            'original_features': self._original_features,
            'channel_sparsity': f'{self.channel_sparsity:.1%}',
            'sync_count': self._sync_count,
        }

    def extra_repr(self) -> str:
        return (f'{self.num_features}, eps={self.eps}, momentum={self.momentum}, '
                f'affine={self.affine}, track_running_stats={self.track_running_stats}, '
                f'sparsity={self.channel_sparsity:.1%}')


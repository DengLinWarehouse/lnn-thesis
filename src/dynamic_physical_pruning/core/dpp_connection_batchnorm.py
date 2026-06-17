# -*- coding: utf-8 -*-
"""
DPPConnectionBatchNorm2d - 连接级进化批归一化层
============================================

配合 DPPConnectionConv2d 使用的动态批归一化层。
当连接级剪枝导致某些滤波器"死亡"时，同步删除 BN 的对应通道。

核心特性：
1. 支持通道级剪枝（当滤波器死亡时触发）
2. 支持通道级生长（当添加新滤波器时触发）
3. 自动优化器状态迁移

与 DPPUnitBatchNorm2d 的区别：
- DPPUnitBatchNorm2d 配合神经元级剪枝（DPPUnitConv2d）
- DPPConnectionBatchNorm2d 配合连接级剪枝（DPPConnectionConv2d）

创建日期: 2025-12-25
更新日期: 2025-12-30 (完整实现通道同步)
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Dict, Optional

from .optimizer_utils import OptimizerPatcher


class DPPConnectionBatchNorm2d(nn.BatchNorm2d):
    """
    连接级进化批归一化层 - 配合 DPPConnectionConv2d 使用
    
    当 DPPConnectionConv2d 的某个滤波器的所有连接都被删除（死亡滤波器）时，
    本层需要同步删除对应的 BN 通道。
    
    注意：BN 层本身没有"连接"概念，其参数是按通道的 scale 和 bias。
    因此 BN 的剪枝/生长是通道级的，而非连接级。
    
    Args:
        num_features: 特征数（通道数）
        eps: 数值稳定性参数
        momentum: 移动平均的动量
        affine: 是否学习仿射变换参数
        track_running_stats: 是否跟踪运行时统计量
    """
    
    def __init__(
        self, 
        num_features: int, 
        eps: float = 1e-5, 
        momentum: float = 0.1, 
        affine: bool = True, 
        track_running_stats: bool = True
    ):
        super().__init__(num_features, eps, momentum, affine, track_running_stats)
        
        # 记录原始通道数（用于统计）
        self._original_num_features = num_features
        self._sync_count = 0
    
    @property
    def sparsity(self) -> float:
        """通道稀疏度 = 1 - (当前通道数 / 原始通道数)"""
        return 1.0 - (self.num_features / self._original_num_features)
    
    @property
    def channel_sparsity(self) -> float:
        """通道稀疏度（别名，兼容 DPPUnitBatchNorm2d）"""
        return self.sparsity
    
    # ============================================================
    # 连接级专属同步方法（供 DPPConnectionAdapter 等调用）
    # ============================================================
    
    @torch.no_grad()
    def sync_prune_channels(self, keep_indices: torch.Tensor, optimizer: Optimizer) -> int:
        """
        同步通道剪枝 - 当关联的 DPPConnectionConv2d 删除死亡滤波器时调用
        
        Args:
            keep_indices: 要保留的通道索引（与 Conv 的存活滤波器索引一致）
            optimizer: 优化器（用于状态迁移）
            
        Returns:
            剪除的通道数
        """
        if keep_indices.numel() == self.num_features:
            return 0  # 无需剪枝
        
        if keep_indices.numel() == 0:
            print("[DPPConnectionBatchNorm2d] 警告：尝试删除所有通道，保留第一个")
            keep_indices = torch.tensor([0], dtype=torch.long)
        
        device = self.weight.device if self.affine else self.running_mean.device
        keep_indices = keep_indices.to(device)
        
        old_num_features = self.num_features
        new_num_features = keep_indices.numel()
        
        # 1. 剪枝可学习参数 (Affine: weight, bias)
        if self.affine:
            old_weight = self.weight
            old_bias = self.bias
            
            new_weight_data = old_weight.data.index_select(0, keep_indices).clone()
            new_bias_data = old_bias.data.index_select(0, keep_indices).clone()
            
            self.num_features = new_num_features
            self.weight = nn.Parameter(new_weight_data)
            self.bias = nn.Parameter(new_bias_data)
            
            # 优化器状态迁移
            OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=0)
            OptimizerPatcher.patch_optimizer(optimizer, old_bias, self.bias, keep_indices, dim=0)
            
            del old_weight, old_bias
        else:
            self.num_features = new_num_features
        
        # 2. 剪枝运行统计量 (running_mean, running_var)
        if self.track_running_stats:
            self.running_mean = self.running_mean.index_select(0, keep_indices).clone()
            self.running_var = self.running_var.index_select(0, keep_indices).clone()
            # num_batches_tracked 保持不变
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self._sync_count += 1
        n_pruned = old_num_features - new_num_features
        
        return n_pruned
    
    @torch.no_grad()
    def sync_grow_channels(self, n_new: int, optimizer: Optimizer) -> int:
        """
        同步通道生长 - 当关联的 DPPConnectionConv2d 添加新滤波器时调用
        
        Args:
            n_new: 新增的通道数
            optimizer: 优化器（用于状态迁移）
            
        Returns:
            实际新增的通道数
        """
        if n_new <= 0:
            return 0
        
        device = self.weight.device if self.affine else self.running_mean.device
        old_num_features = self.num_features
        
        # 1. 生长可学习参数
        if self.affine:
            old_weight = self.weight
            old_bias = self.bias
            
            # 新通道初始化：
            # - weight (scale): 1.0 (保持方差不变)
            # - bias (shift): 0.0
            ext_weight = torch.ones(n_new, device=device, dtype=old_weight.dtype)
            ext_bias = torch.zeros(n_new, device=device, dtype=old_bias.dtype)
            
            new_weight_data = torch.cat([old_weight.data, ext_weight], dim=0)
            new_bias_data = torch.cat([old_bias.data, ext_bias], dim=0)
            
            self.num_features += n_new
            self.weight = nn.Parameter(new_weight_data)
            self.bias = nn.Parameter(new_bias_data)
            
            # 优化器状态迁移 (Growth)
            OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=0)
            OptimizerPatcher.patch_optimizer_growth(optimizer, old_bias, self.bias, n_new, dim=0)
            
            del old_weight, old_bias
        else:
            self.num_features += n_new
        
        # 2. 生长运行统计量
        if self.track_running_stats:
            # 新通道初始化：
            # - running_mean: 0.0 (假设数据已归一化)
            # - running_var: 1.0
            ext_mean = torch.zeros(n_new, device=device, dtype=self.running_mean.dtype)
            ext_var = torch.ones(n_new, device=device, dtype=self.running_var.dtype)
            
            self.running_mean = torch.cat([self.running_mean, ext_mean], dim=0)
            self.running_var = torch.cat([self.running_var, ext_var], dim=0)
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        
        self._sync_count += 1
        
        return n_new
    
    # ============================================================
    # 兼容 DPPUnitBatchNorm2d 的同步方法（供通用代码调用）
    # ============================================================
    
    @torch.no_grad()
    def sync_prune(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """
        同步剪枝（兼容 DPPUnitBatchNorm2d 接口）
        
        注意：参数顺序与 sync_prune_channels 不同！
        - sync_prune(optimizer, keep_indices) - DPPUnitBatchNorm2d 风格
        - sync_prune_channels(keep_indices, optimizer) - 连接级专属风格
        
        Args:
            optimizer: 优化器
            keep_indices: 保留的通道索引
            
        Returns:
            剪除的通道数
        """
        return self.sync_prune_channels(keep_indices, optimizer)
    
    @torch.no_grad()
    def sync_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """
        同步生长（兼容 DPPUnitBatchNorm2d 接口）
        
        Args:
            optimizer: 优化器
            n_new: 新增的通道数
            
        Returns:
            实际新增的通道数
        """
        return self.sync_grow_channels(n_new, optimizer)
    
    # ============================================================
    # 统计与调试
    # ============================================================
    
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
            'original_features': self._original_num_features,
            'channel_sparsity': f'{self.channel_sparsity:.1%}',
            'sync_count': self._sync_count,
            'affine': self.affine,
            'track_running_stats': self.track_running_stats,
        }
    
    def extra_repr(self) -> str:
        return (f'{self.num_features}, eps={self.eps}, momentum={self.momentum}, '
                f'affine={self.affine}, track_running_stats={self.track_running_stats}, '
                f'channel_sparsity={self.channel_sparsity:.1%}')

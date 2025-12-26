"""
SparseLifeBatchNorm2d - 配合连接级稀疏层使用的动态批归一化
================================================================

用于配合 SparseLifeConv2d 使用，当连接级剪枝导致某些滤波器"死亡"时，
同步删除 BN 的对应通道。

核心特性：
1. 支持通道级剪枝（当滤波器死亡时触发）
2. 支持通道级生长（当添加新滤波器时触发）
3. 自动优化器状态迁移

创建日期: 2025-12-18
版本: v1.0
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Optional

from src.core.optimizer_patch import OptimizerPatcher


class SparseLifeBatchNorm2d(nn.BatchNorm2d):
    """
    稀疏生命批归一化层 - 配合 SparseLifeConv2d 使用
    
    与 LifeBatchNorm2d 的区别：
    - LifeBatchNorm2d 配合神经元级剪枝（LifeConv2d）
    - SparseLifeBatchNorm2d 配合连接级剪枝（SparseLifeConv2d）
    
    当 SparseLifeConv2d 的某个滤波器的所有连接都被删除（死亡滤波器）时，
    本层需要同步删除对应的 BN 通道。
    
    注意：BN 层本身没有"连接"概念，其参数是按通道的 scale 和 bias。
    因此 BN 的剪枝/生长是通道级的，而非连接级。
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
        
    @property
    def sparsity(self) -> float:
        """通道稀疏度 = 1 - (当前通道数 / 原始通道数)"""
        return 1.0 - (self.num_features / self._original_num_features)
    
    @torch.no_grad()
    def sync_prune_channels(self, keep_indices: torch.Tensor, optimizer: Optimizer):
        """
        同步通道剪枝 - 当关联的 SparseLifeConv2d 删除死亡滤波器时调用
        
        Args:
            keep_indices: 要保留的通道索引（与 Conv 的存活滤波器索引一致）
            optimizer: 优化器（用于状态迁移）
        """
        if keep_indices.numel() == self.num_features:
            return  # 无需剪枝
        
        if keep_indices.numel() == 0:
            print("[SparseLifeBatchNorm2d] 警告：尝试删除所有通道，保留第一个")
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
        
        torch.cuda.empty_cache()
        
        print(f"[SparseLifeBatchNorm2d] 通道剪枝: {old_num_features} -> {new_num_features}")
    
    @torch.no_grad()
    def sync_grow_channels(self, n_new: int, optimizer: Optimizer):
        """
        同步通道生长 - 当关联的 SparseLifeConv2d 添加新滤波器时调用
        
        Args:
            n_new: 新增的通道数
            optimizer: 优化器（用于状态迁移）
        """
        if n_new <= 0:
            return
        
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
        
        torch.cuda.empty_cache()
        
        print(f"[SparseLifeBatchNorm2d] 通道生长: {old_num_features} -> {self.num_features}")
    
    def extra_repr(self) -> str:
        return (f'{self.num_features}, eps={self.eps}, momentum={self.momentum}, '
                f'affine={self.affine}, track_running_stats={self.track_running_stats}, '
                f'channel_sparsity={self.sparsity:.1%}')


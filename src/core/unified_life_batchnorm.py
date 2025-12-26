"""
UnifiedLifeBatchNorm2d - 统一进化批归一化层
============================================

支持与 UnifiedLifeConv2d 级联时的自动维度同步。
本层不主动进化，而是被动跟随前置 Conv 层的维度变化。

核心特性：
- 被动同步剪枝：sync_prune()
- 被动同步生长：sync_grow()
- 自动优化器状态迁移
- running_mean/running_var 同步更新

创建日期: 2025-12-23
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Optional, Dict


class UnifiedLifeBatchNorm2d(nn.BatchNorm2d):
    """
    统一进化版 BatchNorm2d
    
    用于配合 UnifiedLifeConv2d 使用，支持通道数动态变化时的自动同步。
    
    关键概念：
    - BatchNorm 本身没有"连接"，所以没有连接级进化
    - 它的维度（num_features）完全由前置 Conv 的 out_channels 决定
    - 因此它只需要"被动同步"机制
    
    使用示例：
    ```python
    conv = UnifiedLifeConv2d(64, 128, 3)
    bn = UnifiedLifeBatchNorm2d(128)
    
    # 当 conv 剪枝后，同步 bn
    keep_indices = conv.prune_filters(optimizer, prune_ratio=0.1)
    bn.sync_prune(optimizer, keep_indices)
    
    # 当 conv 生长后，同步 bn
    n_grown = conv.grow_filters(optimizer, n_new=5)
    bn.sync_grow(optimizer, n_grown)
    ```
    """
    
    def __init__(self, num_features: int, eps: float = 1e-5, 
                 momentum: float = 0.1, affine: bool = True,
                 track_running_stats: bool = True):
        super().__init__(num_features, eps, momentum, affine, track_running_stats)
        
        # 记录原始通道数（用于计算稀疏度）
        self._original_features = num_features
        
        # 统计信息
        self._sync_prune_count = 0
        self._sync_grow_count = 0
    
    # ============================================================
    # 被动同步接口
    # ============================================================
    
    @torch.no_grad()
    def sync_prune(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """
        被动同步剪枝：当前置 Conv 剪枝 filters 时调用
        
        Args:
            optimizer: 优化器实例
            keep_indices: 保留的 channel 索引 (来自前置 Conv)
        
        Returns:
            剪除的通道数
        """
        if keep_indices.numel() >= self.num_features:
            return 0
        
        n_prune = self.num_features - keep_indices.numel()
        device = self.weight.device if self.affine else self.running_mean.device
        keep_indices = keep_indices.to(device)
        
        # 1. 剪枝可训练参数 (weight=gamma, bias=beta)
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
        
        # 2. 剪枝 running statistics
        if self.track_running_stats:
            self.running_mean = self.running_mean[keep_indices].clone()
            self.running_var = self.running_var[keep_indices].clone()
            # num_batches_tracked 不需要修改
        
        # 3. 更新通道数
        old_features = self.num_features
        self.num_features = keep_indices.numel()
        
        self._sync_prune_count += 1
        print(f"[UnifiedLifeBN2d] 同步剪枝: {old_features} -> {self.num_features} (-{n_prune})")
        
        return n_prune
    
    @torch.no_grad()
    def sync_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """
        被动同步生长：当前置 Conv 生长 filters 时调用
        
        Args:
            optimizer: 优化器实例
            n_new: 新增的 channel 数量
        
        Returns:
            实际新增的通道数
        """
        if n_new <= 0:
            return 0
        
        device = self.weight.device if self.affine else self.running_mean.device
        old_features = self.num_features
        
        # 1. 扩展可训练参数
        if self.affine:
            old_weight = self.weight
            old_bias = self.bias
            
            # 新 channel 初始化: weight=1 (保持方差), bias=0 (保持均值)
            ext_weight = torch.ones(n_new, device=device, dtype=old_weight.dtype)
            ext_bias = torch.zeros(n_new, device=device, dtype=old_bias.dtype)
            
            new_weight = nn.Parameter(torch.cat([old_weight.data, ext_weight]))
            new_bias = nn.Parameter(torch.cat([old_bias.data, ext_bias]))
            
            # 更新优化器状态
            self._grow_param_state(optimizer, old_weight, new_weight, n_new)
            self._grow_param_state(optimizer, old_bias, new_bias, n_new)
            
            self.weight = new_weight
            self.bias = new_bias
        
        # 2. 扩展 running statistics
        if self.track_running_stats:
            # 新 channel: mean=0 (归一化数据), var=1 (单位方差)
            ext_mean = torch.zeros(n_new, device=device, dtype=self.running_mean.dtype)
            ext_var = torch.ones(n_new, device=device, dtype=self.running_var.dtype)
            
            self.running_mean = torch.cat([self.running_mean, ext_mean])
            self.running_var = torch.cat([self.running_var, ext_var])
        
        # 3. 更新通道数
        self.num_features += n_new
        
        self._sync_grow_count += 1
        print(f"[UnifiedLifeBN2d] 同步生长: {old_features} -> {self.num_features} (+{n_new})")
        
        return n_new
    
    # ============================================================
    # 按索引同步（更精确的控制）
    # ============================================================
    
    @torch.no_grad()
    def sync_prune_by_mask(self, optimizer: Optimizer, keep_mask: torch.Tensor) -> int:
        """
        根据 mask 同步剪枝
        
        Args:
            optimizer: 优化器实例
            keep_mask: 布尔 mask，True 表示保留
        
        Returns:
            剪除的通道数
        """
        keep_indices = torch.where(keep_mask)[0]
        return self.sync_prune(optimizer, keep_indices)
    
    # ============================================================
    # 重置 running statistics
    # ============================================================
    
    def reset_running_stats(self):
        """重置 running statistics（通常在大规模剪枝后调用）"""
        if self.track_running_stats:
            self.running_mean.zero_()
            self.running_var.fill_(1)
            self.num_batches_tracked.zero_()
    
    # ============================================================
    # 优化器状态管理
    # ============================================================
    
    def _migrate_param_state(self, optimizer: Optimizer,
                             old_param: nn.Parameter, new_param: nn.Parameter,
                             keep_indices: torch.Tensor):
        """迁移优化器状态（剪枝时）"""
        if old_param not in optimizer.state:
            # 参数未在优化器中，需要注册
            for group in optimizer.param_groups:
                for i, p in enumerate(group['params']):
                    if p is old_param:
                        group['params'][i] = new_param
                        return
            return
        
        old_state = optimizer.state[old_param]
        new_state = {}
        
        for key, value in old_state.items():
            if isinstance(value, torch.Tensor) and value.shape == old_param.shape:
                new_state[key] = value[keep_indices].clone()
            else:
                new_state[key] = value
        
        # 更新 param_groups
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_param:
                    group['params'][i] = new_param
                    break
        
        # 更新状态
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    def _grow_param_state(self, optimizer: Optimizer,
                          old_param: nn.Parameter, new_param: nn.Parameter,
                          n_new: int):
        """扩展优化器状态（生长时）"""
        # 更新 param_groups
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
                if key == 'exp_avg':
                    # 动量初始化为 0
                    ext = torch.zeros(n_new, device=device, dtype=value.dtype)
                elif key == 'exp_avg_sq':
                    # 二阶矩初始化为平均值（避免初始学习率过大）
                    avg_val = value.mean().item()
                    ext = torch.full((n_new,), avg_val, device=device, dtype=value.dtype)
                else:
                    ext = torch.zeros(n_new, device=device, dtype=value.dtype)
                new_state[key] = torch.cat([value, ext])
            else:
                new_state[key] = value
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    # ============================================================
    # 统计信息
    # ============================================================
    
    @property
    def channel_sparsity(self) -> float:
        """通道稀疏度（相对于原始通道数）"""
        return 1.0 - (self.num_features / self._original_features)
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            'num_features': self.num_features,
            'original_features': self._original_features,
            'channel_sparsity': f'{self.channel_sparsity:.1%}',
            'sync_prune_count': self._sync_prune_count,
            'sync_grow_count': self._sync_grow_count,
            'affine': self.affine,
            'track_running_stats': self.track_running_stats,
        }
    
    def extra_repr(self) -> str:
        return (f'{self.num_features}, eps={self.eps}, momentum={self.momentum}, '
                f'affine={self.affine}, track_running_stats={self.track_running_stats}, '
                f'sparsity={self.channel_sparsity:.1%}')


class UnifiedLifeBatchNorm1d(nn.BatchNorm1d):
    """
    统一进化版 BatchNorm1d
    
    用于配合 UnifiedLifeLinear 使用，支持特征维度动态变化时的自动同步。
    """
    
    def __init__(self, num_features: int, eps: float = 1e-5,
                 momentum: float = 0.1, affine: bool = True,
                 track_running_stats: bool = True):
        super().__init__(num_features, eps, momentum, affine, track_running_stats)
        
        self._original_features = num_features
        self._sync_prune_count = 0
        self._sync_grow_count = 0
    
    @torch.no_grad()
    def sync_prune(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """被动同步剪枝"""
        if keep_indices.numel() >= self.num_features:
            return 0
        
        n_prune = self.num_features - keep_indices.numel()
        device = self.weight.device if self.affine else self.running_mean.device
        keep_indices = keep_indices.to(device)
        
        if self.affine:
            old_weight = self.weight
            old_bias = self.bias
            
            new_weight = nn.Parameter(old_weight.data[keep_indices].clone())
            new_bias = nn.Parameter(old_bias.data[keep_indices].clone())
            
            self._migrate_param_state(optimizer, old_weight, new_weight, keep_indices)
            self._migrate_param_state(optimizer, old_bias, new_bias, keep_indices)
            
            self.weight = new_weight
            self.bias = new_bias
        
        if self.track_running_stats:
            self.running_mean = self.running_mean[keep_indices].clone()
            self.running_var = self.running_var[keep_indices].clone()
        
        old_features = self.num_features
        self.num_features = keep_indices.numel()
        
        self._sync_prune_count += 1
        print(f"[UnifiedLifeBN1d] 同步剪枝: {old_features} -> {self.num_features} (-{n_prune})")
        
        return n_prune
    
    @torch.no_grad()
    def sync_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """被动同步生长"""
        if n_new <= 0:
            return 0
        
        device = self.weight.device if self.affine else self.running_mean.device
        old_features = self.num_features
        
        if self.affine:
            old_weight = self.weight
            old_bias = self.bias
            
            ext_weight = torch.ones(n_new, device=device, dtype=old_weight.dtype)
            ext_bias = torch.zeros(n_new, device=device, dtype=old_bias.dtype)
            
            new_weight = nn.Parameter(torch.cat([old_weight.data, ext_weight]))
            new_bias = nn.Parameter(torch.cat([old_bias.data, ext_bias]))
            
            self._grow_param_state(optimizer, old_weight, new_weight, n_new)
            self._grow_param_state(optimizer, old_bias, new_bias, n_new)
            
            self.weight = new_weight
            self.bias = new_bias
        
        if self.track_running_stats:
            ext_mean = torch.zeros(n_new, device=device, dtype=self.running_mean.dtype)
            ext_var = torch.ones(n_new, device=device, dtype=self.running_var.dtype)
            
            self.running_mean = torch.cat([self.running_mean, ext_mean])
            self.running_var = torch.cat([self.running_var, ext_var])
        
        self.num_features += n_new
        
        self._sync_grow_count += 1
        print(f"[UnifiedLifeBN1d] 同步生长: {old_features} -> {self.num_features} (+{n_new})")
        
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
                if key == 'exp_avg':
                    ext = torch.zeros(n_new, device=device, dtype=value.dtype)
                elif key == 'exp_avg_sq':
                    avg_val = value.mean().item()
                    ext = torch.full((n_new,), avg_val, device=device, dtype=value.dtype)
                else:
                    ext = torch.zeros(n_new, device=device, dtype=value.dtype)
                new_state[key] = torch.cat([value, ext])
            else:
                new_state[key] = value
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    @property
    def channel_sparsity(self) -> float:
        return 1.0 - (self.num_features / self._original_features)
    
    def get_stats(self) -> Dict:
        return {
            'num_features': self.num_features,
            'original_features': self._original_features,
            'channel_sparsity': f'{self.channel_sparsity:.1%}',
            'sync_prune_count': self._sync_prune_count,
            'sync_grow_count': self._sync_grow_count,
        }


"""
UnifiedLifeAdapter - 统一进化残差适配器
=======================================

用于 ResNet 等架构中的 skip connection，处理维度不匹配问题。
支持神经元级（filter 级）+ 连接级的双粒度进化。

核心特性：
- 使用 UnifiedLifeConv2d 作为 1×1 投影层
- 使用 UnifiedLifeBatchNorm2d 作为 BN 层
- 支持被动同步（跟随主分支输出变化）
- 支持主动进化（1×1 Conv 内部稀疏化）

创建日期: 2025-12-23
"""

import torch
import torch.nn as nn
import math
from torch.optim import Optimizer
from typing import Optional, Dict, Tuple

from .unified_life_conv import UnifiedLifeConv2d
from .unified_life_batchnorm import UnifiedLifeBatchNorm2d


class UnifiedLifeAdapter(nn.Module):
    """
    统一进化版残差适配器
    
    结构：
        Input -> [1×1 Conv (UnifiedLifeConv2d)] -> [BN (UnifiedLifeBatchNorm2d)] -> Output
    
    用途：
        在 ResNet Bottleneck 中，当主分支输出 F(x) 与 identity x 维度不匹配时，
        通过本适配器将 x 投影到匹配的维度。
    
    进化策略：
        - 被动同步：输出维度跟随主分支最后一个 Conv 的输出变化
        - 被动同步：输入维度跟随前置层的输出变化
        - 主动进化：1×1 Conv 支持连接级稀疏化
    
    使用示例：
    ```python
    # 创建适配器
    adapter = UnifiedLifeAdapter(256, 512, stride=2)
    
    # 被动同步输出（跟随主分支 conv3 的变化）
    adapter.sync_output_prune(optimizer, keep_indices)
    adapter.sync_output_grow(optimizer, n_new)
    
    # 被动同步输入（前置层输出变化时）
    adapter.sync_input_prune(optimizer, keep_indices)
    adapter.sync_input_grow(optimizer, n_new)
    
    # 主动进化（稀疏化 1×1 Conv）
    adapter.evolve_connections(optimizer, prune_ratio=0.1)
    ```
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
        
        # 1×1 投影卷积（使用 UnifiedLifeConv2d 支持双粒度进化）
        self.projection = UnifiedLifeConv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=stride,
            padding=0,
            bias=not use_bn  # 如果有 BN，则不需要 bias
        )
        
        # 可选的 BN 层
        if use_bn:
            self.bn = UnifiedLifeBatchNorm2d(out_channels)
        else:
            self.bn = None
        
        # 初始化权重
        self._init_weights()
        
        # 统计
        self._sync_count = 0
    
    def _init_weights(self):
        """
        特殊初始化策略：
        - 如果 in == out 且 stride == 1：恒等初始化（信号直通）
        - 否则：使用接近零的初始化（避免干扰残差）
        """
        if self.in_channels == self.out_channels and self.stride == 1:
            # 恒等初始化：对角线为 1，其他为 0
            indices = self.projection.connection_indices  # [4, num_connections]
            out_c = indices[0]
            in_c = indices[1]
            kh = indices[2]
            kw = indices[3]
            
            # 创建新权重
            new_weights = torch.zeros_like(self.projection.connection_weights.data)
            
            # 对角线位置设为 1
            diagonal_mask = (out_c == in_c) & (kh == 0) & (kw == 0)
            new_weights[diagonal_mask] = 1.0
            
            self.projection.connection_weights.data = new_weights
        else:
            # 使用较小的初始化（避免干扰残差信号）
            # Kaiming 初始化已经在 UnifiedLifeConv2d 中完成
            pass
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        out = self.projection(x)
        if self.bn is not None:
            out = self.bn(out)
        return out
    
    # ============================================================
    # 被动同步：输出维度
    # ============================================================
    
    @torch.no_grad()
    def sync_output_prune(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """
        被动同步输出维度剪枝
        
        当主分支最后一个 Conv（如 Bottleneck 的 conv3）剪枝 filters 时调用。
        
        Args:
            optimizer: 优化器实例
            keep_indices: 保留的输出通道索引
        
        Returns:
            剪除的 filter 数量
        """
        if keep_indices.numel() >= self.out_channels:
            return 0
        
        n_prune = self.out_channels - keep_indices.numel()
        
        # 1. 剪枝投影层的输出通道
        self.projection._prune_filters_by_indices(optimizer, keep_indices)
        
        # 2. 同步 BN 层
        if self.bn is not None:
            self.bn.sync_prune(optimizer, keep_indices)
        
        # 3. 更新维度
        old_out = self.out_channels
        self.out_channels = self.projection.out_channels
        
        self._sync_count += 1
        print(f"[UnifiedLifeAdapter] 输出同步剪枝: {old_out} -> {self.out_channels} (-{n_prune})")
        
        return n_prune
    
    @torch.no_grad()
    def sync_output_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """
        被动同步输出维度生长
        
        当主分支最后一个 Conv 生长 filters 时调用。
        
        Args:
            optimizer: 优化器实例
            n_new: 新增的输出通道数
        
        Returns:
            实际新增的 filter 数量
        """
        if n_new <= 0:
            return 0
        
        old_out = self.out_channels
        
        # 1. 扩展投影层的输出通道
        # 对于 Adapter，使用随机初始化策略（因为新输出需要投影新维度）
        actual_grown = self.projection.grow_filters(optimizer, n_new, strategy='random')
        
        # 2. 同步 BN 层
        if self.bn is not None:
            self.bn.sync_grow(optimizer, actual_grown)
        
        # 3. 更新维度
        self.out_channels = self.projection.out_channels
        
        self._sync_count += 1
        print(f"[UnifiedLifeAdapter] 输出同步生长: {old_out} -> {self.out_channels} (+{actual_grown})")
        
        return actual_grown
    
    # ============================================================
    # 被动同步：输入维度
    # ============================================================
    
    @torch.no_grad()
    def sync_input_prune(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """
        被动同步输入维度剪枝
        
        当前置层（如 Stage 边界的前一层）的输出通道变化时调用。
        
        Args:
            optimizer: 优化器实例
            keep_indices: 保留的输入通道索引
        
        Returns:
            删除的连接数
        """
        if keep_indices.numel() >= self.in_channels:
            return 0
        
        old_in = self.in_channels
        
        # 使用投影层的输入通道剪枝方法
        num_removed = self.projection.prune_in_channels(optimizer, keep_indices)
        
        # 更新维度
        self.in_channels = self.projection.in_channels
        
        self._sync_count += 1
        print(f"[UnifiedLifeAdapter] 输入同步剪枝: {old_in} -> {self.in_channels}")
        
        return num_removed
    
    @torch.no_grad()
    def sync_input_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """
        被动同步输入维度生长
        
        当前置层的输出通道增加时调用。
        
        Args:
            optimizer: 优化器实例
            n_new: 新增的输入通道数
        
        Returns:
            新增的连接数
        """
        if n_new <= 0:
            return 0
        
        old_in = self.in_channels
        
        # 扩展投影层的输入通道
        num_added = self.projection.grow_in_channels(optimizer, n_new)
        
        # 更新维度
        self.in_channels = self.projection.in_channels
        
        self._sync_count += 1
        print(f"[UnifiedLifeAdapter] 输入同步生长: {old_in} -> {self.in_channels} (+{n_new})")
        
        return num_added
    
    # ============================================================
    # 主动进化：连接级稀疏化
    # ============================================================
    
    @torch.no_grad()
    def evolve_connections(self, optimizer: Optimizer,
                          prune_ratio: float = 0.1,
                          grow_ratio: float = 0.05) -> Dict:
        """
        主动连接级进化
        
        对 1×1 投影层进行连接级剪枝和生长。
        注意：这不会改变输入/输出维度，只是稀疏化权重。
        
        Args:
            optimizer: 优化器
            prune_ratio: 连接剪枝比例
            grow_ratio: 连接生长比例
        
        Returns:
            进化统计字典
        """
        stats = {
            'before_connections': self.projection.num_connections,
            'pruned': 0,
            'grown': 0,
        }
        
        # 连接剪枝
        if prune_ratio > 0:
            stats['pruned'] = self.projection.prune_connections(optimizer, prune_ratio)
        
        # 连接生长
        if grow_ratio > 0 and stats['pruned'] > 0:
            n_grow = max(1, int(stats['pruned'] * grow_ratio))
            stats['grown'] = self.projection.grow_connections(optimizer, n_grow)
        
        stats['after_connections'] = self.projection.num_connections
        stats['sparsity'] = self.projection.sparsity
        
        return stats
    
    # ============================================================
    # 重要性评估
    # ============================================================
    
    def attach_importance_hooks(self):
        """挂载重要性评估钩子"""
        self.projection.attach_importance_hooks()
    
    def detach_importance_hooks(self):
        """移除重要性评估钩子"""
        self.projection.detach_importance_hooks()
    
    # ============================================================
    # 属性和统计
    # ============================================================
    
    @property
    def num_connections(self) -> int:
        """当前连接数"""
        return self.projection.num_connections
    
    @property
    def max_connections(self) -> int:
        """最大连接数（全连接时）"""
        return self.projection.max_connections
    
    @property
    def sparsity(self) -> float:
        """连接稀疏度"""
        return self.projection.sparsity
    
    @property
    def filter_sparsity(self) -> float:
        """输出通道稀疏度"""
        return 1.0 - (self.out_channels / self._original_out_channels)
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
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


class UnifiedLifeIdentity(nn.Module):
    """
    统一进化版恒等连接
    
    用于 ResNet Bottleneck 中输入输出维度相同的情况。
    本质上是恒等映射，但支持维度同步。
    
    注意：这个类通常不需要直接使用，而是在构建 LNNBottleneck 时，
    如果 in_channels == out_channels 且 stride == 1，则使用 nn.Identity() 即可。
    """
    
    def __init__(self, channels: int):
        super().__init__()
        self.channels = channels
        self._original_channels = channels
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
    
    @torch.no_grad()
    def sync_prune(self, optimizer: Optimizer, keep_indices: torch.Tensor):
        """同步剪枝（恒等连接只需更新维度记录）"""
        self.channels = keep_indices.numel()
    
    @torch.no_grad()
    def sync_grow(self, optimizer: Optimizer, n_new: int):
        """同步生长（恒等连接只需更新维度记录）"""
        self.channels += n_new
    
    @property
    def sparsity(self) -> float:
        return 0.0
    
    def extra_repr(self) -> str:
        return f'channels={self.channels}'


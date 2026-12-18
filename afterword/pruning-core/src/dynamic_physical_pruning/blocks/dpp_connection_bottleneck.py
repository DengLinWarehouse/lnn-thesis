# -*- coding: utf-8 -*-
"""
DPPConnectionBottleneck - 连接级进化 Bottleneck 块
===============================================

ResNet-50/101/152 的核心构建块，支持连接级稀疏化。

结构与标准 Bottleneck 相同，但使用 DPPConnectionConv2d。

进化策略：
  - 各卷积层内部连接稀疏化
  - 维度固定不变，仅减少有效参数

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Optional, Dict

from ..core import DPPConnectionConv2d, DPPConnectionBatchNorm2d, DPPConnectionAdapter


class DPPConnectionBottleneck(nn.Module):
    """
    连接级进化 Bottleneck 块
    
    Args:
        in_channels: 输入通道数
        mid_channels: 中间层通道数
        out_channels: 输出通道数
        stride: 步长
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
        
        self.in_channels = in_channels
        self.mid_channels = mid_channels
        self.out_channels = out_channels
        self.stride = stride
        self.groups = groups
        self.base_width = base_width
        
        # 宽度计算
        width = int(mid_channels * (base_width / 64.0)) * groups
        
        # conv1: 1×1 降维
        self.conv1 = DPPConnectionConv2d(in_channels, width, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn1 = DPPConnectionBatchNorm2d(width)
        
        # conv2: 3×3 卷积
        # 注意：DPPConnectionConv2d 当前不完全支持 groups>1，此处使用标准卷积
        self.conv2 = DPPConnectionConv2d(width, width, kernel_size=3, stride=stride, 
                                       padding=1, bias=False)
        self.bn2 = DPPConnectionBatchNorm2d(width)
        
        # conv3: 1×1 升维
        self.conv3 = DPPConnectionConv2d(width, out_channels, kernel_size=1, stride=1, padding=0, bias=False)
        self.bn3 = DPPConnectionBatchNorm2d(out_channels)
        
        # 残差适配器
        if stride != 1 or in_channels != out_channels:
            self.downsample = DPPConnectionAdapter(in_channels, out_channels, stride=stride, use_bn=True)
        else:
            self.downsample = None
        
        self.relu = nn.ReLU(inplace=True)
        
        self._width = width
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
        self.conv1.attach_importance_hooks()
        self.conv2.attach_importance_hooks()
        self.conv3.attach_importance_hooks()
        if self.downsample is not None:
            self.downsample.attach_importance_hooks()
    
    def detach_importance_hooks(self):
        self.conv1.detach_importance_hooks()
        self.conv2.detach_importance_hooks()
        self.conv3.detach_importance_hooks()
        if self.downsample is not None:
            self.downsample.detach_importance_hooks()
    
    @property
    def total_connections(self) -> int:
        """总连接数"""
        total = (self.conv1.num_connections + 
                 self.conv2.num_connections + 
                 self.conv3.num_connections)
        if self.downsample is not None:
            total += self.downsample.num_connections
        return total
    
    @property
    def max_connections(self) -> int:
        """最大连接数"""
        total = (self.conv1.max_connections + 
                 self.conv2.max_connections + 
                 self.conv3.max_connections)
        if self.downsample is not None:
            total += self.downsample.max_connections
        return total
    
    @property
    def sparsity(self) -> float:
        """整体稀疏度"""
        if self.max_connections == 0:
            return 0.0
        return 1.0 - (self.total_connections / self.max_connections)
    
    # ============================================================
    # 连接级进化
    # ============================================================
    
    @torch.no_grad()
    def evolve_connections(self, optimizer: Optimizer,
                           connection_prune_ratio: float = 0.1,
                           connection_grow_ratio: float = 0.05) -> Dict:
        """
        进化所有卷积层的连接
        
        重要：被动 Filter 死亡后需要级联同步 BN 层，否则会导致维度不匹配！
        """
        stats = {
            'before_connections': self.total_connections,
            'conv1_pruned': 0, 'conv1_grown': 0,
            'conv2_pruned': 0, 'conv2_grown': 0,
            'conv3_pruned': 0, 'conv3_grown': 0,
            'downsample_pruned': 0, 'downsample_grown': 0,
            'passive_filter_deaths': 0,
        }
        
        # ==================================================
        # Step 1: 连接级进化（禁用内部被动死亡检测）
        # ==================================================
        
        # conv1 进化 - 禁用被动死亡，在 block 级别统一处理
        s1 = self.conv1.evolve(optimizer, 
                               connection_prune_ratio=connection_prune_ratio, 
                               connection_grow_ratio=connection_grow_ratio,
                               enable_passive_death=False)
        stats['conv1_pruned'] = s1.get('pruned_connections', 0)
        stats['conv1_grown'] = s1.get('grown_connections', 0)
        
        # conv2 进化
        s2 = self.conv2.evolve(optimizer, 
                               connection_prune_ratio=connection_prune_ratio, 
                               connection_grow_ratio=connection_grow_ratio,
                               enable_passive_death=False)
        stats['conv2_pruned'] = s2.get('pruned_connections', 0)
        stats['conv2_grown'] = s2.get('grown_connections', 0)
        
        # conv3 进化
        s3 = self.conv3.evolve(optimizer, 
                               connection_prune_ratio=connection_prune_ratio, 
                               connection_grow_ratio=connection_grow_ratio,
                               enable_passive_death=False)
        stats['conv3_pruned'] = s3.get('pruned_connections', 0)
        stats['conv3_grown'] = s3.get('grown_connections', 0)
        
        # downsample 进化
        if self.downsample is not None:
            sd = self.downsample.evolve_connections(optimizer, 
                                                    prune_ratio=connection_prune_ratio, 
                                                    grow_ratio=connection_grow_ratio)
            stats['downsample_pruned'] = sd.get('pruned', 0)
            stats['downsample_grown'] = sd.get('grown', 0)
        
        # ==================================================
        # Step 2: 被动 Filter 死亡检测与级联同步
        # ==================================================
        # 
        # 重要设计决策：
        # - conv1/conv2 的被动死亡可以处理，因为只影响内部中间层
        # - conv3 的被动死亡会改变 block 输出维度，这会导致与下一个 block 
        #   的维度不匹配，因此在 DPPConnectionResNet 中禁用 conv3 被动死亡
        # - 如果需要完整的级联同步，应使用 DPPHybridResNet
        
        # 检测 conv1 被动死亡 -> 同步 bn1, conv2 输入
        dead1, alive1 = self.conv1.prune_dead_filters(optimizer)
        if dead1 > 0 and alive1 is not None:
            self.bn1.sync_prune_channels(alive1, optimizer)
            self.conv2.prune_in_channels(optimizer, alive1)
            stats['passive_filter_deaths'] += dead1
            # 更新中间通道数记录
            self.mid_channels = self.conv1.out_channels
        
        # 检测 conv2 被动死亡 -> 同步 bn2, conv3 输入
        dead2, alive2 = self.conv2.prune_dead_filters(optimizer)
        if dead2 > 0 and alive2 is not None:
            self.bn2.sync_prune_channels(alive2, optimizer)
            self.conv3.prune_in_channels(optimizer, alive2)
            stats['passive_filter_deaths'] += dead2
        
        # 注意：不检测 conv3 的被动死亡！
        # conv3 的输出维度必须保持固定，否则会导致与下一个 block 的维度不匹配
        # 如果 conv3 的某些 filter 的所有连接都被剪枝，它们会变成"零输出 filter"
        # 但维度保持不变，这是可以接受的（相当于软稀疏）
        
        stats['after_connections'] = self.total_connections
        stats['sparsity'] = self.sparsity
        
        self._evolution_count += 1
        
        return stats
    
    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               connection_prune_ratio: float = 0.1,
               connection_grow_ratio: float = 0.05) -> Dict:
        """完整进化接口"""
        return self.evolve_connections(optimizer, connection_prune_ratio, connection_grow_ratio)
    
    # ============================================================
    # 级联同步接口（供外部调用）
    # ============================================================
    
    @torch.no_grad()
    def sync_input_prune(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """
        输入维度级联剪枝
        
        当前一层（或前一个 Block）的输出维度变化时调用。
        需要同步 conv1 的输入和 downsample 的输入。
        
        Args:
            optimizer: 优化器
            keep_indices: 要保留的输入通道索引
            
        Returns:
            剪除的连接数
        """
        total_pruned = 0
        
        # 1. 同步 conv1 的输入
        total_pruned += self.conv1.prune_in_channels(optimizer, keep_indices)
        
        # 2. 同步 downsample 的输入
        if self.downsample is not None:
            total_pruned += self.downsample.sync_input_prune(optimizer, keep_indices)
        
        # 3. 更新记录的输入通道数
        self.in_channels = keep_indices.numel()
        
        return total_pruned
    
    @torch.no_grad()
    def sync_input_grow(self, optimizer: Optimizer, n_new: int, 
                        create_connections: bool = True) -> int:
        """
        输入维度级联生长
        
        当前一层添加输出通道时调用。
        
        Args:
            optimizer: 优化器
            n_new: 新增的输入通道数
            create_connections: 是否创建到新输入通道的连接
            
        Returns:
            新增的连接数
        """
        total_grown = 0
        
        # 1. 同步 conv1 的输入
        total_grown += self.conv1.grow_in_channels(
            optimizer, n_new, create_connections=create_connections
        )
        
        # 2. 同步 downsample 的输入
        if self.downsample is not None:
            total_grown += self.downsample.sync_input_grow(optimizer, n_new)
        
        # 3. 更新记录的输入通道数
        self.in_channels += n_new
        
        return total_grown
    
    @torch.no_grad()
    def sync_output_prune(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """
        输出维度级联剪枝
        
        当本 Block 的输出维度需要变化时调用（通常由 Stage 边界触发）。
        需要同步 conv3 的输出、bn3 和 downsample 的输出。
        
        注意：此方法较少使用，因为 Bottleneck 的输出维度通常固定。
        
        Args:
            optimizer: 优化器
            keep_indices: 要保留的输出通道索引
            
        Returns:
            剪除的连接数
        """
        total_pruned = 0
        device = self.conv3.connection_indices.device
        keep_indices = keep_indices.to(device)
        
        # 1. 剪枝 conv3 的输出
        out_c = self.conv3.connection_indices[0]
        keep_lookup = torch.zeros(self.out_channels, dtype=torch.bool, device=device)
        keep_lookup[keep_indices] = True
        keep_mask = keep_lookup[out_c]
        
        total_pruned += self.conv3._prune_connections_by_mask(optimizer, keep_mask)
        
        # 重新映射输出通道索引
        old_to_new = torch.zeros(self.out_channels, dtype=torch.long, device=device)
        old_to_new[keep_indices] = torch.arange(keep_indices.numel(), device=device)
        self.conv3.connection_indices[0] = old_to_new[self.conv3.connection_indices[0]]
        self.conv3.out_channels = keep_indices.numel()
        
        # 更新 conv3 的 bias
        if self.conv3.bias is not None:
            old_bias = self.conv3.bias
            new_bias = nn.Parameter(old_bias.data[keep_indices].clone())
            self.conv3._migrate_prune_state(optimizer, old_bias, new_bias, keep_indices)
            self.conv3.bias = new_bias
        
        # 2. 同步 bn3
        self.bn3.sync_prune_channels(keep_indices, optimizer)
        
        # 3. 同步 downsample 的输出
        if self.downsample is not None:
            total_pruned += self.downsample.sync_output_prune(optimizer, keep_indices)
        
        # 4. 更新记录的输出通道数
        self.out_channels = keep_indices.numel()
        
        return total_pruned
    
    @torch.no_grad()
    def sync_output_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """
        输出维度级联生长
        
        Args:
            optimizer: 优化器
            n_new: 新增的输出通道数
            
        Returns:
            新增的连接数
        """
        # 输出维度生长较为复杂，通常不使用
        # 这里仅提供接口，实际实现可根据需求扩展
        raise NotImplementedError(
            "sync_output_grow 尚未实现。Bottleneck 的输出维度通常保持固定。"
        )
    
    def get_output_keep_indices(self) -> torch.Tensor:
        """
        获取当前输出通道的索引（用于级联传播）
        
        Returns:
            当前活跃输出通道的索引张量
        """
        return torch.arange(
            self.conv3.out_channels, 
            device=self.conv3.connection_weights.device
        )
    
    def get_stats(self) -> Dict:
        return {
            'in_channels': self.in_channels,
            'mid_channels': self.mid_channels,
            'out_channels': self.out_channels,
            'stride': self.stride,
            'total_connections': self.total_connections,
            'max_connections': self.max_connections,
            'sparsity': f'{self.sparsity:.1%}',
            'conv1_sparsity': f'{self.conv1.sparsity:.1%}',
            'conv2_sparsity': f'{self.conv2.sparsity:.1%}',
            'conv3_sparsity': f'{self.conv3.sparsity:.1%}',
            'has_downsample': self.downsample is not None,
            'evolution_count': self._evolution_count,
        }
    
    def extra_repr(self) -> str:
        return (f'in={self.in_channels}, mid={self.mid_channels}, out={self.out_channels}, '
                f'stride={self.stride}, sparsity={self.sparsity:.1%}')


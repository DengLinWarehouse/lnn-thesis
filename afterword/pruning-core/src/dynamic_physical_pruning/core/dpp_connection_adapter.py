# -*- coding: utf-8 -*-
"""
DPPConnectionAdapter - 连接级进化残差适配器
========================================

用于 ResNet 残差连接的维度匹配，支持连接级同步。
当主干网络（DPPConnectionConv2d）的输出通道因连接级剪枝而变化时，
本适配器同步调整以保持残差连接的正确性。

核心特性：
1. 使用 DPPConnectionConv2d 作为内部投影层（支持连接级剪枝）
2. 支持输出通道同步剪枝/生长
3. 支持输入通道同步剪枝/生长（当前一层变化时）
4. 自动同步 BN 层

创建日期: 2025-12-25
更新日期: 2025-12-30 (修复方法调用匹配)
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Dict, Optional, Tuple
import math

from .dpp_connection_conv import DPPConnectionConv2d
from .dpp_connection_batchnorm import DPPConnectionBatchNorm2d


class DPPConnectionAdapter(nn.Module):
    """
    连接级进化残差适配器 - 处理 ResNet Skip Connection 的维度匹配
    
    结构：Input -> [1×1 Conv (DPPConnectionConv2d)] -> [BN (DPPConnectionBatchNorm2d)] -> Output
    
    用途：
        在 ResNet Block 中，当主干输出 F(x) 与 identity x 维度不匹配时，
        通过本适配器将 x 投影到匹配的维度。
    
    同步策略：
        - 当主干网络剪枝输出通道时，适配器同步剪枝输出
        - 当前一层剪枝输出时，适配器同步剪枝输入
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        stride: 步长（用于空间下采样）
        use_bn: 是否使用 BatchNorm
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        stride: int = 1, 
        use_bn: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.use_bn = use_bn
        
        self._original_in_channels = in_channels
        self._original_out_channels = out_channels
        self._sync_count = 0
        
        # 1×1 投影卷积（使用 DPPConnectionConv2d 支持连接级剪枝）
        self.conv = DPPConnectionConv2d(
            in_channels, out_channels,
            kernel_size=1, stride=stride, padding=0, 
            bias=not use_bn  # 如果有 BN，则不需要 bias
        )
        
        # 可选的 BN 层
        if use_bn:
            self.bn = DPPConnectionBatchNorm2d(out_channels)
        else:
            self.bn = None
        
        # 特殊初始化
        self._init_weights()
    
    def _init_weights(self):
        """
        特殊初始化策略：
        - 如果 in == out 且 stride == 1：恒等初始化（信号直通）
        - 否则：保持默认 Kaiming 初始化
        """
        if self.in_channels == self.out_channels and self.stride == 1:
            # 恒等初始化：对角线为 1，其他为 0
            device = self.conv.connection_weights.device
            
            indices = self.conv.connection_indices  # [4, num_connections]
            out_c = indices[0]
            in_c = indices[1]
            kh = indices[2]
            kw = indices[3]
            
            # 创建新权重
            new_weights = torch.zeros_like(self.conv.connection_weights)
            
            # 对角线位置设为 1
            diagonal_mask = (out_c == in_c) & (kh == 0) & (kw == 0)
            new_weights[diagonal_mask] = 1.0
            
            # 更新权重
            self.conv.connection_weights.data = new_weights
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        out = self.conv(x)
        if self.bn is not None:
            out = self.bn(out)
        return out
    
    # ============================================================
    # 属性
    # ============================================================
    
    @property
    def sparsity(self) -> float:
        """连接稀疏度"""
        return self.conv.sparsity
    
    @property
    def num_connections(self) -> int:
        """当前连接数"""
        return self.conv.num_connections
    
    @property
    def max_connections(self) -> int:
        """最大连接数"""
        return self.conv.max_connections
    
    # ============================================================
    # 重要性评估钩子
    # ============================================================
    
    def attach_importance_hooks(self):
        """挂载重要性评估钩子"""
        self.conv.attach_importance_hooks()
    
    def detach_importance_hooks(self):
        """移除重要性评估钩子"""
        self.conv.detach_importance_hooks()
    
    # ============================================================
    # 输出维度同步（当主干网络 Conv3 变化时调用）
    # ============================================================
    
    @torch.no_grad()
    def sync_output_prune(self, optimizer: Optimizer, 
                          keep_indices: torch.Tensor) -> int:
        """
        同步输出维度剪枝
        
        当主干网络删除死亡滤波器时调用，保持残差连接维度匹配。
        
        Args:
            optimizer: 优化器
            keep_indices: 要保留的输出通道索引
            
        Returns:
            剪除的连接数
        """
        if keep_indices.numel() >= self.out_channels:
            return 0
        
        device = self.conv.connection_indices.device
        keep_indices = keep_indices.to(device)
        
        # 1. 找出需要保留的连接（输出通道在 keep_indices 中）
        out_c = self.conv.connection_indices[0]
        keep_lookup = torch.zeros(self.out_channels, dtype=torch.bool, device=device)
        keep_lookup[keep_indices] = True
        keep_mask = keep_lookup[out_c]
        
        # 剪枝连接
        n_pruned = self.conv._prune_connections_by_mask(optimizer, keep_mask)
        
        # 2. 重新映射输出通道索引
        old_to_new = torch.zeros(self.out_channels, dtype=torch.long, device=device)
        old_to_new[keep_indices] = torch.arange(keep_indices.numel(), device=device)
        self.conv.connection_indices[0] = old_to_new[self.conv.connection_indices[0]]
        
        # 3. 更新 Conv 维度
        old_out = self.out_channels
        self.conv.out_channels = keep_indices.numel()
        
        # 4. 更新 bias（如果有）
        if self.conv.bias is not None:
            old_bias = self.conv.bias
            new_bias = nn.Parameter(old_bias.data[keep_indices].clone())
            self.conv._migrate_prune_state(optimizer, old_bias, new_bias, keep_indices)
            self.conv.bias = new_bias
        
        # 5. 同步 BN 层（使用新的完整实现）
        if self.bn is not None:
            self.bn.sync_prune_channels(keep_indices, optimizer)
        
        self.out_channels = self.conv.out_channels
        self._sync_count += 1
        
        return n_pruned
    
    @torch.no_grad()
    def sync_output_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """
        同步输出维度生长
        
        当主干网络添加新滤波器时调用。
        
        Args:
            optimizer: 优化器
            n_new: 新增的输出通道数
            
        Returns:
            新增的连接数
        """
        if n_new <= 0:
            return 0
        
        device = self.conv.connection_weights.device
        
        # 1. 为新输出通道创建连接（连接到所有现有输入通道）
        new_oc_indices = torch.arange(self.out_channels, self.out_channels + n_new, device=device)
        ic_indices = torch.arange(self.in_channels, device=device)
        
        # 使用 meshgrid 生成所有组合
        oc, ic = torch.meshgrid(new_oc_indices, ic_indices, indexing='ij')
        new_indices = torch.stack([
            oc.flatten(),
            ic.flatten(),
            torch.zeros(n_new * self.in_channels, dtype=torch.long, device=device),  # h = 0
            torch.zeros(n_new * self.in_channels, dtype=torch.long, device=device)   # w = 0
        ])
        
        # 2. 创建新连接权重（小噪声初始化，避免干扰残差）
        std = math.sqrt(2.0 / self.in_channels) * 0.1
        n_new_connections = n_new * self.in_channels
        new_weights = torch.randn(n_new_connections, device=device) * std
        
        # 3. 物理拼接
        old_weights = self.conv.connection_weights
        self.conv.connection_indices = torch.cat([self.conv.connection_indices, new_indices], dim=1)
        self.conv.connection_weights = nn.Parameter(torch.cat([old_weights.data, new_weights]))
        
        self.conv.connection_importance = torch.cat([
            self.conv.connection_importance,
            torch.zeros(n_new_connections, device=device)
        ])
        
        # 4. 迁移优化器状态
        self.conv._migrate_grow_state(optimizer, old_weights, self.conv.connection_weights, n_new_connections)
        
        # 5. 更新 Conv 维度和 bias
        self.conv.out_channels += n_new
        if self.conv.bias is not None:
            old_bias = self.conv.bias
            ext_bias = torch.zeros(n_new, device=device)
            self.conv.bias = nn.Parameter(torch.cat([old_bias.data, ext_bias]))
            self.conv._migrate_grow_state(optimizer, old_bias, self.conv.bias, n_new)
        
        # 6. 同步 BN 层
        if self.bn is not None:
            self.bn.sync_grow_channels(n_new, optimizer)
        
        self.out_channels = self.conv.out_channels
        self._sync_count += 1
        
        return n_new_connections
    
    # ============================================================
    # 输入维度同步（当前一层变化时调用）
    # ============================================================
    
    @torch.no_grad()
    def sync_input_prune(self, optimizer: Optimizer,
                         keep_indices: torch.Tensor) -> int:
        """
        同步输入维度剪枝
        
        当前一层（或前一个 Block）删除输出通道时调用。
        
        Args:
            optimizer: 优化器
            keep_indices: 要保留的输入通道索引
            
        Returns:
            剪除的连接数
        """
        n_pruned = self.conv.prune_in_channels(optimizer, keep_indices)
        self.in_channels = self.conv.in_channels
        self._sync_count += 1
        return n_pruned
    
    @torch.no_grad()
    def sync_input_grow(self, optimizer: Optimizer, n_new: int) -> int:
        """
        同步输入维度生长
        
        当前一层添加输出通道时调用。
        
        Args:
            optimizer: 优化器
            n_new: 新增的输入通道数
            
        Returns:
            新增的连接数
        """
        n_added = self.conv.grow_in_channels(optimizer, n_new)
        self.in_channels = self.conv.in_channels
        self._sync_count += 1
        return n_added
    
    # ============================================================
    # 主动进化（连接级）
    # ============================================================
    
    @torch.no_grad()
    def evolve_connections(self, optimizer: Optimizer,
                           prune_ratio: float = 0.1,
                           grow_ratio: float = 0.05) -> Dict:
        """
        主动连接级进化
        
        注意：禁用被动死亡检测，因为适配器的输出维度需要与主干网络保持同步。
        
        Args:
            optimizer: 优化器
            prune_ratio: 剪枝比例
            grow_ratio: 生长比例
            
        Returns:
            进化统计字典
        """
        return self.conv.evolve(
            optimizer, 
            connection_prune_ratio=prune_ratio, 
            connection_grow_ratio=grow_ratio,
            enable_passive_death=False  # 禁用被动死亡，维度由外部同步控制
        )
    
    # ============================================================
    # 统计与调试
    # ============================================================
    
    def get_stats(self) -> Dict:
        """获取层统计信息"""
        return {
            'in_channels': self.in_channels,
            'out_channels': self.out_channels,
            'stride': self.stride,
            'num_connections': self.num_connections,
            'max_connections': self.max_connections,
            'sparsity': f'{self.sparsity:.1%}',
            'use_bn': self.use_bn,
            'sync_count': self._sync_count,
        }
    
    def extra_repr(self) -> str:
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'stride={self.stride}, sparsity={self.sparsity:.1%}, use_bn={self.use_bn}')

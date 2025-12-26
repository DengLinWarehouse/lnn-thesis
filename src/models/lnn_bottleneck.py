"""
LNNBottleneck - 统一进化版 Bottleneck Block
============================================

使用 UnifiedLifeXxx 组装 ResNet-50/101/152 的 Bottleneck Block。
支持神经元级（filter级）+ 连接级的双粒度进化。

结构：
    Input ──► Conv1×1 ──► BN ──► ReLU ──► Conv3×3 ──► BN ──► ReLU 
                                                          │
                                                          ▼
          ◄─────────────────────────────────────── Conv1×1 ──► BN
                                                      │
    ┌─────────────────────────────────────────────────┘
    │
    ▼
Shortcut ──► [Adapter] ──► [BN]
    │                         │
    │                         ▼
    └────────────────────────(+)──► ReLU ──► Output

进化规则：
1. 内部维度（mid_channels）可以自由进化
2. 输出维度由 conv3 主导，Adapter 被动同步
3. 输入维度变化时，conv1 和 Adapter 被动同步

创建日期: 2025-12-23
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Dict, Optional, Tuple, List

from ..core.unified_life_conv import UnifiedLifeConv2d
from ..core.unified_life_batchnorm import UnifiedLifeBatchNorm2d
from ..core.unified_life_adapter import UnifiedLifeAdapter


class LNNBottleneck(nn.Module):
    """
    统一进化版 Bottleneck Block
    
    使用 UnifiedLifeXxx 层，支持神经元级 + 连接级双粒度进化。
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数（必须是 expansion 的整数倍）
        stride: 空间下采样步长（用于 Stage 边界）
        expansion: 扩展因子（默认 4，标准 Bottleneck）
        downsample: 是否需要下采样（自动检测）
    
    使用示例：
    ```python
    # 创建 Bottleneck（输入 256，输出 256，无下采样）
    block = LNNBottleneck(256, 256)
    
    # 创建 Bottleneck（输入 256，输出 512，stride=2 下采样）
    block = LNNBottleneck(256, 512, stride=2)
    
    # 执行统一进化
    stats = block.evolve(optimizer, 
                         connection_prune_ratio=0.1,
                         filter_prune_ratio=0.05)
    ```
    """
    
    expansion = 4
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        
        assert out_channels % self.expansion == 0, \
            f"out_channels ({out_channels}) must be divisible by expansion ({self.expansion})"
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        
        # 中间通道数（降维）
        mid_channels = out_channels // self.expansion
        self.mid_channels = mid_channels
        
        # ============================================================
        # 主分支
        # ============================================================
        
        # 1×1 降维
        self.conv1 = UnifiedLifeConv2d(
            in_channels, mid_channels, 
            kernel_size=1, bias=False
        )
        self.bn1 = UnifiedLifeBatchNorm2d(mid_channels)
        
        # 3×3 卷积（可能带 stride 下采样）
        self.conv2 = UnifiedLifeConv2d(
            mid_channels, mid_channels,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn2 = UnifiedLifeBatchNorm2d(mid_channels)
        
        # 1×1 升维
        self.conv3 = UnifiedLifeConv2d(
            mid_channels, out_channels,
            kernel_size=1, bias=False
        )
        self.bn3 = UnifiedLifeBatchNorm2d(out_channels)
        
        # ============================================================
        # 跳跃连接
        # ============================================================
        
        # 判断是否需要 Adapter
        self.need_adapter = (in_channels != out_channels) or (stride != 1)
        
        if self.need_adapter:
            self.adapter = UnifiedLifeAdapter(
                in_channels, out_channels, stride=stride, use_bn=True
            )
        else:
            self.adapter = None
        
        # 激活函数（不使用 inplace 避免梯度问题）
        self.relu = nn.ReLU(inplace=False)
        
        # 统计
        self._evolution_count = 0
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        identity = x
        
        # 主分支
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        # 跳跃连接
        if self.adapter is not None:
            identity = self.adapter(identity)
        
        # 残差相加
        out = out + identity
        out = self.relu(out)
        
        return out
    
    # ============================================================
    # 重要性评估钩子
    # ============================================================
    
    def attach_importance_hooks(self):
        """挂载所有层的重要性评估钩子"""
        self.conv1.attach_importance_hooks()
        self.conv2.attach_importance_hooks()
        self.conv3.attach_importance_hooks()
        if self.adapter is not None:
            self.adapter.attach_importance_hooks()
    
    def detach_importance_hooks(self):
        """移除所有层的重要性评估钩子"""
        self.conv1.detach_importance_hooks()
        self.conv2.detach_importance_hooks()
        self.conv3.detach_importance_hooks()
        if self.adapter is not None:
            self.adapter.detach_importance_hooks()
    
    # ============================================================
    # 统一进化接口
    # ============================================================
    
    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               connection_prune_ratio: float = 0.0,
               connection_grow_ratio: float = 0.0,
               filter_prune_ratio: float = 0.0,
               filter_grow_ratio: float = 0.0,
               evolve_internal: bool = True,
               evolve_output: bool = False) -> Dict:
        """
        执行统一进化
        
        进化策略：
        1. 内部维度进化（conv1 输出 / conv2 输入输出）- 默认开启
        2. 输出维度进化（conv3 输出）- 默认关闭（需要级联同步）
        3. 连接级进化（所有 Conv 层）- 按比例执行
        
        Args:
            optimizer: 优化器
            connection_prune_ratio: 连接剪枝比例
            connection_grow_ratio: 连接生长比例
            filter_prune_ratio: Filter 剪枝比例
            filter_grow_ratio: Filter 生长比例
            evolve_internal: 是否进化内部维度（mid_channels）
            evolve_output: 是否进化输出维度（需要外部处理级联）
        
        Returns:
            进化统计字典
        """
        stats = {
            'conv1': None,
            'conv2': None,
            'conv3': None,
            'adapter': None,
            'internal_dim_changed': False,
            'output_dim_changed': False,
        }
        
        # ============================================================
        # 1. 连接级进化（所有层，不改变维度）
        # ============================================================
        
        if connection_prune_ratio > 0:
            # 对所有 Conv 层执行连接级剪枝
            stats['conv1'] = self.conv1.evolve(
                optimizer,
                filter_prune_ratio=0,  # 只做连接级
                connection_prune_ratio=connection_prune_ratio,
                filter_grow_ratio=0,
                connection_grow_ratio=connection_grow_ratio,
                enable_passive_death=False  # 禁用被动死亡，避免意外维度变化
            )
            
            stats['conv2'] = self.conv2.evolve(
                optimizer,
                filter_prune_ratio=0,
                connection_prune_ratio=connection_prune_ratio,
                filter_grow_ratio=0,
                connection_grow_ratio=connection_grow_ratio,
                enable_passive_death=False
            )
            
            stats['conv3'] = self.conv3.evolve(
                optimizer,
                filter_prune_ratio=0,
                connection_prune_ratio=connection_prune_ratio,
                filter_grow_ratio=0,
                connection_grow_ratio=connection_grow_ratio,
                enable_passive_death=False
            )
            
            if self.adapter is not None:
                stats['adapter'] = self.adapter.evolve_connections(
                    optimizer,
                    prune_ratio=connection_prune_ratio,
                    grow_ratio=connection_grow_ratio
                )
        
        # ============================================================
        # 2. 内部维度进化（mid_channels，自由进化）
        # ============================================================
        
        if evolve_internal and filter_prune_ratio > 0:
            old_mid = self.conv2.out_channels
            
            # conv2 是内部维度的主导层
            # 先进化 conv2 的 filter
            result = self.conv2.evolve(
                optimizer,
                filter_prune_ratio=filter_prune_ratio,
                connection_prune_ratio=0,  # 已在上面做过
                filter_grow_ratio=filter_grow_ratio,
                connection_grow_ratio=0,
                enable_passive_death=False
            )
            
            new_mid = self.conv2.out_channels
            
            if new_mid != old_mid:
                stats['internal_dim_changed'] = True
                
                # 级联同步：conv1 输出 -> bn1 -> conv2 输入 -> bn2 -> conv3 输入
                if new_mid < old_mid:
                    # 剪枝：需要找出 conv2 保留的 filter 索引
                    keep_indices = torch.arange(new_mid, device=self.conv1.connection_weights.device)
                    
                    # 同步 conv1 的输出
                    self.conv1._prune_filters_by_indices(optimizer, keep_indices)
                    self.bn1.sync_prune(optimizer, keep_indices)
                    
                    # 同步 conv2 的输入（关键！conv2 的输入来自 bn1）
                    self.conv2.prune_in_channels(optimizer, keep_indices)
                    
                    # 同步 bn2（conv2 的输出已经变了）
                    self.bn2.sync_prune(optimizer, keep_indices)
                    
                    # 同步 conv3 的输入
                    self.conv3.prune_in_channels(optimizer, keep_indices)
                    
                else:
                    # 生长：扩展所有相关层
                    n_new = new_mid - old_mid
                    
                    # 扩展 conv1 输出
                    self.conv1.grow_filters(optimizer, n_new, strategy='mitosis')
                    self.bn1.sync_grow(optimizer, n_new)
                    
                    # 扩展 conv2 的输入
                    self.conv2.grow_in_channels(optimizer, n_new)
                    
                    # 扩展 bn2
                    self.bn2.sync_grow(optimizer, n_new)
                    
                    # 扩展 conv3 的输入
                    self.conv3.grow_in_channels(optimizer, n_new)
                
                self.mid_channels = new_mid
        
        # ============================================================
        # 3. 输出维度进化（out_channels，需要外部级联）
        # ============================================================
        
        if evolve_output and filter_prune_ratio > 0:
            old_out = self.conv3.out_channels
            
            result = self.conv3.evolve(
                optimizer,
                filter_prune_ratio=filter_prune_ratio,
                connection_prune_ratio=0,
                filter_grow_ratio=filter_grow_ratio,
                connection_grow_ratio=0,
                enable_passive_death=False
            )
            
            new_out = self.conv3.out_channels
            
            if new_out != old_out:
                stats['output_dim_changed'] = True
                
                # 同步 bn3
                if new_out < old_out:
                    keep_indices = torch.arange(new_out, device=self.conv3.connection_weights.device)
                    self.bn3.sync_prune(optimizer, keep_indices)
                    
                    # 同步 Adapter 输出
                    if self.adapter is not None:
                        self.adapter.sync_output_prune(optimizer, keep_indices)
                else:
                    n_new = new_out - old_out
                    self.bn3.sync_grow(optimizer, n_new)
                    
                    if self.adapter is not None:
                        self.adapter.sync_output_grow(optimizer, n_new)
                
                self.out_channels = new_out
        
        self._evolution_count += 1
        return stats
    
    # ============================================================
    # 级联同步接口（供外部调用）
    # ============================================================
    
    @torch.no_grad()
    def sync_input_prune(self, optimizer: Optimizer, keep_indices: torch.Tensor):
        """
        输入维度级联剪枝
        
        当前一层（或前一个 Block）的输出维度变化时调用。
        """
        # 同步 conv1 的输入
        self.conv1.prune_in_channels(optimizer, keep_indices)
        
        # 同步 Adapter 的输入
        if self.adapter is not None:
            self.adapter.sync_input_prune(optimizer, keep_indices)
        
        self.in_channels = keep_indices.numel()
    
    @torch.no_grad()
    def sync_input_grow(self, optimizer: Optimizer, n_new: int):
        """输入维度级联生长"""
        self.conv1.grow_in_channels(optimizer, n_new)
        
        if self.adapter is not None:
            self.adapter.sync_input_grow(optimizer, n_new)
        
        self.in_channels += n_new
    
    def get_output_keep_indices(self) -> torch.Tensor:
        """获取当前输出通道的索引（用于级联传播）"""
        return torch.arange(self.conv3.out_channels, 
                           device=self.conv3.connection_weights.device)
    
    # ============================================================
    # 统计信息
    # ============================================================
    
    @property
    def total_sparsity(self) -> float:
        """总连接稀疏度"""
        sparsities = [
            self.conv1.sparsity,
            self.conv2.sparsity,
            self.conv3.sparsity,
        ]
        if self.adapter is not None:
            sparsities.append(self.adapter.sparsity)
        return sum(sparsities) / len(sparsities)
    
    @property
    def filter_sparsity(self) -> float:
        """Filter 稀疏度（相对于原始配置）"""
        # 这里简化处理，只看中间维度的变化
        original_mid = self.out_channels // self.expansion
        current_mid = self.conv2.out_channels
        return 1.0 - (current_mid / original_mid)
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            'in_channels': self.in_channels,
            'mid_channels': self.conv2.out_channels,
            'out_channels': self.conv3.out_channels,
            'stride': self.stride,
            'need_adapter': self.need_adapter,
            'total_sparsity': f'{self.total_sparsity:.1%}',
            'filter_sparsity': f'{self.filter_sparsity:.1%}',
            'evolution_count': self._evolution_count,
            'conv1_connections': self.conv1.num_connections,
            'conv2_connections': self.conv2.num_connections,
            'conv3_connections': self.conv3.num_connections,
            'adapter_connections': self.adapter.num_connections if self.adapter else 0,
        }
    
    def extra_repr(self) -> str:
        return (f'in={self.in_channels}, mid={self.conv2.out_channels}, '
                f'out={self.conv3.out_channels}, stride={self.stride}, '
                f'sparsity={self.total_sparsity:.1%}')


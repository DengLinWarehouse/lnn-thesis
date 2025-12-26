"""
LNNBasicBlock - 统一进化版 BasicBlock
======================================

使用 UnifiedLifeXxx 组装 ResNet-18/34 的 BasicBlock。
支持神经元级（filter级）+ 连接级的双粒度进化。

结构：
    Input ──► Conv3×3 ──► BN ──► ReLU ──► Conv3×3 ──► BN ─┐
      │                                                   │
      └───────────────► [Adapter] ──► [BN] ─────────────(+)──► ReLU ──► Output

进化规则：
1. 所有 Conv 层支持连接级稀疏化
2. 输出维度由 conv2 主导，Adapter 被动同步
3. 输入维度变化时，conv1 和 Adapter 被动同步

创建日期: 2025-12-23
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Dict, Optional

from ..core.unified_life_conv import UnifiedLifeConv2d
from ..core.unified_life_batchnorm import UnifiedLifeBatchNorm2d
from ..core.unified_life_adapter import UnifiedLifeAdapter


class LNNBasicBlock(nn.Module):
    """
    统一进化版 BasicBlock
    
    用于 ResNet-18 和 ResNet-34。
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        stride: 空间下采样步长（用于 Stage 边界）
    
    使用示例：
    ```python
    # 创建 BasicBlock
    block = LNNBasicBlock(64, 64)
    
    # 创建带下采样的 BasicBlock
    block = LNNBasicBlock(64, 128, stride=2)
    
    # 执行统一进化
    stats = block.evolve(optimizer, connection_prune_ratio=0.1)
    ```
    """
    
    expansion = 1
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        
        # ============================================================
        # 主分支
        # ============================================================
        
        # 第一个 3×3 卷积
        self.conv1 = UnifiedLifeConv2d(
            in_channels, out_channels,
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = UnifiedLifeBatchNorm2d(out_channels)
        
        # 第二个 3×3 卷积
        self.conv2 = UnifiedLifeConv2d(
            out_channels, out_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = UnifiedLifeBatchNorm2d(out_channels)
        
        # ============================================================
        # 跳跃连接
        # ============================================================
        
        self.need_adapter = (in_channels != out_channels) or (stride != 1)
        
        if self.need_adapter:
            self.adapter = UnifiedLifeAdapter(
                in_channels, out_channels, stride=stride, use_bn=True
            )
        else:
            self.adapter = None
        
        # 激活函数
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
        if self.adapter is not None:
            self.adapter.attach_importance_hooks()
    
    def detach_importance_hooks(self):
        """移除所有层的重要性评估钩子"""
        self.conv1.detach_importance_hooks()
        self.conv2.detach_importance_hooks()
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
        
        Args:
            optimizer: 优化器
            connection_prune_ratio: 连接剪枝比例
            connection_grow_ratio: 连接生长比例
            filter_prune_ratio: Filter 剪枝比例（对 BasicBlock 较少使用）
            filter_grow_ratio: Filter 生长比例
            evolve_internal: 是否进化内部维度（BasicBlock 中忽略此参数）
            evolve_output: 是否进化输出维度（需要外部处理级联）
        
        Returns:
            进化统计字典
        """
        stats = {
            'conv1': None,
            'conv2': None,
            'adapter': None,
            'output_dim_changed': False,
        }
        
        # ============================================================
        # 1. 连接级进化
        # ============================================================
        
        if connection_prune_ratio > 0:
            stats['conv1'] = self.conv1.evolve(
                optimizer,
                filter_prune_ratio=0,
                connection_prune_ratio=connection_prune_ratio,
                filter_grow_ratio=0,
                connection_grow_ratio=connection_grow_ratio,
                enable_passive_death=False
            )
            
            stats['conv2'] = self.conv2.evolve(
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
        # 2. 输出维度进化（需要外部级联）
        # ============================================================
        
        if evolve_output and filter_prune_ratio > 0:
            old_out = self.conv2.out_channels
            
            result = self.conv2.evolve(
                optimizer,
                filter_prune_ratio=filter_prune_ratio,
                connection_prune_ratio=0,
                filter_grow_ratio=filter_grow_ratio,
                connection_grow_ratio=0,
                enable_passive_death=False
            )
            
            new_out = self.conv2.out_channels
            
            if new_out != old_out:
                stats['output_dim_changed'] = True
                
                # 同步 bn2
                if new_out < old_out:
                    keep_indices = torch.arange(new_out, device=self.conv2.connection_weights.device)
                    self.bn2.sync_prune(optimizer, keep_indices)
                    
                    # 同步 Adapter 输出
                    if self.adapter is not None:
                        self.adapter.sync_output_prune(optimizer, keep_indices)
                    
                    # 同步 conv1 输出（因为 conv1 输出 = conv2 输入）
                    self.conv1._prune_filters_by_indices(optimizer, keep_indices)
                    self.bn1.sync_prune(optimizer, keep_indices)
                else:
                    n_new = new_out - old_out
                    self.bn2.sync_grow(optimizer, n_new)
                    
                    if self.adapter is not None:
                        self.adapter.sync_output_grow(optimizer, n_new)
                    
                    self.conv1.grow_filters(optimizer, n_new, strategy='mitosis')
                    self.bn1.sync_grow(optimizer, n_new)
                
                self.out_channels = new_out
        
        self._evolution_count += 1
        return stats
    
    # ============================================================
    # 级联同步接口
    # ============================================================
    
    @torch.no_grad()
    def sync_input_prune(self, optimizer: Optimizer, keep_indices: torch.Tensor):
        """输入维度级联剪枝"""
        self.conv1.prune_in_channels(optimizer, keep_indices)
        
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
    
    # ============================================================
    # 统计信息
    # ============================================================
    
    @property
    def total_sparsity(self) -> float:
        """总连接稀疏度"""
        sparsities = [self.conv1.sparsity, self.conv2.sparsity]
        if self.adapter is not None:
            sparsities.append(self.adapter.sparsity)
        return sum(sparsities) / len(sparsities)
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            'in_channels': self.in_channels,
            'out_channels': self.conv2.out_channels,
            'stride': self.stride,
            'need_adapter': self.need_adapter,
            'total_sparsity': f'{self.total_sparsity:.1%}',
            'evolution_count': self._evolution_count,
            'conv1_connections': self.conv1.num_connections,
            'conv2_connections': self.conv2.num_connections,
            'adapter_connections': self.adapter.num_connections if self.adapter else 0,
        }
    
    def extra_repr(self) -> str:
        return (f'in={self.in_channels}, out={self.conv2.out_channels}, '
                f'stride={self.stride}, sparsity={self.total_sparsity:.1%}')


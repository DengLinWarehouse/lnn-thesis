"""
SparseLifeAdapter - 配合连接级稀疏层使用的残差适配器
====================================================

用于处理 ResNet 等架构中的残差连接维度不匹配问题。
当主干网络（SparseLifeConv2d）的输出通道因连接级剪枝而变化时，
本适配器同步调整以保持残差连接的正确性。

核心特性：
1. 使用 SparseLifeConv2d 作为内部投影层（支持连接级剪枝）
2. 支持输出通道同步剪枝/生长
3. 支持输入通道同步剪枝/生长（当前一层变化时）

创建日期: 2025-12-18
版本: v1.0
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Optional, Tuple

from src.core.sparse_life_conv import SparseLifeConv2d
from src.core.sparse_life_batchnorm import SparseLifeBatchNorm2d


class SparseLifeAdapter(nn.Module):
    """
    稀疏生命残差适配器 - 处理 ResNet Skip Connection 的维度匹配
    
    与 LifeAdapter 的区别：
    - LifeAdapter 使用 LifeConv2d（神经元级）
    - SparseLifeAdapter 使用 SparseLifeConv2d（连接级）
    
    结构：
        Input -> [1x1 Conv (SparseLifeConv2d)] -> [BN (SparseLifeBatchNorm2d)] -> Output
    
    用途：
        在 ResNet Block 中，当主干输出 F(x) 与 identity x 维度不匹配时，
        通过本适配器将 x 投影到匹配的维度。
    
    同步策略：
        - 当主干网络剪枝输出通道时，适配器同步剪枝输出
        - 当前一层剪枝输出时，适配器同步剪枝输入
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
        
        # 1x1 投影卷积（使用 SparseLifeConv2d 支持连接级剪枝）
        self.projection = SparseLifeConv2d(
            in_channels, 
            out_channels, 
            kernel_size=1, 
            stride=stride, 
            padding=0,
            bias=not use_bn  # 如果有 BN，则不需要 bias
        )
        
        # 可选的 BN 层
        if use_bn:
            self.bn = SparseLifeBatchNorm2d(out_channels)
        else:
            self.bn = None
        
        # 初始化权重
        self._init_weights()
        
    def _init_weights(self):
        """
        特殊初始化策略：
        - 如果 in == out 且 stride == 1：恒等初始化（信号直通）
        - 否则：标准 Kaiming 初始化
        """
        if self.in_channels == self.out_channels and self.stride == 1:
            # 恒等初始化：对角线为 1，其他为 0
            # 但 SparseLifeConv2d 使用 COO 格式，需要找到对角连接并设置
            device = self.projection.connection_weights.device
            
            # 找到对角连接 (out_c == in_c, kh == 0, kw == 0)
            indices = self.projection.connection_indices  # [4, num_connections]
            out_c = indices[0]
            in_c = indices[1]
            kh = indices[2]
            kw = indices[3]
            
            # 创建新权重
            new_weights = torch.zeros_like(self.projection.connection_weights)
            
            # 对角线位置设为 1
            diagonal_mask = (out_c == in_c) & (kh == 0) & (kw == 0)
            new_weights[diagonal_mask] = 1.0
            
            # 更新权重
            self.projection.connection_weights.data = new_weights
            
        # 否则保持默认的 Kaiming 初始化
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        out = self.projection(x)
        if self.bn is not None:
            out = self.bn(out)
        return out
    
    @torch.no_grad()
    def sync_prune_output(self, optimizer: Optimizer, keep_indices: torch.Tensor):
        """
        同步输出通道剪枝 - 当主干网络删除死亡滤波器时调用
        
        Args:
            optimizer: 优化器
            keep_indices: 要保留的输出通道索引
        """
        if keep_indices.numel() == self.out_channels:
            return  # 无需剪枝
        
        # 1. 剪枝投影层的输出通道
        # 对于 SparseLifeConv2d，我们需要删除对应输出通道的所有连接
        device = self.projection.connection_weights.device
        keep_indices = keep_indices.to(device)
        keep_set = set(keep_indices.tolist())
        
        # 找出需要保留的连接（输出通道在 keep_set 中）
        out_c_indices = self.projection.connection_indices[0]
        keep_mask = torch.tensor(
            [c.item() in keep_set for c in out_c_indices],
            dtype=torch.bool, device=device
        )
        
        if keep_mask.sum() == 0:
            print("[SparseLifeAdapter] 警告：剪枝会删除所有连接，保留一个")
            keep_mask[0] = True
        
        # 执行连接剪枝
        self.projection.prune_connections(optimizer, keep_mask)
        
        # 2. 删除死亡滤波器并重新映射索引
        dead_count, alive_indices = self.projection.prune_dead_filters_with_callback(optimizer)
        
        # 3. 同步 BN 层
        if self.bn is not None and alive_indices is not None:
            self.bn.sync_prune_channels(alive_indices, optimizer)
        
        # 更新维度记录
        self.out_channels = self.projection.out_channels
        
        print(f"[SparseLifeAdapter] 输出通道同步剪枝完成: out_channels={self.out_channels}")
    
    @torch.no_grad()
    def sync_grow_output(self, optimizer: Optimizer, n_new: int):
        """
        同步输出通道生长 - 当主干网络添加新滤波器时调用
        
        Args:
            optimizer: 优化器
            n_new: 新增的输出通道数
        """
        if n_new <= 0:
            return
        
        device = self.projection.connection_weights.device
        old_out_channels = self.out_channels
        new_out_channels = old_out_channels + n_new
        
        # 1. 为新输出通道创建连接
        # 新滤波器需要连接到所有输入通道
        new_indices_list = []
        for new_oc in range(old_out_channels, new_out_channels):
            for ic in range(self.in_channels):
                # kernel_size=1, 所以 kh=0, kw=0
                new_indices_list.append([new_oc, ic, 0, 0])
        
        if len(new_indices_list) > 0:
            new_indices = torch.tensor(new_indices_list, dtype=torch.long, device=device).T
            
            # 对于 Adapter，新连接使用接近零的初始化（避免干扰残差）
            self.projection.grow_connections(
                optimizer, 
                new_indices, 
                init_strategy='noise',  # 使用极小噪声
                noise_scale=1e-6
            )
        
        # 更新输出通道数（手动更新，因为 grow_connections 不改变 out_channels）
        self.projection.out_channels = new_out_channels
        self.out_channels = new_out_channels
        
        # 2. 同步 BN 层
        if self.bn is not None:
            self.bn.sync_grow_channels(n_new, optimizer)
        
        print(f"[SparseLifeAdapter] 输出通道同步生长完成: {old_out_channels} -> {self.out_channels}")
    
    @torch.no_grad()
    def sync_prune_input(self, optimizer: Optimizer, keep_indices: torch.Tensor):
        """
        同步输入通道剪枝 - 当前一层删除输出通道时调用
        
        Args:
            optimizer: 优化器
            keep_indices: 要保留的输入通道索引
        """
        if keep_indices.numel() == self.in_channels:
            return  # 无需剪枝
        
        # 使用 SparseLifeConv2d 的 prune_in_channels 方法
        removed = self.projection.prune_in_channels(optimizer, keep_indices)
        self.in_channels = self.projection.in_channels
        
        print(f"[SparseLifeAdapter] 输入通道同步剪枝完成: in_channels={self.in_channels}, "
              f"removed {removed} connections")
    
    @torch.no_grad()
    def sync_grow_input(self, optimizer: Optimizer, n_new: int):
        """
        同步输入通道生长 - 当前一层添加输出通道时调用
        
        Args:
            optimizer: 优化器
            n_new: 新增的输入通道数
        """
        if n_new <= 0:
            return
        
        # 使用 SparseLifeConv2d 的 grow_in_channels 方法
        added = self.projection.grow_in_channels(
            optimizer, 
            n_new, 
            strategy='noise',
            noise_scale=1e-6
        )
        self.in_channels = self.projection.in_channels
        
        print(f"[SparseLifeAdapter] 输入通道同步生长完成: in_channels={self.in_channels}, "
              f"added {added} connections")
    
    @property
    def num_connections(self) -> int:
        """当前连接数"""
        return self.projection.num_connections
    
    @property
    def sparsity(self) -> float:
        """稀疏度"""
        return self.projection.sparsity
    
    def extra_repr(self) -> str:
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'stride={self.stride}, connections={self.num_connections}, '
                f'sparsity={self.sparsity:.1%}, use_bn={self.use_bn}')


class SparseLifeResNetBlock(nn.Module):
    """
    稀疏生命 ResNet Block - 使用连接级剪枝
    
    结构：
        Input -> [Conv1-BN-ReLU] -> [Conv2-BN] -> (+) -> ReLU -> Output
                   |                               ^
                   |________[SparseLifeAdapter]____|
    
    所有 Conv 层使用 SparseLifeConv2d，支持连接级剪枝。
    Adapter 使用 SparseLifeAdapter，自动同步。
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        stride: int = 1
    ):
        super().__init__()
        
        # 主分支
        self.conv1 = SparseLifeConv2d(
            in_channels, out_channels, 
            kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = SparseLifeBatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = SparseLifeConv2d(
            out_channels, out_channels, 
            kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = SparseLifeBatchNorm2d(out_channels)
        
        # 跳跃连接（强制 Adapter）
        self.adapter = SparseLifeAdapter(in_channels, out_channels, stride=stride)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        # Adapter 处理跳跃连接
        identity = self.adapter(identity)
        
        # 残差相加
        out += identity
        out = self.relu(out)
        
        return out
    
    @property
    def total_sparsity(self) -> float:
        """总稀疏度（所有稀疏层的平均）"""
        sparsities = [
            self.conv1.sparsity,
            self.conv2.sparsity,
            self.adapter.sparsity
        ]
        return sum(sparsities) / len(sparsities)
    
    def get_layer_stats(self) -> dict:
        """获取各层统计信息"""
        return {
            'conv1': {
                'connections': self.conv1.num_connections,
                'sparsity': self.conv1.sparsity,
                'out_channels': self.conv1.out_channels
            },
            'conv2': {
                'connections': self.conv2.num_connections,
                'sparsity': self.conv2.sparsity,
                'out_channels': self.conv2.out_channels
            },
            'adapter': {
                'connections': self.adapter.num_connections,
                'sparsity': self.adapter.sparsity,
                'out_channels': self.adapter.out_channels
            }
        }


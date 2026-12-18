# -*- coding: utf-8 -*-
"""
DPPConnectionConv2d - 连接级进化卷积层
===================================

支持单个连接级别的物理剪枝和生长。

特性：
1. 使用COO格式稀疏存储
2. 连接级物理剪枝/生长
3. 被动Filter死亡检测

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Union, Tuple, Optional, Dict
import random
import math

from .optimizer_utils import OptimizerPatcher


class DPPConnectionConv2d(nn.Module):
    """
    连接级进化卷积层
    
    使用COO稀疏格式存储连接，支持细粒度的权重剪枝和生长。
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核大小
        stride: 步长
        padding: 填充
        bias: 是否使用偏置
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: Union[int, Tuple[int, int]], 
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        dilation: Union[int, Tuple[int, int]] = 1,
        groups: int = 1,
        bias: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self._original_out_channels = out_channels
        self._original_in_channels = in_channels
        
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        # 当前稀疏索引布局按普通卷积设计；分组卷积需要独立的组内通道映射，先显式拒绝以避免静默错误。
        if groups != 1:
            raise NotImplementedError("DPPConnectionConv2d 当前仅支持 groups=1")
        self.groups = groups

        kh, kw = self.kernel_size
        
        # 生成全连接索引: [4, N] -> (out_c, in_c, kh, kw)
        # 使用 meshgrid 替代四重循环，性能提升 100-1000x
        oc_idx = torch.arange(out_channels)
        ic_idx = torch.arange(in_channels)
        h_idx = torch.arange(kh)
        w_idx = torch.arange(kw)
        
        oc, ic, h, w = torch.meshgrid(oc_idx, ic_idx, h_idx, w_idx, indexing='ij')
        indices = torch.stack([oc.flatten(), ic.flatten(), h.flatten(), w.flatten()])
        self.register_buffer('connection_indices', indices)
        
        # 权重值（可训练参数）
        num_connections = out_channels * in_channels * kh * kw
        weight_values = torch.empty(num_connections)
        
        # Kaiming初始化
        fan_in = in_channels * kh * kw
        std = math.sqrt(2.0 / fan_in)
        nn.init.normal_(weight_values, 0, std)
        self.connection_weights = nn.Parameter(weight_values)
        
        # Bias
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
        
        # 连接重要性分数
        self.register_buffer('connection_importance', torch.zeros(num_connections))
        
        # 梯度钩子
        self._grad_hook = None
        
        # 统计
        self._pruned_connections = 0
        self._grown_connections = 0
        self._pruned_filters = 0
    
    @property
    def num_connections(self) -> int:
        """当前连接数"""
        return self.connection_weights.numel()
    
    @property
    def max_connections(self) -> int:
        """最大连接数"""
        kh, kw = self.kernel_size
        return self._original_out_channels * self._original_in_channels * kh * kw
    
    @property
    def sparsity(self) -> float:
        """连接稀疏度"""
        if self.max_connections == 0:
            return 0.0
        return 1.0 - (self.num_connections / self.max_connections)
    
    @property
    def filter_sparsity(self) -> float:
        """Filter稀疏度"""
        return 1.0 - (self.out_channels / self._original_out_channels)
    
    def _build_dense_weight(self) -> torch.Tensor:
        """从稀疏表示构建稠密权重"""
        kh, kw = self.kernel_size
        device = self.connection_weights.device
        dtype = self.connection_weights.dtype
        
        weight = torch.zeros(self.out_channels, self.in_channels, kh, kw,
                            device=device, dtype=dtype)
        
        oc = self.connection_indices[0]
        ic = self.connection_indices[1]
        h = self.connection_indices[2]
        w = self.connection_indices[3]
        
        weight[oc, ic, h, w] = self.connection_weights
        
        return weight
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        weight = self._build_dense_weight()
        return F.conv2d(x, weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
    
    def attach_importance_hooks(self):
        """挂载连接重要性评估钩子"""
        if self._grad_hook is not None:
            return
        
        def hook(grad):
            if grad is not None:
                # Taylor一阶近似: |w| * |∂L/∂w|
                importance = (self.connection_weights.detach().abs() * grad.abs())
                
                # EMA更新 - 使用0.7因子让重要性更快反映真实情况
                if self.connection_importance.sum() == 0:
                    self.connection_importance = importance
                else:
                    self.connection_importance = (
                        0.7 * self.connection_importance + 0.3 * importance
                    )
            return grad
        
        self._grad_hook = self.connection_weights.register_hook(hook)
    
    def detach_importance_hooks(self):
        """移除重要性评估钩子"""
        if self._grad_hook is not None:
            self._grad_hook.remove()
            self._grad_hook = None
    
    def get_connection_importance(self) -> torch.Tensor:
        """获取连接重要性"""
        if self.connection_importance.sum() == 0:
            return self.connection_weights.abs().detach()
        return self.connection_importance.clone()
    
    @torch.no_grad()
    def prune_connections(self, optimizer: Optimizer, prune_ratio: float = 0.1) -> int:
        """
        连接级剪枝
        
        Args:
            optimizer: 优化器
            prune_ratio: 剪枝比例
            
        Returns:
            删除的连接数
        """
        if prune_ratio <= 0 or self.num_connections <= 1:
            return 0
        
        importance = self.get_connection_importance()
        
        n_prune = max(1, int(self.num_connections * prune_ratio))
        n_keep = max(1, self.num_connections - n_prune)
        
        # 找出保留连接
        threshold = torch.topk(importance, n_prune, largest=False).values.max()
        keep_mask = importance > threshold
        
        if keep_mask.sum() < n_keep:
            _, top_indices = torch.topk(importance, n_keep, largest=True)
            keep_mask = torch.zeros_like(keep_mask)
            keep_mask[top_indices] = True
        
        return self._prune_connections_by_mask(optimizer, keep_mask)
    
    @torch.no_grad()
    def _prune_connections_by_mask(self, optimizer: Optimizer, 
                                    keep_mask: torch.Tensor) -> int:
        """根据mask剪枝连接"""
        num_before = self.num_connections
        keep_indices = torch.where(keep_mask)[0]
        
        if keep_indices.numel() >= num_before:
            return 0
        
        if keep_indices.numel() == 0:
            best_idx = torch.argmax(self.connection_importance)
            keep_indices = best_idx.unsqueeze(0)
        
        old_weights = self.connection_weights
        
        # 物理切片
        new_indices = self.connection_indices[:, keep_indices].clone()
        new_weights = old_weights.data[keep_indices].clone()
        new_importance = self.connection_importance[keep_indices].clone()
        
        # 更新
        self.connection_indices = new_indices
        self.connection_weights = nn.Parameter(new_weights)
        self.connection_importance = new_importance
        
        # 优化器状态迁移
        self._migrate_prune_state(optimizer, old_weights, self.connection_weights, keep_indices)
        
        num_pruned = num_before - self.num_connections
        self._pruned_connections += num_pruned
        
        return num_pruned
    
    def check_dead_filters(self) -> int:
        """检查死亡Filter数量"""
        out_c = self.connection_indices[0]
        alive_filters = torch.unique(out_c)
        return self.out_channels - alive_filters.numel()
    
    @torch.no_grad()
    def prune_dead_filters(self, optimizer: Optimizer) -> Tuple[int, Optional[torch.Tensor]]:
        """
        删除死亡Filter
        
        Returns:
            (删除数量, 存活Filter索引)
        """
        out_c = self.connection_indices[0]
        alive_filters = torch.unique(out_c).sort().values
        
        if alive_filters.numel() >= self.out_channels:
            return 0, None
        
        dead_count = self.out_channels - alive_filters.numel()
        device = self.connection_indices.device
        
        # 重新映射索引
        old_to_new = torch.zeros(self.out_channels, dtype=torch.long, device=device)
        old_to_new[alive_filters] = torch.arange(alive_filters.numel(), device=device)
        self.connection_indices[0] = old_to_new[self.connection_indices[0]]
        
        # 更新维度
        old_out = self.out_channels
        self.out_channels = alive_filters.numel()
        
        # 更新bias
        if self.bias is not None:
            old_bias = self.bias
            new_bias = nn.Parameter(old_bias.data[alive_filters].clone())
            self._migrate_prune_state(optimizer, old_bias, new_bias, alive_filters)
            self.bias = new_bias
        
        self._pruned_filters += dead_count
        
        return dead_count, alive_filters
    
    @torch.no_grad()
    def grow_connections(self, optimizer: Optimizer, n_new: int) -> int:
        """
        连接级生长 (优化版本)
        
        使用随机采样而非遍历所有可能连接，大幅提高效率。
        
        Args:
            optimizer: 优化器
            n_new: 要添加的连接数
            
        Returns:
            实际添加的连接数
        """
        if n_new <= 0:
            return 0
        
        device = self.connection_weights.device
        kh, kw = self.kernel_size
        max_possible = self.out_channels * self.in_channels * kh * kw
        
        # 如果已经是满连接，无法生长
        if self.num_connections >= max_possible:
            return 0
        
        # 高效方法：随机采样候选连接，然后过滤已存在的
        # 将现有连接编码为整数以加速查找
        existing_indices = self.connection_indices
        existing_encoded = (existing_indices[0] * (self.in_channels * kh * kw) +
                           existing_indices[1] * (kh * kw) +
                           existing_indices[2] * kw +
                           existing_indices[3])
        existing_set = set(existing_encoded.tolist())
        
        # 采样策略：采样比需要更多的候选，然后过滤
        n_sample = min(n_new * 5, max_possible - self.num_connections)
        
        new_connections = []
        attempts = 0
        max_attempts = n_sample * 2
        
        while len(new_connections) < n_new and attempts < max_attempts:
            # 随机生成候选连接
            oc = random.randint(0, self.out_channels - 1)
            ic = random.randint(0, self.in_channels - 1)
            h = random.randint(0, kh - 1)
            w = random.randint(0, kw - 1)
            
            encoded = oc * (self.in_channels * kh * kw) + ic * (kh * kw) + h * kw + w
            
            if encoded not in existing_set:
                existing_set.add(encoded)
                new_connections.append([oc, ic, h, w])
            
            attempts += 1
        
        if not new_connections:
            return 0
        
        n_actual = len(new_connections)
        new_indices = torch.tensor(new_connections, dtype=torch.long, device=device).t()
        
        # 小噪声初始化
        fan_in = self.in_channels * kh * kw
        std = math.sqrt(2.0 / fan_in) * 0.1
        new_weights = torch.randn(n_actual, device=device) * std
        
        old_weights = self.connection_weights
        self.connection_indices = torch.cat([self.connection_indices, new_indices], dim=1)
        self.connection_weights = nn.Parameter(torch.cat([old_weights.data, new_weights]))
        
        self.connection_importance = torch.cat([
            self.connection_importance,
            torch.zeros(n_actual, device=device)
        ])
        
        self._migrate_grow_state(optimizer, old_weights, self.connection_weights, n_actual)
        
        self._grown_connections += n_actual
        
        return n_actual
    
    @torch.no_grad()
    def prune_in_channels(self, optimizer: Optimizer, 
                          keep_indices: torch.Tensor) -> int:
        """输入通道剪枝（级联触发）"""
        if keep_indices.numel() >= self.in_channels:
            return 0
        
        device = self.connection_indices.device
        keep_indices = keep_indices.to(device)
        
        # 高效方法：使用张量操作创建查找表
        in_c = self.connection_indices[1]
        keep_lookup = torch.zeros(self.in_channels, dtype=torch.bool, device=device)
        keep_lookup[keep_indices] = True
        keep_mask = keep_lookup[in_c]
        
        num_pruned = self._prune_connections_by_mask(optimizer, keep_mask)
        
        # 重新映射输入通道索引
        old_to_new = torch.zeros(self.in_channels, dtype=torch.long, device=device)
        old_to_new[keep_indices] = torch.arange(keep_indices.numel(), device=device)
        self.connection_indices[1] = old_to_new[self.connection_indices[1]]
        
        self.in_channels = keep_indices.numel()
        
        return num_pruned
    
    @torch.no_grad()
    def grow_in_channels(self, optimizer: Optimizer, n_new: int,
                         create_connections: bool = True,
                         init_strategy: str = 'noise',
                         noise_scale: float = 0.01) -> int:
        """
        输入通道生长（级联触发）
        
        当上一层增加了滤波器，本层需要增加对应的输入通道。
        
        Args:
            optimizer: 优化器
            n_new: 新增的输入通道数量
            create_connections: 是否创建到新输入通道的连接
                - True: 为每个现有滤波器创建到新输入通道的全连接（保证信息流）
                - False: 仅更新维度（稀疏策略，依赖后续生长）
            init_strategy: 连接初始化策略 ('noise' 或 'zero')
            noise_scale: 噪声初始化的标准差系数
            
        Returns:
            添加的连接数
        """
        if n_new <= 0:
            return 0
        
        device = self.connection_weights.device
        kh, kw = self.kernel_size
        old_in_channels = self.in_channels
        new_in_channels = old_in_channels + n_new
        
        if not create_connections:
            # 仅更新维度，不创建连接
            self.in_channels = new_in_channels
            return 0
        
        # 为每个输出滤波器的每个新输入通道创建连接
        # 使用 meshgrid 高效生成索引（避免四重循环）
        oc_idx = torch.arange(self.out_channels, device=device)
        new_ic_idx = torch.arange(old_in_channels, new_in_channels, device=device)
        h_idx = torch.arange(kh, device=device)
        w_idx = torch.arange(kw, device=device)
        
        oc, ic, h, w = torch.meshgrid(oc_idx, new_ic_idx, h_idx, w_idx, indexing='ij')
        new_indices = torch.stack([oc.flatten(), ic.flatten(), h.flatten(), w.flatten()])
        
        num_new_connections = new_indices.size(1)
        
        if num_new_connections == 0:
            self.in_channels = new_in_channels
            return 0
        
        # 保存旧参数
        old_weights = self.connection_weights
        
        # 创建新连接权重
        fan_in = new_in_channels * kh * kw
        std = math.sqrt(2.0 / fan_in) * noise_scale
        
        if init_strategy == 'noise':
            new_weights = torch.randn(num_new_connections, device=device) * std
        else:
            new_weights = torch.zeros(num_new_connections, device=device)
        
        # 物理拼接
        self.connection_indices = torch.cat([self.connection_indices, new_indices], dim=1)
        self.connection_weights = nn.Parameter(torch.cat([old_weights.data, new_weights]))
        self.connection_importance = torch.cat([
            self.connection_importance,
            torch.zeros(num_new_connections, device=device)
        ])
        
        # 优化器状态迁移
        self._migrate_grow_state(optimizer, old_weights, self.connection_weights, num_new_connections)
        
        # 更新维度
        self.in_channels = new_in_channels
        self._grown_connections += num_new_connections
        
        return num_new_connections
    
    def _migrate_prune_state(self, optimizer: Optimizer,
                              old_param: nn.Parameter, new_param: nn.Parameter,
                              keep_indices: torch.Tensor):
        """剪枝时迁移优化器状态"""
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_param:
                    group['params'][i] = new_param
                    break
        
        if old_param not in optimizer.state:
            return
        
        old_state = optimizer.state[old_param]
        new_state = {}
        
        for key, val in old_state.items():
            if isinstance(val, torch.Tensor):
                if val.dim() == 0:
                    new_state[key] = val.clone()
                elif val.shape == old_param.shape:
                    new_state[key] = val[keep_indices].clone()
                else:
                    new_state[key] = val.clone()
            else:
                new_state[key] = val
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    def _migrate_grow_state(self, optimizer: Optimizer,
                             old_param: nn.Parameter, new_param: nn.Parameter,
                             n_new: int):
        """生长时迁移优化器状态"""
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
        
        for key, val in old_state.items():
            if isinstance(val, torch.Tensor):
                if val.dim() == 0:
                    new_state[key] = val.clone()
                elif val.shape == old_param.shape:
                    if 'exp_avg_sq' in key:
                        mean_var = val.mean().item()
                        extension = torch.full((n_new,), mean_var, device=device, dtype=val.dtype)
                    else:
                        extension = torch.zeros(n_new, device=device, dtype=val.dtype)
                    new_state[key] = torch.cat([val, extension])
                else:
                    new_state[key] = val.clone()
            else:
                new_state[key] = val
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               connection_prune_ratio: float = 0.1,
               connection_grow_ratio: float = 0.05,
               enable_passive_death: bool = True) -> Dict:
        """
        执行连接级进化
        
        Args:
            optimizer: 优化器
            connection_prune_ratio: 连接剪枝比例
            connection_grow_ratio: 连接生长比例
            enable_passive_death: 是否检测被动Filter死亡
            
        Returns:
            进化统计字典
        """
        stats = {
            'before_connections': self.num_connections,
            'before_filters': self.out_channels,
            'pruned_connections': 0,
            'pruned_filters_passive': 0,
            'grown_connections': 0,
        }
        
        # 1. 连接剪枝
        if connection_prune_ratio > 0:
            stats['pruned_connections'] = self.prune_connections(
                optimizer, connection_prune_ratio
            )
        
        # 2. 被动Filter死亡检测
        if enable_passive_death:
            dead_count, alive_indices = self.prune_dead_filters(optimizer)
            stats['pruned_filters_passive'] = dead_count
        
        # 3. 连接生长
        if connection_grow_ratio > 0 and stats['pruned_connections'] > 0:
            n_grow = max(1, int(stats['pruned_connections'] * connection_grow_ratio))
            stats['grown_connections'] = self.grow_connections(optimizer, n_grow)
        
        stats['after_connections'] = self.num_connections
        stats['after_filters'] = self.out_channels
        stats['sparsity'] = self.sparsity
        
        return stats
    
    def get_stats(self) -> Dict:
        """获取层统计信息"""
        return {
            'in_channels': self.in_channels,
            'out_channels': self.out_channels,
            'kernel_size': self.kernel_size,
            'num_connections': self.num_connections,
            'max_connections': self.max_connections,
            'sparsity': f'{self.sparsity:.1%}',
            'pruned_connections': self._pruned_connections,
            'grown_connections': self._grown_connections,
        }

    def extra_repr(self) -> str:
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'kernel_size={self.kernel_size}, stride={self.stride}, '
                f'connections={self.num_connections}, sparsity={self.sparsity:.1%}')


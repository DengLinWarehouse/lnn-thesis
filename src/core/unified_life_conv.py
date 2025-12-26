"""
UnifiedLifeConv2d - 统一进化卷积层
==================================

在同一个层上同时支持神经元级进化（filter级）和连接级进化。

核心创新：
- 使用稀疏存储，同时保留 filter 的概念
- 主动 filter 级剪枝：基于 Fisher 信息评估整个 filter
- 主动连接级剪枝：基于 Taylor 近似评估单个连接
- Filter 级生长：Mitosis（有丝分裂）
- 连接级生长：添加新连接

创建日期: 2025-12-21
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Optional, Tuple, Dict, List
import math
import random


class UnifiedLifeConv2d(nn.Module):
    """
    统一进化卷积层 - Filter级 + 连接级融合
    
    在同一个层上同时支持：
    1. 主动 Filter 级剪枝（Fisher 信息）
    2. 主动连接级剪枝（Taylor 一阶近似）
    3. Filter 级生长（Mitosis）
    4. 连接级生长（添加新连接）
    5. 被动 Filter 死亡检测
    
    存储格式：COO 稀疏张量
    - connection_indices: [4, num_connections] (out_c, in_c, kh, kw)
    - connection_weights: [num_connections] 可训练权重
    """
    
    def __init__(self, in_channels: int, out_channels: int, 
                 kernel_size: int, stride: int = 1, padding: int = 0,
                 bias: bool = True):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        
        self._original_out_channels = out_channels
        self._original_in_channels = in_channels
        
        kh, kw = self.kernel_size
        
        # ============================================================
        # 稀疏存储（初始为全连接）
        # ============================================================
        indices_list = []
        for oc in range(out_channels):
            for ic in range(in_channels):
                for h in range(kh):
                    for w in range(kw):
                        indices_list.append([oc, ic, h, w])
        
        indices = torch.tensor(indices_list, dtype=torch.long).t()  # [4, N]
        self.register_buffer('connection_indices', indices)
        
        # 权重值（可训练参数）
        num_connections = out_channels * in_channels * kh * kw
        weight_values = torch.empty(num_connections)
        # Kaiming 初始化
        fan_in = in_channels * kh * kw
        std = math.sqrt(2.0 / fan_in)
        nn.init.normal_(weight_values, 0, std)
        self.connection_weights = nn.Parameter(weight_values)
        
        # 偏置
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
        
        # ============================================================
        # 重要性评估缓存
        # ============================================================
        self.register_buffer('connection_importance', torch.ones(num_connections))
        self.register_buffer('filter_importance', torch.ones(out_channels))
        self.register_buffer('fisher_accumulator', torch.zeros(out_channels))
        self.fisher_count = 0
        
        self._grad_hook = None
        
        # 统计
        self._pruned_connections = 0
        self._pruned_filters = 0
        self._grown_connections = 0
        self._grown_filters = 0
    
    # ============================================================
    # 属性
    # ============================================================
    
    @property
    def num_connections(self) -> int:
        return self.connection_weights.numel()
    
    @property
    def max_connections(self) -> int:
        kh, kw = self.kernel_size
        return self.out_channels * self.in_channels * kh * kw
    
    @property
    def sparsity(self) -> float:
        if self.max_connections == 0:
            return 0.0
        return 1.0 - (self.num_connections / self.max_connections)
    
    @property
    def filter_sparsity(self) -> float:
        return 1.0 - (self.out_channels / self._original_out_channels)
    
    # ============================================================
    # 前向传播
    # ============================================================
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：构建稠密权重后使用 F.conv2d"""
        weight = self._build_dense_weight()
        return F.conv2d(x, weight, self.bias, self.stride, self.padding)
    
    def _build_dense_weight(self) -> torch.Tensor:
        """从稀疏表示构建稠密权重"""
        kh, kw = self.kernel_size
        device = self.connection_weights.device
        dtype = self.connection_weights.dtype
        
        weight = torch.zeros(self.out_channels, self.in_channels, kh, kw,
                            device=device, dtype=dtype)
        
        out_c = self.connection_indices[0]
        in_c = self.connection_indices[1]
        h = self.connection_indices[2]
        w = self.connection_indices[3]
        
        weight[out_c, in_c, h, w] = self.connection_weights
        
        return weight
    
    # ============================================================
    # 重要性评估
    # ============================================================
    
    def attach_importance_hooks(self):
        """挂载梯度钩子"""
        if self._grad_hook is not None:
            return
        
        def hook(grad):
            if grad is not None:
                # 连接级重要性
                importance = self.connection_weights.detach().abs() * grad.abs()
                self.connection_importance = 0.9 * self.connection_importance + 0.1 * importance
                
                # Filter 级 Fisher 信息
                out_c = self.connection_indices[0]
                fisher_per_filter = torch.zeros(self.out_channels, device=grad.device)
                fisher_per_filter.scatter_add_(0, out_c, grad.pow(2))
                
                self.fisher_accumulator += fisher_per_filter
                self.fisher_count += 1
            return grad
        
        self._grad_hook = self.connection_weights.register_hook(hook)
    
    def detach_importance_hooks(self):
        if self._grad_hook is not None:
            self._grad_hook.remove()
            self._grad_hook = None
    
    def update_filter_importance(self):
        if self.fisher_count > 0:
            avg_fisher = self.fisher_accumulator / self.fisher_count
            self.filter_importance = 0.9 * self.filter_importance + 0.1 * avg_fisher
            self.fisher_accumulator.zero_()
            self.fisher_count = 0
    
    def get_connection_importance(self) -> torch.Tensor:
        return self.connection_importance.clone()
    
    def get_filter_importance(self) -> torch.Tensor:
        self.update_filter_importance()
        return self.filter_importance.clone()
    
    # ============================================================
    # Filter 级剪枝（主动）
    # ============================================================
    
    @torch.no_grad()
    def prune_filters(self, optimizer: Optimizer, prune_ratio: float = 0.1) -> int:
        """主动 Filter 级剪枝"""
        if prune_ratio <= 0 or self.out_channels <= 1:
            return 0
        
        importance = self.get_filter_importance()
        
        n_prune = max(1, int(self.out_channels * prune_ratio))
        n_keep = max(1, self.out_channels - n_prune)
        
        _, keep_indices = torch.topk(importance, n_keep, largest=True)
        keep_indices = keep_indices.sort().values
        
        return self._prune_filters_by_indices(optimizer, keep_indices)
    
    @torch.no_grad()
    def _prune_filters_by_indices(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """根据索引删除 filter"""
        if keep_indices.numel() >= self.out_channels:
            return 0
        
        n_prune = self.out_channels - keep_indices.numel()
        device = self.connection_weights.device
        keep_indices = keep_indices.to(device)
        keep_set = set(keep_indices.tolist())
        
        # 找出要保留的连接
        out_c = self.connection_indices[0]
        keep_mask = torch.tensor(
            [c.item() in keep_set for c in out_c],
            dtype=torch.bool, device=device
        )
        
        # 删除连接
        self._prune_connections_by_mask(optimizer, keep_mask)
        
        # 重新映射 filter 索引
        old_to_new = torch.zeros(self.out_channels, dtype=torch.long, device=device)
        old_to_new[keep_indices] = torch.arange(keep_indices.numel(), device=device)
        self.connection_indices[0] = old_to_new[self.connection_indices[0]]
        
        # 更新维度
        old_out = self.out_channels
        self.out_channels = keep_indices.numel()
        
        # 更新 bias
        if self.bias is not None:
            old_bias = self.bias
            new_bias = nn.Parameter(old_bias.data[keep_indices].clone())
            self._migrate_param_state(optimizer, old_bias, new_bias, keep_indices, dim=0)
            self.bias = new_bias
        
        # 更新重要性
        self.filter_importance = self.filter_importance[keep_indices].clone()
        self.fisher_accumulator = torch.zeros(self.out_channels, device=device)
        
        self._pruned_filters += n_prune
        print(f"[UnifiedLifeConv2d] 主动 Filter 剪枝: {old_out} -> {self.out_channels} (-{n_prune})")
        
        return n_prune
    
    # ============================================================
    # 连接级剪枝（主动）
    # ============================================================
    
    @torch.no_grad()
    def prune_connections(self, optimizer: Optimizer, prune_ratio: float = 0.1) -> int:
        """主动连接级剪枝"""
        if prune_ratio <= 0 or self.num_connections <= 1:
            return 0
        
        importance = self.get_connection_importance()
        
        n_prune = max(1, int(self.num_connections * prune_ratio))
        n_keep = max(1, self.num_connections - n_prune)
        
        threshold = torch.topk(importance, n_prune, largest=False).values.max()
        keep_mask = importance > threshold
        
        if keep_mask.sum() < n_keep:
            _, top_indices = torch.topk(importance, n_keep, largest=True)
            keep_mask = torch.zeros_like(keep_mask)
            keep_mask[top_indices] = True
        
        return self._prune_connections_by_mask(optimizer, keep_mask)
    
    @torch.no_grad()
    def _prune_connections_by_mask(self, optimizer: Optimizer, keep_mask: torch.Tensor) -> int:
        """根据 mask 删除连接"""
        num_before = self.num_connections
        keep_indices = torch.where(keep_mask)[0]
        
        if keep_indices.numel() >= num_before:
            return 0
        
        if keep_indices.numel() == 0:
            best_idx = torch.argmax(self.connection_importance)
            keep_indices = best_idx.unsqueeze(0)
        
        old_weights = self.connection_weights
        
        new_indices = self.connection_indices[:, keep_indices].clone()
        new_weights = old_weights.data[keep_indices].clone()
        new_importance = self.connection_importance[keep_indices].clone()
        
        self.connection_indices = new_indices
        self.connection_weights = nn.Parameter(new_weights)
        self.connection_importance = new_importance
        
        self._migrate_param_state(optimizer, old_weights, self.connection_weights, keep_indices, dim=0)
        
        num_pruned = num_before - self.num_connections
        self._pruned_connections += num_pruned
        
        if num_pruned > 0:
            print(f"[UnifiedLifeConv2d] 连接剪枝: -{num_pruned} 连接, 剩余 {self.num_connections}")
        
        return num_pruned
    
    # ============================================================
    # 被动 Filter 死亡检测
    # ============================================================
    
    def check_dead_filters(self) -> int:
        out_c = self.connection_indices[0]
        alive_filters = torch.unique(out_c)
        return self.out_channels - alive_filters.numel()
    
    @torch.no_grad()
    def prune_dead_filters(self, optimizer: Optimizer) -> Tuple[int, Optional[torch.Tensor]]:
        """删除死亡 filter"""
        out_c = self.connection_indices[0]
        alive_filters = torch.unique(out_c).sort().values
        
        if alive_filters.numel() >= self.out_channels:
            return 0, None
        
        dead_count = self.out_channels - alive_filters.numel()
        print(f"[UnifiedLifeConv2d] 被动 Filter 死亡: 检测到 {dead_count} 个死亡 filter")
        
        device = self.connection_indices.device
        old_to_new = torch.zeros(self.out_channels, dtype=torch.long, device=device)
        old_to_new[alive_filters] = torch.arange(alive_filters.numel(), device=device)
        self.connection_indices[0] = old_to_new[self.connection_indices[0]]
        
        old_out = self.out_channels
        self.out_channels = alive_filters.numel()
        
        if self.bias is not None:
            old_bias = self.bias
            new_bias = nn.Parameter(old_bias.data[alive_filters].clone())
            self._migrate_param_state(optimizer, old_bias, new_bias, alive_filters, dim=0)
            self.bias = new_bias
        
        self.filter_importance = self.filter_importance[alive_filters].clone()
        self.fisher_accumulator = torch.zeros(self.out_channels, device=device)
        
        self._pruned_filters += dead_count
        print(f"[UnifiedLifeConv2d] 被动删除完成: {old_out} -> {self.out_channels}")
        
        return dead_count, alive_filters
    
    # ============================================================
    # Filter 级生长（Mitosis）
    # ============================================================
    
    @torch.no_grad()
    def grow_filters(self, optimizer: Optimizer, n_new: int,
                     strategy: str = 'mitosis') -> int:
        """Filter 级生长"""
        if n_new <= 0:
            return 0
        
        device = self.connection_weights.device
        kh, kw = self.kernel_size
        old_out = self.out_channels
        
        if strategy == 'mitosis':
            importance = self.get_filter_importance()
            _, parent_indices = torch.topk(importance, min(n_new, self.out_channels))
            
            new_indices_list = []
            new_weights_list = []
            
            for i, parent_idx in enumerate(parent_indices):
                mask = self.connection_indices[0] == parent_idx
                parent_connections = self.connection_indices[:, mask]
                parent_weights = self.connection_weights[mask]
                
                if parent_connections.numel() == 0:
                    continue
                
                child_idx = self.out_channels + i
                child_connections = parent_connections.clone()
                child_connections[0] = child_idx
                
                new_indices_list.append(child_connections)
                
                noise_scale = 0.1 * parent_weights.std()
                child_weights = parent_weights.clone() + noise_scale * torch.randn_like(parent_weights)
                new_weights_list.append(child_weights)
            
            if not new_indices_list:
                return 0
            
            new_indices = torch.cat(new_indices_list, dim=1)
            new_weights = torch.cat(new_weights_list)
            
        else:
            # 随机初始化
            n_per_filter = self.in_channels * kh * kw
            indices_list = []
            for i in range(n_new):
                f_idx = self.out_channels + i
                for ic in range(self.in_channels):
                    for h in range(kh):
                        for w in range(kw):
                            indices_list.append([f_idx, ic, h, w])
            
            new_indices = torch.tensor(indices_list, dtype=torch.long, device=device).t()
            
            fan_in = self.in_channels * kh * kw
            std = math.sqrt(2.0 / fan_in)
            new_weights = torch.randn(n_new * n_per_filter, device=device) * std
        
        old_weights = self.connection_weights
        self.connection_indices = torch.cat([self.connection_indices, new_indices], dim=1)
        self.connection_weights = nn.Parameter(torch.cat([old_weights.data, new_weights]))
        
        actual_new = new_indices[0].max().item() - old_out + 1
        self.out_channels = old_out + actual_new
        
        if self.bias is not None:
            old_bias = self.bias
            new_bias_values = torch.zeros(actual_new, device=device)
            self.bias = nn.Parameter(torch.cat([old_bias.data, new_bias_values]))
            self._init_new_param_state(optimizer, self.bias, start_idx=old_out)
        
        self.connection_importance = torch.cat([
            self.connection_importance,
            torch.ones(new_weights.numel(), device=device)
        ])
        self.filter_importance = torch.cat([
            self.filter_importance,
            torch.ones(actual_new, device=device)
        ])
        self.fisher_accumulator = torch.zeros(self.out_channels, device=device)
        
        self._init_new_param_state(optimizer, self.connection_weights, start_idx=old_weights.numel())
        
        self._grown_filters += actual_new
        print(f"[UnifiedLifeConv2d] Filter 生长 (Mitosis): {old_out} -> {self.out_channels} (+{actual_new})")
        
        return actual_new
    
    # ============================================================
    # 连接级生长
    # ============================================================
    
    @torch.no_grad()
    def grow_connections(self, optimizer: Optimizer, n_new: int) -> int:
        """连接级生长"""
        if n_new <= 0:
            return 0
        
        device = self.connection_weights.device
        kh, kw = self.kernel_size
        
        # 找出不存在的连接
        existing = set(tuple(self.connection_indices[:, i].tolist()) 
                       for i in range(self.num_connections))
        
        candidates = []
        for oc in range(self.out_channels):
            for ic in range(self.in_channels):
                for h in range(kh):
                    for w in range(kw):
                        if (oc, ic, h, w) not in existing:
                            candidates.append([oc, ic, h, w])
        
        if not candidates:
            return 0
        
        n_actual = min(n_new, len(candidates))
        selected = random.sample(candidates, n_actual)
        
        new_indices = torch.tensor(selected, dtype=torch.long, device=device).t()
        
        fan_in = self.in_channels * kh * kw
        std = math.sqrt(2.0 / fan_in) * 0.1
        new_weights = torch.randn(n_actual, device=device) * std
        
        old_weights = self.connection_weights
        self.connection_indices = torch.cat([self.connection_indices, new_indices], dim=1)
        self.connection_weights = nn.Parameter(torch.cat([old_weights.data, new_weights]))
        
        self.connection_importance = torch.cat([
            self.connection_importance,
            torch.ones(n_actual, device=device)
        ])
        
        self._init_new_param_state(optimizer, self.connection_weights, start_idx=old_weights.numel())
        
        self._grown_connections += n_actual
        print(f"[UnifiedLifeConv2d] 连接生长: +{n_actual} 连接, 总计 {self.num_connections}")
        
        return n_actual
    
    # ============================================================
    # 统一进化接口
    # ============================================================
    
    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               filter_prune_ratio: float = 0.1,
               connection_prune_ratio: float = 0.1,
               filter_grow_ratio: float = 0.05,
               connection_grow_ratio: float = 0.05,
               enable_passive_death: bool = True) -> Dict:
        """
        统一进化接口
        
        Args:
            optimizer: 优化器
            filter_prune_ratio: Filter 剪枝比例
            connection_prune_ratio: 连接剪枝比例
            filter_grow_ratio: Filter 生长比例
            connection_grow_ratio: 连接生长比例
            enable_passive_death: 是否启用被动 Filter 死亡检测（禁用可避免级联问题）
        """
        stats = {
            'before_filters': self.out_channels,
            'before_connections': self.num_connections,
            'pruned_connections': 0,
            'pruned_filters_passive': 0,
            'pruned_filters_active': 0,
            'grown_connections': 0,
            'grown_filters': 0,
        }
        
        # 1. 连接级剪枝
        if connection_prune_ratio > 0:
            stats['pruned_connections'] = self.prune_connections(optimizer, connection_prune_ratio)
        
        # 2. 被动 Filter 死亡（可选）
        if enable_passive_death:
            dead_count, alive_indices = self.prune_dead_filters(optimizer)
            stats['pruned_filters_passive'] = dead_count
        
        # 3. 主动 Filter 剪枝
        if filter_prune_ratio > 0:
            stats['pruned_filters_active'] = self.prune_filters(optimizer, filter_prune_ratio)
        
        # 4. 连接级生长
        if connection_grow_ratio > 0 and stats['pruned_connections'] > 0:
            n_grow = int(stats['pruned_connections'] * connection_grow_ratio)
            stats['grown_connections'] = self.grow_connections(optimizer, n_grow)
        
        # 5. Filter 级生长
        if filter_grow_ratio > 0:
            total_pruned = stats['pruned_filters_passive'] + stats['pruned_filters_active']
            if total_pruned > 0:
                n_grow = max(1, int(total_pruned * filter_grow_ratio))
                stats['grown_filters'] = self.grow_filters(optimizer, n_grow, strategy='mitosis')
        
        stats['after_filters'] = self.out_channels
        stats['after_connections'] = self.num_connections
        stats['sparsity'] = self.sparsity
        stats['filter_sparsity'] = self.filter_sparsity
        
        return stats
    
    # ============================================================
    # 级联同步
    # ============================================================
    
    @torch.no_grad()
    def prune_in_channels(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        """输入通道剪枝（级联触发）"""
        if keep_indices.numel() >= self.in_channels:
            return 0
        
        device = self.connection_indices.device
        keep_indices = keep_indices.to(device)
        keep_set = set(keep_indices.tolist())
        
        in_c = self.connection_indices[1]
        keep_mask = torch.tensor(
            [c.item() in keep_set for c in in_c],
            dtype=torch.bool, device=device
        )
        
        num_pruned = self._prune_connections_by_mask(optimizer, keep_mask)
        
        old_to_new = torch.zeros(self.in_channels, dtype=torch.long, device=device)
        old_to_new[keep_indices] = torch.arange(keep_indices.numel(), device=device)
        self.connection_indices[1] = old_to_new[self.connection_indices[1]]
        
        self.in_channels = keep_indices.numel()
        
        print(f"[UnifiedLifeConv2d] 输入通道级联同步: in_channels={self.in_channels}")
        
        return num_pruned
    
    @torch.no_grad()
    def grow_in_channels(self, optimizer: Optimizer, n_new: int) -> int:
        self.in_channels += n_new
        return 0
    
    # ============================================================
    # 优化器状态管理
    # ============================================================
    
    def _migrate_param_state(self, optimizer: Optimizer, 
                             old_param: nn.Parameter, new_param: nn.Parameter,
                             keep_indices: torch.Tensor, dim: int = 0):
        if old_param not in optimizer.state:
            return
        
        old_state = optimizer.state[old_param]
        new_state = {}
        
        for key, value in old_state.items():
            if isinstance(value, torch.Tensor) and value.shape == old_param.shape:
                new_state[key] = value.index_select(dim, keep_indices).clone()
            else:
                new_state[key] = value
        
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_param:
                    group['params'][i] = new_param
                    break
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    def _init_new_param_state(self, optimizer: Optimizer, 
                              param: nn.Parameter, start_idx: int):
        if param not in optimizer.state:
            return
        
        state = optimizer.state[param]
        device = param.device
        
        if 'exp_avg' in state:
            old_exp_avg = state['exp_avg']
            if old_exp_avg.numel() < param.numel():
                n_new = param.numel() - old_exp_avg.numel()
                state['exp_avg'] = torch.cat([
                    old_exp_avg,
                    torch.zeros(n_new, device=device)
                ])
        
        if 'exp_avg_sq' in state:
            old_exp_avg_sq = state['exp_avg_sq']
            if old_exp_avg_sq.numel() < param.numel():
                n_new = param.numel() - old_exp_avg_sq.numel()
                avg_var = old_exp_avg_sq.mean().item()
                state['exp_avg_sq'] = torch.cat([
                    old_exp_avg_sq,
                    torch.full((n_new,), avg_var, device=device)
                ])
    
    # ============================================================
    # 辅助方法
    # ============================================================
    
    def get_stats(self) -> Dict:
        return {
            'in_channels': self.in_channels,
            'out_channels': self.out_channels,
            'kernel_size': self.kernel_size,
            'num_connections': self.num_connections,
            'max_connections': self.max_connections,
            'sparsity': f'{self.sparsity:.1%}',
            'filter_sparsity': f'{self.filter_sparsity:.1%}',
            'pruned_connections': self._pruned_connections,
            'pruned_filters': self._pruned_filters,
            'grown_connections': self._grown_connections,
            'grown_filters': self._grown_filters,
        }
    
    def extra_repr(self) -> str:
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'kernel_size={self.kernel_size}, stride={self.stride}, '
                f'connections={self.num_connections}, sparsity={self.sparsity:.1%}')


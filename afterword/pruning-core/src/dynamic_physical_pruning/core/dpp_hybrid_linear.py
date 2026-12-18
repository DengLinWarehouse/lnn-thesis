# -*- coding: utf-8 -*-
"""
DPPHybridLinear - 双粒度动态物理剪枝全连接层
===============================================

同时支持 Unit 级 + Connection 级的双粒度进化。

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Optional, Dict, Tuple
import random
import math


class DPPHybridLinear(nn.Module):
    """
    DPPHybrid 双粒度全连接层 - Unit级 + Connection级协同进化
    
    存储格式：COO稀疏张量
    - edge_indices: [2, num_connections] (neuron_idx, input_idx)
    - weight_values: [num_connections] 可训练权重
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self._original_out_features = out_features
        self._original_in_features = in_features
        
        # 稀疏存储（初始为全连接）
        row_indices = torch.arange(out_features).repeat_interleave(in_features)
        col_indices = torch.arange(in_features).repeat(out_features)
        self.register_buffer('edge_indices', torch.stack([row_indices, col_indices]))
        
        # 权重值
        num_connections = out_features * in_features
        weight_values = torch.empty(num_connections)
        std = math.sqrt(2.0 / in_features)
        nn.init.normal_(weight_values, 0, std)
        self.weight_values = nn.Parameter(weight_values)
        
        # Bias
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
        
        # 重要性缓存
        self.register_buffer('connection_importance', torch.ones(num_connections))
        self.register_buffer('neuron_importance', torch.ones(out_features))
        self.register_buffer('fisher_accumulator', torch.zeros(out_features))
        self.fisher_count = 0
        
        self._grad_hook = None
        
        # 统计
        self._pruned_connections = 0
        self._pruned_neurons = 0
        self._grown_connections = 0
        self._grown_neurons = 0
    
    @property
    def num_connections(self) -> int:
        return self.weight_values.numel()
    
    @property
    def max_connections(self) -> int:
        return self.out_features * self.in_features
    
    @property
    def sparsity(self) -> float:
        if self.max_connections == 0:
            return 0.0
        return 1.0 - (self.num_connections / self.max_connections)
    
    @property
    def neuron_sparsity(self) -> float:
        return 1.0 - (self.out_features / self._original_out_features)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        sparse_weight = torch.sparse_coo_tensor(
            self.edge_indices,
            self.weight_values,
            size=(self.out_features, self.in_features),
            device=x.device,
            dtype=x.dtype,
        ).coalesce()
        
        output = torch.sparse.mm(sparse_weight, x.t()).t()
        
        if self.bias is not None:
            output = output + self.bias
        
        return output
    
    def attach_importance_hooks(self):
        if self._grad_hook is not None:
            return
        
        def hook(grad):
            if grad is not None:
                importance = self.weight_values.detach().abs() * grad.abs()
                self.connection_importance = 0.9 * self.connection_importance + 0.1 * importance
                
                row_indices = self.edge_indices[0]
                fisher_per_neuron = torch.zeros(self.out_features, device=grad.device)
                fisher_per_neuron.scatter_add_(0, row_indices, grad.pow(2))
                
                self.fisher_accumulator += fisher_per_neuron
                self.fisher_count += 1
            return grad
        
        self._grad_hook = self.weight_values.register_hook(hook)
    
    def detach_importance_hooks(self):
        if self._grad_hook is not None:
            self._grad_hook.remove()
            self._grad_hook = None
    
    def update_neuron_importance(self):
        if self.fisher_count > 0:
            avg_fisher = self.fisher_accumulator / self.fisher_count
            self.neuron_importance = 0.9 * self.neuron_importance + 0.1 * avg_fisher
            self.fisher_accumulator.zero_()
            self.fisher_count = 0
    
    def get_connection_importance(self) -> torch.Tensor:
        return self.connection_importance.clone()
    
    def get_neuron_importance(self) -> torch.Tensor:
        self.update_neuron_importance()
        return self.neuron_importance.clone()
    
    @torch.no_grad()
    def prune_neurons(self, optimizer: Optimizer, prune_ratio: float = 0.1) -> int:
        if prune_ratio <= 0 or self.out_features <= 1:
            return 0
        
        importance = self.get_neuron_importance()
        n_prune = max(1, int(self.out_features * prune_ratio))
        n_keep = max(1, self.out_features - n_prune)
        
        _, keep_indices = torch.topk(importance, n_keep, largest=True)
        keep_indices = keep_indices.sort().values
        
        return self._prune_neurons_by_indices(optimizer, keep_indices)
    
    @torch.no_grad()
    def _prune_neurons_by_indices(self, optimizer: Optimizer, 
                                   keep_indices: torch.Tensor) -> int:
        if keep_indices.numel() >= self.out_features:
            return 0
        
        n_prune = self.out_features - keep_indices.numel()
        device = self.weight_values.device
        keep_indices = keep_indices.to(device)
        
        # 高效方法：使用张量操作创建查找表
        row_indices = self.edge_indices[0]
        keep_lookup = torch.zeros(self.out_features, dtype=torch.bool, device=device)
        keep_lookup[keep_indices] = True
        keep_mask = keep_lookup[row_indices]
        
        self._prune_connections_by_mask(optimizer, keep_mask)
        
        old_to_new = torch.zeros(self.out_features, dtype=torch.long, device=device)
        old_to_new[keep_indices] = torch.arange(keep_indices.numel(), device=device)
        self.edge_indices[0] = old_to_new[self.edge_indices[0]]
        
        old_out = self.out_features
        self.out_features = keep_indices.numel()
        
        if self.bias is not None:
            old_bias = self.bias
            new_bias = nn.Parameter(old_bias.data[keep_indices].clone())
            self._migrate_param_state(optimizer, old_bias, new_bias, keep_indices, dim=0)
            self.bias = new_bias
        
        self.neuron_importance = self.neuron_importance[keep_indices].clone()
        self.fisher_accumulator = torch.zeros(self.out_features, device=device)
        
        self._pruned_neurons += n_prune
        
        return n_prune
    
    @torch.no_grad()
    def prune_connections(self, optimizer: Optimizer, prune_ratio: float = 0.1) -> int:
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
    def _prune_connections_by_mask(self, optimizer: Optimizer, 
                                    keep_mask: torch.Tensor) -> int:
        num_before = self.num_connections
        keep_indices = torch.where(keep_mask)[0]
        
        if keep_indices.numel() >= num_before:
            return 0
        
        if keep_indices.numel() == 0:
            best_idx = torch.argmax(self.connection_importance)
            keep_indices = best_idx.unsqueeze(0)
        
        old_weights = self.weight_values
        
        new_indices = self.edge_indices[:, keep_indices].clone()
        new_weights = old_weights.data[keep_indices].clone()
        new_importance = self.connection_importance[keep_indices].clone()
        
        self.edge_indices = new_indices
        self.weight_values = nn.Parameter(new_weights)
        self.connection_importance = new_importance
        
        self._migrate_param_state(optimizer, old_weights, self.weight_values, keep_indices, dim=0)
        
        num_pruned = num_before - self.num_connections
        self._pruned_connections += num_pruned
        
        return num_pruned
    
    @torch.no_grad()
    def prune_dead_neurons(self, optimizer: Optimizer) -> Tuple[int, Optional[torch.Tensor]]:
        row_indices = self.edge_indices[0]
        alive_neurons = torch.unique(row_indices).sort().values
        
        if alive_neurons.numel() >= self.out_features:
            return 0, None
        
        dead_count = self.out_features - alive_neurons.numel()
        device = self.edge_indices.device
        
        old_to_new = torch.zeros(self.out_features, dtype=torch.long, device=device)
        old_to_new[alive_neurons] = torch.arange(alive_neurons.numel(), device=device)
        self.edge_indices[0] = old_to_new[self.edge_indices[0]]
        
        old_out = self.out_features
        self.out_features = alive_neurons.numel()
        
        if self.bias is not None:
            old_bias = self.bias
            new_bias = nn.Parameter(old_bias.data[alive_neurons].clone())
            self._migrate_param_state(optimizer, old_bias, new_bias, alive_neurons, dim=0)
            self.bias = new_bias
        
        self.neuron_importance = self.neuron_importance[alive_neurons].clone()
        self.fisher_accumulator = torch.zeros(self.out_features, device=device)
        
        self._pruned_neurons += dead_count
        
        return dead_count, alive_neurons
    
    @torch.no_grad()
    def grow_neurons(self, optimizer: Optimizer, n_new: int,
                     strategy: str = 'mitosis') -> int:
        if n_new <= 0:
            return 0
        
        device = self.weight_values.device
        old_out = self.out_features
        
        if strategy == 'mitosis':
            importance = self.get_neuron_importance()
            _, parent_indices = torch.topk(importance, min(n_new, self.out_features))
            
            new_connections_list = []
            new_weights_list = []
            
            for i, parent_idx in enumerate(parent_indices):
                mask = self.edge_indices[0] == parent_idx
                parent_cols = self.edge_indices[1, mask]
                parent_weights = self.weight_values[mask]
                
                if parent_cols.numel() == 0:
                    continue
                
                child_idx = self.out_features + i
                child_rows = torch.full((parent_cols.numel(),), child_idx, device=device)
                new_connections_list.append(torch.stack([child_rows, parent_cols]))
                
                noise_scale = 0.1 * parent_weights.std()
                child_weights = parent_weights.clone() + noise_scale * torch.randn_like(parent_weights)
                new_weights_list.append(child_weights)
            
            if not new_connections_list:
                return 0
            
            new_indices = torch.cat(new_connections_list, dim=1)
            new_weights = torch.cat(new_weights_list)
            
        else:
            n_new_connections = n_new * self.in_features
            new_rows = torch.arange(n_new, device=device).repeat_interleave(self.in_features) + self.out_features
            new_cols = torch.arange(self.in_features, device=device).repeat(n_new)
            new_indices = torch.stack([new_rows, new_cols])
            
            std = math.sqrt(2.0 / self.in_features)
            new_weights = torch.randn(n_new_connections, device=device) * std
        
        old_weights = self.weight_values
        self.edge_indices = torch.cat([self.edge_indices, new_indices], dim=1)
        new_weight_values = nn.Parameter(torch.cat([old_weights.data, new_weights]))
        # 生长会创建新的 Parameter；必须同步替换优化器参数组，避免新增连接处于冻结状态。
        self._grow_param_state(optimizer, old_weights, new_weight_values, new_weights.numel(), dim=0)
        self.weight_values = new_weight_values

        actual_new = new_indices[0].max().item() - old_out + 1
        self.out_features = old_out + actual_new

        if self.bias is not None:
            old_bias = self.bias
            new_bias_values = torch.zeros(actual_new, device=device)
            new_bias = nn.Parameter(torch.cat([old_bias.data, new_bias_values]))
            self._grow_param_state(optimizer, old_bias, new_bias, actual_new, dim=0)
            self.bias = new_bias

        self.connection_importance = torch.cat([
            self.connection_importance,
            torch.ones(new_weights.numel(), device=device)
        ])
        self.neuron_importance = torch.cat([
            self.neuron_importance,
            torch.ones(actual_new, device=device)
        ])
        self.fisher_accumulator = torch.zeros(self.out_features, device=device)

        self._grown_neurons += actual_new
        
        return actual_new
    
    @torch.no_grad()
    def grow_connections(self, optimizer: Optimizer, n_new: int) -> int:
        """
        连接级生长 (优化版本)
        
        使用随机采样而非遍历所有可能连接，大幅提高效率。
        """
        if n_new <= 0:
            return 0
        
        device = self.weight_values.device
        max_possible = self.out_features * self.in_features
        
        # 如果已经是满连接，无法生长
        if self.num_connections >= max_possible:
            return 0
        
        # 高效方法：将现有连接编码为整数以加速查找
        existing_encoded = (self.edge_indices[0] * self.in_features + 
                           self.edge_indices[1])
        existing_set = set(existing_encoded.tolist())
        
        # 随机采样候选连接
        new_connections = []
        attempts = 0
        max_attempts = n_new * 10
        
        while len(new_connections) < n_new and attempts < max_attempts:
            i = random.randint(0, self.out_features - 1)
            j = random.randint(0, self.in_features - 1)
            
            encoded = i * self.in_features + j
            
            if encoded not in existing_set:
                existing_set.add(encoded)
                new_connections.append((i, j))
            
            attempts += 1
        
        if not new_connections:
            return 0
        
        n_actual = len(new_connections)
        new_rows = torch.tensor([c[0] for c in new_connections], device=device)
        new_cols = torch.tensor([c[1] for c in new_connections], device=device)
        new_indices = torch.stack([new_rows, new_cols])
        
        std = math.sqrt(2.0 / self.in_features) * 0.1
        new_weights = torch.randn(n_actual, device=device) * std
        
        old_weights = self.weight_values
        self.edge_indices = torch.cat([self.edge_indices, new_indices], dim=1)
        new_weight_values = nn.Parameter(torch.cat([old_weights.data, new_weights]))
        # 连接级生长同样需要把 optimizer.param_groups 指向新 Parameter。
        self._grow_param_state(optimizer, old_weights, new_weight_values, n_actual, dim=0)
        self.weight_values = new_weight_values

        self.connection_importance = torch.cat([
            self.connection_importance,
            torch.ones(n_actual, device=device)
        ])

        self._grown_connections += n_actual
        
        return n_actual
    
    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               neuron_prune_ratio: float = 0.1,
               connection_prune_ratio: float = 0.1,
               neuron_grow_ratio: float = 0.05,
               connection_grow_ratio: float = 0.05,
               enable_passive_death: bool = True) -> Dict:
        """DPPHybrid 双粒度进化接口"""
        stats = {
            'before_neurons': self.out_features,
            'before_connections': self.num_connections,
            'pruned_connections': 0,
            'pruned_neurons_passive': 0,
            'pruned_neurons_active': 0,
            'grown_connections': 0,
            'grown_neurons': 0,
        }
        
        # 1. 连接级剪枝
        if connection_prune_ratio > 0:
            stats['pruned_connections'] = self.prune_connections(optimizer, connection_prune_ratio)
        
        # 2. 被动神经元死亡（DPP协同原则：只有所有连接死亡才删除神经元）
        if enable_passive_death:
            dead_count, alive_indices = self.prune_dead_neurons(optimizer)
            stats['pruned_neurons_passive'] = dead_count
        
        # 3. 主动神经元剪枝 - 已禁用（违反DPP协同原则）
        # DPP原则：不能因为神经元重要性低就删除，只能通过被动死亡删除
        # if neuron_prune_ratio > 0:
        #     stats['pruned_neurons_active'] = self.prune_neurons(optimizer, neuron_prune_ratio)
        stats['pruned_neurons_active'] = 0  # 始终为0，遵循协同原则
        
        # 4. 连接级生长
        if connection_grow_ratio > 0 and stats['pruned_connections'] > 0:
            n_grow = int(stats['pruned_connections'] * connection_grow_ratio)
            stats['grown_connections'] = self.grow_connections(optimizer, n_grow)
        
        # 5. 神经元生长（恢复被动死亡损失的容量）
        if neuron_grow_ratio > 0:
            # 只基于被动死亡数量生长，不计入主动剪枝
            if stats['pruned_neurons_passive'] > 0:
                n_grow = max(1, int(stats['pruned_neurons_passive'] * neuron_grow_ratio))
                stats['grown_neurons'] = self.grow_neurons(optimizer, n_grow, strategy='mitosis')
        
        stats['after_neurons'] = self.out_features
        stats['after_connections'] = self.num_connections
        stats['sparsity'] = self.sparsity
        stats['neuron_sparsity'] = self.neuron_sparsity
        
        return stats
    
    @torch.no_grad()
    def prune_in_features(self, optimizer: Optimizer, keep_indices: torch.Tensor) -> int:
        if keep_indices.numel() >= self.in_features:
            return 0
        
        device = self.edge_indices.device
        keep_indices = keep_indices.to(device)
        
        # 高效方法：使用张量操作创建查找表
        col_indices = self.edge_indices[1]
        keep_lookup = torch.zeros(self.in_features, dtype=torch.bool, device=device)
        keep_lookup[keep_indices] = True
        keep_mask = keep_lookup[col_indices]
        
        num_pruned = self._prune_connections_by_mask(optimizer, keep_mask)
        
        old_to_new = torch.zeros(self.in_features, dtype=torch.long, device=device)
        old_to_new[keep_indices] = torch.arange(keep_indices.numel(), device=device)
        self.edge_indices[1] = old_to_new[self.edge_indices[1]]
        
        self.in_features = keep_indices.numel()
        
        return num_pruned
    
    @torch.no_grad()
    def grow_in_features(self, optimizer: Optimizer, n_new: int) -> int:
        self.in_features += n_new
        return 0
    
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
    
    def _grow_param_state(self, optimizer: Optimizer,
                          old_param: nn.Parameter, new_param: nn.Parameter,
                          n_new: int, dim: int = 0):
        """生长后迁移优化器状态并替换参数组引用。

        DPP 层生长会用拼接后的张量生成新 Parameter。若不替换
        optimizer.param_groups，优化器仍持有旧参数引用，新生连接不会参与更新。
        """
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
            if isinstance(value, torch.Tensor):
                if value.dim() == 0:
                    new_state[key] = value.clone()
                elif value.shape == old_param.shape:
                    ext_shape = list(value.shape)
                    ext_shape[dim] = n_new
                    if 'exp_avg_sq' in key:
                        # Adam 二阶矩继承层内平均方差，避免新生参数获得异常大的有效学习率。
                        extension = torch.full(ext_shape, value.mean().item(), device=device, dtype=value.dtype)
                    else:
                        extension = torch.zeros(ext_shape, device=device, dtype=value.dtype)
                    new_state[key] = torch.cat([value, extension], dim=dim)
                else:
                    new_state[key] = value.clone()
            else:
                new_state[key] = value

        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    def get_stats(self) -> Dict:
        return {
            'in_features': self.in_features,
            'out_features': self.out_features,
            'num_connections': self.num_connections,
            'sparsity': f'{self.sparsity:.1%}',
            'neuron_sparsity': f'{self.neuron_sparsity:.1%}',
            'pruned_connections': self._pruned_connections,
            'pruned_neurons': self._pruned_neurons,
            'grown_connections': self._grown_connections,
            'grown_neurons': self._grown_neurons,
        }
    
    def extra_repr(self) -> str:
        return (f'in_features={self.in_features}, out_features={self.out_features}, '
                f'connections={self.num_connections}, sparsity={self.sparsity:.1%}')


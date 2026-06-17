# -*- coding: utf-8 -*-
"""
DPPConnectionLinear - 连接级进化全连接层
=====================================

支持单个连接级别的物理剪枝和生长。

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Optional, Dict, Tuple
import random
import math


class DPPConnectionLinear(nn.Module):
    """
    连接级进化全连接层
    
    使用COO稀疏格式存储连接。
    
    Args:
        in_features: 输入特征数
        out_features: 输出特征数
        bias: 是否使用偏置
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        
        self.in_features = in_features
        self.out_features = out_features
        self._original_out_features = out_features
        self._original_in_features = in_features
        
        # 生成全连接索引: [2, N] -> (out_idx, in_idx)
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
        
        # 连接重要性
        self.register_buffer('connection_importance', torch.zeros(num_connections))
        
        # 梯度钩子
        self._grad_hook = None
        
        # 统计
        self._pruned_connections = 0
        self._grown_connections = 0
    
    @property
    def num_connections(self) -> int:
        return self.weight_values.numel()
    
    @property
    def max_connections(self) -> int:
        return self._original_out_features * self._original_in_features
    
    @property
    def sparsity(self) -> float:
        if self.max_connections == 0:
            return 0.0
        return 1.0 - (self.num_connections / self.max_connections)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：稀疏矩阵乘法"""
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
        """挂载重要性评估钩子"""
        if self._grad_hook is not None:
            return
        
        def hook(grad):
            if grad is not None:
                importance = (self.weight_values.detach().abs() * grad.abs())
                
                if self.connection_importance.sum() == 0:
                    self.connection_importance = importance
                else:
                    self.connection_importance = (
                        0.9 * self.connection_importance + 0.1 * importance
                    )
            return grad
        
        self._grad_hook = self.weight_values.register_hook(hook)
    
    def detach_importance_hooks(self):
        """移除重要性评估钩子"""
        if self._grad_hook is not None:
            self._grad_hook.remove()
            self._grad_hook = None
    
    def get_connection_importance(self) -> torch.Tensor:
        """获取连接重要性"""
        if self.connection_importance.sum() == 0:
            return self.weight_values.abs().detach()
        return self.connection_importance.clone()
    
    @torch.no_grad()
    def prune_connections(self, optimizer: Optimizer, prune_ratio: float = 0.1) -> int:
        """连接级剪枝"""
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
        """根据mask剪枝"""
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
        
        self._migrate_prune_state(optimizer, old_weights, self.weight_values, keep_indices)
        
        num_pruned = num_before - self.num_connections
        self._pruned_connections += num_pruned
        
        return num_pruned
    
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
        self.weight_values = nn.Parameter(torch.cat([old_weights.data, new_weights]))
        
        self.connection_importance = torch.cat([
            self.connection_importance,
            torch.zeros(n_actual, device=device)
        ])
        
        self._migrate_grow_state(optimizer, old_weights, self.weight_values, n_actual)
        
        self._grown_connections += n_actual
        
        return n_actual
    
    @torch.no_grad()
    def prune_in_features(self, optimizer: Optimizer,
                          keep_indices: torch.Tensor) -> int:
        """输入特征剪枝（级联触发）"""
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
        """输入特征生长（级联触发）"""
        self.in_features += n_new
        return 0
    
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
               connection_grow_ratio: float = 0.05) -> Dict:
        """执行连接级进化"""
        stats = {
            'before_connections': self.num_connections,
            'pruned_connections': 0,
            'grown_connections': 0,
        }
        
        if connection_prune_ratio > 0:
            stats['pruned_connections'] = self.prune_connections(
                optimizer, connection_prune_ratio
            )
        
        if connection_grow_ratio > 0 and stats['pruned_connections'] > 0:
            n_grow = max(1, int(stats['pruned_connections'] * connection_grow_ratio))
            stats['grown_connections'] = self.grow_connections(optimizer, n_grow)
        
        stats['after_connections'] = self.num_connections
        stats['sparsity'] = self.sparsity
        
        return stats
    
    def get_stats(self) -> Dict:
        return {
            'in_features': self.in_features,
            'out_features': self.out_features,
            'num_connections': self.num_connections,
            'sparsity': f'{self.sparsity:.1%}',
            'pruned_connections': self._pruned_connections,
            'grown_connections': self._grown_connections,
        }

    def extra_repr(self) -> str:
        return (f'in_features={self.in_features}, out_features={self.out_features}, '
                f'connections={self.num_connections}, sparsity={self.sparsity:.1%}')


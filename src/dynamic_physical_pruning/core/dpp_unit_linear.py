# -*- coding: utf-8 -*-
"""
DPPUnitLinear - 神经元级进化全连接层
=================================

支持神经元级（输出维度级）的物理剪枝和生长。

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Optional, Dict

from .optimizer_utils import OptimizerPatcher
from .importance_evaluator import FisherImportanceEvaluator


class DPPUnitLinear(nn.Module):
    """
    神经元级进化全连接层
    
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
        
        # 权重参数: [Out, In]
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
        
        # Kaiming初始化
        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')
        
        # Fisher重要性评估器
        # EMA因子0.9（比0.99更激进，让重要性分数更快反映真实情况）
        self.evaluator = FisherImportanceEvaluator(self, beta=0.9)
        
        # 统计
        self._pruned_neurons = 0
        self._grown_neurons = 0
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        if self.training and self.evaluator.hook_handle is None:
            self.evaluator.attach()
        elif not self.training and self.evaluator.hook_handle is not None:
            self.evaluator.detach()
        
        return F.linear(x, self.weight, self.bias)
    
    @property
    def neuron_sparsity(self) -> float:
        """神经元稀疏度"""
        return 1.0 - (self.out_features / self._original_out_features)
    
    def get_neuron_importance(self) -> torch.Tensor:
        """获取神经元重要性分数"""
        return self.evaluator.get_score()
    
    def attach_importance_hooks(self):
        """挂载重要性评估钩子"""
        self.evaluator.attach()
    
    def detach_importance_hooks(self):
        """移除重要性评估钩子"""
        self.evaluator.detach()

    @torch.no_grad()
    def prune_neurons(self, optimizer: Optimizer, prune_ratio: float = 0.1,
                      min_neurons: int = 1) -> int:
        """
        剪枝神经元
        
        Args:
            optimizer: 优化器
            prune_ratio: 剪枝比例
            min_neurons: 最小保留神经元数
            
        Returns:
            剪枝的神经元数
        """
        if prune_ratio <= 0 or self.out_features <= min_neurons:
            return 0
        
        importance = self.get_neuron_importance()
        
        n_prune = max(1, int(self.out_features * prune_ratio))
        n_keep = max(min_neurons, self.out_features - n_prune)
        
        _, keep_indices = torch.topk(importance, n_keep, largest=True)
        keep_indices = keep_indices.sort().values
        
        return self._prune_neurons_by_indices(optimizer, keep_indices)
    
    @torch.no_grad()
    def _prune_neurons_by_indices(self, optimizer: Optimizer,
                                   keep_indices: torch.Tensor) -> int:
        """根据索引剪枝神经元"""
        if keep_indices.numel() >= self.out_features:
            return 0
        
        device = self.weight.device
        keep_indices = keep_indices.to(device)
        n_prune = self.out_features - keep_indices.numel()
        
        old_weight = self.weight
        old_bias = self.bias
        
        # 切片
        new_weight_data = old_weight.data.index_select(0, keep_indices).clone()
        self.weight = nn.Parameter(new_weight_data)
        
        if old_bias is not None:
            new_bias_data = old_bias.data.index_select(0, keep_indices).clone()
            self.bias = nn.Parameter(new_bias_data)
            OptimizerPatcher.patch_optimizer(optimizer, old_bias, self.bias, keep_indices, dim=0)
        
        OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=0)
        
        self.out_features = keep_indices.numel()
        self.evaluator.reset()
        
        self._pruned_neurons += n_prune
        
        del old_weight, old_bias
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        return n_prune

    @torch.no_grad()
    def prune_in_features(self, optimizer: Optimizer, 
                          keep_indices: torch.Tensor) -> int:
        """剪枝输入特征（级联触发）"""
        if keep_indices.numel() >= self.in_features:
            return 0
        
        device = self.weight.device
        keep_indices = keep_indices.to(device)
        n_prune = self.in_features - keep_indices.numel()
        
        old_weight = self.weight
        
        new_weight_data = old_weight.data.index_select(1, keep_indices).clone()
        self.weight = nn.Parameter(new_weight_data)
        
        OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=1)
        
        self.in_features = keep_indices.numel()
        
        del old_weight
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        return n_prune

    @torch.no_grad()
    def grow_neurons(self, optimizer: Optimizer, n_new: int,
                     strategy: str = 'mitosis',
                     noise_scale: float = 0.01) -> int:
        """生长神经元"""
        if n_new <= 0:
            return 0
        
        device = self.weight.device
        old_weight = self.weight
        old_bias = self.bias
        
        if strategy == 'mitosis':
            importance = self.get_neuron_importance()
            _, parent_indices = torch.topk(importance, min(n_new, self.out_features))
            parent_indices = parent_indices.to(device)
            
            parent_weights = old_weight.data.index_select(0, parent_indices)
            
            # 正交噪声
            noise = torch.randn_like(parent_weights)
            w_flat = parent_weights
            n_flat = noise
            
            dot_nw = (n_flat * w_flat).sum(dim=1, keepdim=True)
            dot_ww = (w_flat * w_flat).sum(dim=1, keepdim=True) + 1e-8
            
            proj = (dot_nw / dot_ww) * w_flat
            noise_ortho = n_flat - proj
            
            w_norm = w_flat.norm(dim=1, keepdim=True)
            n_norm = noise_ortho.norm(dim=1, keepdim=True) + 1e-8
            
            final_noise = noise_ortho * (noise_scale * w_norm / n_norm)
            extension_weight = parent_weights + final_noise
            
            if old_bias is not None:
                extension_bias = old_bias.data.index_select(0, parent_indices)
            else:
                extension_bias = None
        else:
            extension_weight = torch.randn(n_new, self.in_features, device=device)
            nn.init.kaiming_normal_(extension_weight, mode='fan_out', nonlinearity='relu')
            
            if old_bias is not None:
                extension_bias = torch.zeros(n_new, device=device)
            else:
                extension_bias = None
        
        new_weight_data = torch.cat([old_weight.data, extension_weight], dim=0)
        self.weight = nn.Parameter(new_weight_data)
        
        if old_bias is not None and extension_bias is not None:
            new_bias_data = torch.cat([old_bias.data, extension_bias], dim=0)
            self.bias = nn.Parameter(new_bias_data)
            OptimizerPatcher.patch_optimizer_growth(optimizer, old_bias, self.bias, n_new, dim=0)
        
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=0)
        
        self.out_features += n_new
        self.evaluator.reset()
        
        self._grown_neurons += n_new
        
        del old_weight, old_bias
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        return n_new

    @torch.no_grad()
    def grow_in_features(self, optimizer: Optimizer, n_new: int,
                         noise_scale: float = 1e-6) -> int:
        """生长输入特征（级联触发）"""
        if n_new <= 0:
            return 0
        
        device = self.weight.device
        old_weight = self.weight
        
        extension_weight = torch.randn(self.out_features, n_new, device=device) * noise_scale
        new_weight_data = torch.cat([old_weight.data, extension_weight], dim=1)
        self.weight = nn.Parameter(new_weight_data)
        
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=1)
        
        self.in_features += n_new
        
        del old_weight
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        return n_new

    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               neuron_prune_ratio: float = 0.1,
               neuron_grow_ratio: float = 0.05,
               min_neurons: int = 1) -> Dict:
        """执行神经元级进化"""
        stats = {
            'before_neurons': self.out_features,
            'pruned_neurons': 0,
            'grown_neurons': 0,
        }
        
        if neuron_prune_ratio > 0:
            stats['pruned_neurons'] = self.prune_neurons(
                optimizer, neuron_prune_ratio, min_neurons
            )
        
        if neuron_grow_ratio > 0 and stats['pruned_neurons'] > 0:
            n_grow = max(1, int(stats['pruned_neurons'] * neuron_grow_ratio))
            stats['grown_neurons'] = self.grow_neurons(optimizer, n_grow, strategy='mitosis')
        
        stats['after_neurons'] = self.out_features
        stats['neuron_sparsity'] = self.neuron_sparsity
        
        return stats
    
    def get_stats(self) -> Dict:
        """获取层统计信息"""
        return {
            'in_features': self.in_features,
            'out_features': self.out_features,
            'neuron_sparsity': f'{self.neuron_sparsity:.1%}',
            'pruned_neurons': self._pruned_neurons,
            'grown_neurons': self._grown_neurons,
        }

    def extra_repr(self) -> str:
        return (f'in_features={self.in_features}, out_features={self.out_features}, '
                f'neuron_sparsity={self.neuron_sparsity:.1%}, bias={self.bias is not None}')


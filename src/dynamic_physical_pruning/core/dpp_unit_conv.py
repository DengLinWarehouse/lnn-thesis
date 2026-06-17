# -*- coding: utf-8 -*-
"""
DPPUnitConv2d - 神经元级进化卷积层
===============================

支持Filter级（输出通道级）的物理剪枝和生长。

特性：
1. Filter Pruning: 基于Fisher信息删除不重要的输出通道
2. Filter Growth: 基于Mitosis策略复制高重要性Filter
3. 自动级联同步输入通道变化

创建日期: 2025-12-25
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Union, Tuple, Optional, Dict

from .optimizer_utils import OptimizerPatcher
from .importance_evaluator import FisherImportanceEvaluator


class DPPUnitConv2d(nn.Module):
    """
    神经元级进化卷积层
    
    支持Filter级别的剪枝和生长操作，适用于ResNet等CNN架构。
    
    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核大小
        stride: 步长
        padding: 填充
        dilation: 膨胀
        groups: 分组（目前仅支持1）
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
        self.groups = groups
        
        assert groups == 1, "DPPUnitConv2d currently only supports groups=1"
        
        # 权重参数: [Out, In, K, K]
        self.weight = nn.Parameter(torch.Tensor(
            out_channels, in_channels, *self.kernel_size
        ))
        
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_channels))
        else:
            self.register_parameter('bias', None)
            
        # Kaiming初始化
        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')
            
        # Fisher重要性评估器
        # EMA因子0.9（比0.99更激进，让重要性分数更快反映真实情况）
        self.evaluator = FisherImportanceEvaluator(self, beta=0.9)
        
        # 统计
        self._pruned_filters = 0
        self._grown_filters = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        # 训练时自动挂载评估器钩子
        if self.training and self.evaluator.hook_handle is None:
            self.evaluator.attach()
        elif not self.training and self.evaluator.hook_handle is not None:
            self.evaluator.detach()
            
        return F.conv2d(
            x, self.weight, self.bias, 
            self.stride, self.padding, self.dilation, self.groups
        )
    
    @property
    def filter_sparsity(self) -> float:
        """Filter稀疏度（相对于原始通道数）"""
        return 1.0 - (self.out_channels / self._original_out_channels)
    
    def get_filter_importance(self) -> torch.Tensor:
        """获取Filter重要性分数"""
        return self.evaluator.get_score()
    
    def get_importance_scores(self) -> torch.Tensor:
        """获取重要性分数 (get_filter_importance的别名)"""
        return self.get_filter_importance()
    
    def attach_importance_hooks(self):
        """挂载重要性评估钩子"""
        self.evaluator.attach()
    
    def detach_importance_hooks(self):
        """移除重要性评估钩子"""
        self.evaluator.detach()
    
    def reset_importance(self):
        """重置重要性分数"""
        self.evaluator.reset()

    @torch.no_grad()
    def prune_out_channels(self, optimizer: Optimizer, 
                           keep_indices: torch.Tensor) -> int:
        """
        剪枝输出通道（根据索引）
        
        Args:
            optimizer: 优化器
            keep_indices: 保留的输出通道索引
            
        Returns:
            剪枝的通道数
        """
        return self._prune_filters_by_indices(optimizer, keep_indices)
    
    @torch.no_grad()
    def grow_out_channels(self, optimizer: Optimizer, n_new: int,
                          strategy: str = 'mitosis', noise_scale: float = 0.01) -> int:
        """生长输出通道 (grow_filters的别名)"""
        return self.grow_filters(optimizer, n_new, strategy, noise_scale)

    @torch.no_grad()
    def prune_filters(self, optimizer: Optimizer, prune_ratio: float = 0.1,
                      min_filters: int = 1) -> int:
        """
        基于Fisher重要性剪枝输出Filter
        
        Args:
            optimizer: 优化器
            prune_ratio: 剪枝比例
            min_filters: 最小保留Filter数
            
        Returns:
            实际剪枝的Filter数
        """
        if prune_ratio <= 0 or self.out_channels <= min_filters:
            return 0
        
        importance = self.get_filter_importance()
        
        n_prune = max(1, int(self.out_channels * prune_ratio))
        n_keep = max(min_filters, self.out_channels - n_prune)
        
        _, keep_indices = torch.topk(importance, n_keep, largest=True)
        keep_indices = keep_indices.sort().values
        
        return self._prune_filters_by_indices(optimizer, keep_indices)
    
    @torch.no_grad()
    def _prune_filters_by_indices(self, optimizer: Optimizer, 
                                   keep_indices: torch.Tensor) -> int:
        """根据索引剪枝Filter"""
        if keep_indices.numel() >= self.out_channels:
            return 0
        
        device = self.weight.device
        keep_indices = keep_indices.to(device)
        n_prune = self.out_channels - keep_indices.numel()
        
        # 保存旧参数
        old_weight = self.weight
        old_bias = self.bias
        
        # 切片权重 (dim=0 for output channels)
        new_weight_data = old_weight.data.index_select(0, keep_indices).clone()
        self.weight = nn.Parameter(new_weight_data)
        
        # 切片bias
        if old_bias is not None:
            new_bias_data = old_bias.data.index_select(0, keep_indices).clone()
            self.bias = nn.Parameter(new_bias_data)
            OptimizerPatcher.patch_optimizer(optimizer, old_bias, self.bias, keep_indices, dim=0)
        
        # 迁移优化器状态
        OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=0)
        
        # 更新维度
        old_out = self.out_channels
        self.out_channels = keep_indices.numel()
        
        # 重置评估器
        self.evaluator.reset()
        
        self._pruned_filters += n_prune
        
        del old_weight, old_bias
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        return n_prune

    @torch.no_grad()
    def prune_in_channels(self, optimizer: Optimizer, 
                          keep_indices: torch.Tensor) -> int:
        """
        剪枝输入通道（级联触发）
        
        当上一层剪枝输出通道后，本层需要同步剪枝输入通道。
        
        Args:
            optimizer: 优化器
            keep_indices: 保留的输入通道索引
            
        Returns:
            删除的输入通道数
        """
        if keep_indices.numel() >= self.in_channels:
            return 0
        
        device = self.weight.device
        keep_indices = keep_indices.to(device)
        n_prune = self.in_channels - keep_indices.numel()
        
        old_weight = self.weight
        
        # 切片权重 (dim=1 for input channels)
        new_weight_data = old_weight.data.index_select(1, keep_indices).clone()
        self.weight = nn.Parameter(new_weight_data)
        
        # 迁移优化器状态
        OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=1)
        
        # 更新维度
        self.in_channels = keep_indices.numel()
        
        del old_weight
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        return n_prune

    @torch.no_grad()
    def grow_filters(self, optimizer: Optimizer, n_new: int,
                     strategy: str = 'mitosis',
                     noise_scale: float = 0.01) -> int:
        """
        生长输出Filter
        
        Args:
            optimizer: 优化器
            n_new: 要添加的Filter数
            strategy: 'mitosis' (有丝分裂) 或 'random' (随机初始化)
            noise_scale: 噪声缩放因子
            
        Returns:
            实际添加的Filter数
        """
        if n_new <= 0:
            return 0
        
        device = self.weight.device
        old_weight = self.weight
        old_bias = self.bias
        
        if strategy == 'mitosis':
            # 选择高重要性Filter作为父代
            importance = self.get_filter_importance()
            _, parent_indices = torch.topk(importance, min(n_new, self.out_channels))
            parent_indices = parent_indices.to(device)
            
            # 复制父代权重
            parent_weights = old_weight.data.index_select(0, parent_indices)
            
            # 正交噪声扰动
            noise = torch.randn_like(parent_weights)
            
            # Gram-Schmidt正交化
            w_flat = parent_weights.flatten(1)
            n_flat = noise.flatten(1)
            
            dot_nw = (n_flat * w_flat).sum(dim=1, keepdim=True)
            dot_ww = (w_flat * w_flat).sum(dim=1, keepdim=True) + 1e-8
            
            proj = (dot_nw / dot_ww) * w_flat
            noise_ortho = (n_flat - proj).view_as(parent_weights)
            
            # 缩放噪声
            w_norm = w_flat.norm(dim=1, keepdim=True).view(-1, 1, 1, 1)
            n_norm = noise_ortho.flatten(1).norm(dim=1, keepdim=True).view(-1, 1, 1, 1) + 1e-8
            
            final_noise = noise_ortho * (noise_scale * w_norm / n_norm)
            
            extension_weight = parent_weights + final_noise
            
            if old_bias is not None:
                extension_bias = old_bias.data.index_select(0, parent_indices)
            else:
                extension_bias = None
        else:
            # 随机初始化
            ext_shape = (n_new, self.in_channels, *self.kernel_size)
            extension_weight = torch.randn(ext_shape, device=device)
            nn.init.kaiming_normal_(extension_weight, mode='fan_out', nonlinearity='relu')
            
            if old_bias is not None:
                extension_bias = torch.zeros(n_new, device=device)
            else:
                extension_bias = None
        
        # 拼接
        new_weight_data = torch.cat([old_weight.data, extension_weight], dim=0)
        self.weight = nn.Parameter(new_weight_data)
        
        if old_bias is not None and extension_bias is not None:
            new_bias_data = torch.cat([old_bias.data, extension_bias], dim=0)
            self.bias = nn.Parameter(new_bias_data)
            OptimizerPatcher.patch_optimizer_growth(optimizer, old_bias, self.bias, n_new, dim=0)
        
        # 迁移优化器状态
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=0)
        
        # 更新维度
        self.out_channels += n_new
        
        # 重置评估器
        self.evaluator.reset()
        
        self._grown_filters += n_new
        
        del old_weight, old_bias
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        return n_new

    @torch.no_grad()
    def grow_in_channels(self, optimizer: Optimizer, n_new: int,
                         noise_scale: float = 1e-6) -> int:
        """
        生长输入通道（级联触发）
        
        Args:
            optimizer: 优化器
            n_new: 新增的输入通道数
            noise_scale: 初始化噪声
            
        Returns:
            实际添加的通道数
        """
        if n_new <= 0:
            return 0
        
        device = self.weight.device
        old_weight = self.weight
        
        # 扩展权重
        ext_shape = (self.out_channels, n_new, *self.kernel_size)
        extension_weight = torch.randn(ext_shape, device=device) * noise_scale
        
        new_weight_data = torch.cat([old_weight.data, extension_weight], dim=1)
        self.weight = nn.Parameter(new_weight_data)
        
        # 迁移优化器状态
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=1)
        
        # 更新维度
        self.in_channels += n_new
        
        del old_weight
        torch.cuda.empty_cache() if torch.cuda.is_available() else None
        
        return n_new

    @torch.no_grad()
    def evolve(self, optimizer: Optimizer,
               filter_prune_ratio: float = 0.1,
               filter_grow_ratio: float = 0.05,
               min_filters: int = 1) -> Dict:
        """
        执行神经元级进化
        
        Args:
            optimizer: 优化器
            filter_prune_ratio: Filter剪枝比例
            filter_grow_ratio: Filter生长比例
            min_filters: 最小Filter数
            
        Returns:
            进化统计字典
        """
        stats = {
            'before_filters': self.out_channels,
            'pruned_filters': 0,
            'grown_filters': 0,
        }
        
        # 1. Filter剪枝
        if filter_prune_ratio > 0:
            stats['pruned_filters'] = self.prune_filters(
                optimizer, filter_prune_ratio, min_filters
            )
        
        # 2. Filter生长（基于剪枝数量）
        if filter_grow_ratio > 0 and stats['pruned_filters'] > 0:
            n_grow = max(1, int(stats['pruned_filters'] * filter_grow_ratio))
            stats['grown_filters'] = self.grow_filters(optimizer, n_grow, strategy='mitosis')
        
        stats['after_filters'] = self.out_channels
        stats['filter_sparsity'] = self.filter_sparsity
        
        return stats
    
    def get_stats(self) -> Dict:
        """获取层统计信息"""
        return {
            'in_channels': self.in_channels,
            'out_channels': self.out_channels,
            'kernel_size': self.kernel_size,
            'filter_sparsity': f'{self.filter_sparsity:.1%}',
            'pruned_filters': self._pruned_filters,
            'grown_filters': self._grown_filters,
        }

    def extra_repr(self) -> str:
        return (f'in_channels={self.in_channels}, out_channels={self.out_channels}, '
                f'kernel_size={self.kernel_size}, stride={self.stride}, padding={self.padding}, '
                f'filter_sparsity={self.filter_sparsity:.1%}, bias={self.bias is not None}')


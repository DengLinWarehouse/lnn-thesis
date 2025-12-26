"""
ConnectionImportanceEvaluator - 连接级重要性评估器
==================================================

为 SparseLifeLinear 提供连接级的重要性评估，
用于指导剪枝和生长决策。

评估方法：
- Taylor 一阶近似：importance ≈ |w * ∂L/∂w|
- EMA 平滑：减少 batch 间的噪声

创建日期: 2025-12-16
版本: v1.0
"""

import torch
import torch.nn as nn
from typing import Optional

# 避免循环导入
# from src.core.sparse_life_linear import SparseLifeLinear


class ConnectionImportanceEvaluator:
    """
    连接级重要性评估器
    
    使用梯度钩子捕获权重梯度，计算每个连接的重要性分数。
    
    重要性计算公式：
        importance_i = |w_i| * |∂L/∂w_i|
    
    使用 EMA 平滑历史分数：
        score_t = β * score_{t-1} + (1-β) * importance_t
    
    Attributes:
        layer: 目标稀疏层
        beta: EMA 平滑系数 (0.9-0.999)
        hook_handle: 梯度钩子句柄
    """
    
    def __init__(self, layer: nn.Module, beta: float = 0.99):
        """
        Args:
            layer: SparseLifeLinear 层
            beta: EMA 平滑系数，越接近 1 越重视历史
        """
        self.layer = layer
        self.beta = beta
        self.hook_handle: Optional[torch.utils.hooks.RemovableHandle] = None
        self._is_attached = False
        
    def attach(self):
        """挂载梯度钩子，开始收集重要性信息"""
        if self._is_attached:
            return
        
        def hook(grad: torch.Tensor) -> torch.Tensor:
            """梯度钩子：计算并更新连接重要性"""
            with torch.no_grad():
                # Taylor 一阶近似：importance = |w| * |grad|
                importance = (self.layer.weight_values.abs() * grad.abs()).detach()
                
                # EMA 平滑更新
                current_importance = self.layer.connection_importance
                
                if current_importance.sum() == 0:
                    # 首次更新
                    self.layer.connection_importance = importance
                else:
                    # 检查形状是否匹配（可能因剪枝/生长而变化）
                    if current_importance.shape == importance.shape:
                        self.layer.connection_importance = (
                            self.beta * current_importance + 
                            (1 - self.beta) * importance
                        )
                    else:
                        # 形状不匹配，重置
                        self.layer.connection_importance = importance
            
            return grad  # 不修改梯度
        
        self.hook_handle = self.layer.weight_values.register_hook(hook)
        self._is_attached = True
        
    def detach(self):
        """移除梯度钩子，停止收集"""
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None
        self._is_attached = False
        
    def reset(self):
        """重置重要性分数（在结构变化后调用）"""
        device = self.layer.weight_values.device
        self.layer.connection_importance = torch.zeros(
            self.layer.num_connections, device=device
        )
        
    def get_importance(self) -> torch.Tensor:
        """
        获取当前连接重要性分数
        
        Returns:
            [num_connections] 重要性分数张量
        """
        importance = self.layer.connection_importance
        
        # 如果还没有收集到分数，返回权重绝对值作为替代
        if importance.sum() == 0:
            return self.layer.weight_values.abs().detach()
        
        return importance.detach()
    
    def get_normalized_importance(self) -> torch.Tensor:
        """
        获取归一化的连接重要性分数 (0-1 范围)
        
        Returns:
            [num_connections] 归一化的重要性分数
        """
        importance = self.get_importance()
        
        min_val = importance.min()
        max_val = importance.max()
        
        if max_val - min_val < 1e-8:
            # 所有值相同，返回均匀分布
            return torch.ones_like(importance) / importance.numel()
        
        return (importance - min_val) / (max_val - min_val)
    
    def get_statistics(self) -> dict:
        """
        获取重要性分数的统计信息
        
        Returns:
            包含 mean, std, min, max, median 的字典
        """
        importance = self.get_importance()
        
        return {
            'mean': importance.mean().item(),
            'std': importance.std().item(),
            'min': importance.min().item(),
            'max': importance.max().item(),
            'median': importance.median().item(),
            'num_connections': importance.numel(),
        }
    
    @property
    def is_attached(self) -> bool:
        """是否已挂载钩子"""
        return self._is_attached


class SparseEvolutionController:
    """
    稀疏进化控制器
    
    协调 SparseLifeLinear 层的剪枝和生长操作。
    
    功能：
    1. 管理连接重要性评估器
    2. 执行周期性的剪枝/生长操作
    3. 维护进化统计信息
    """
    
    def __init__(self, layer: nn.Module, 
                 importance_beta: float = 0.99,
                 min_connections_ratio: float = 0.05):
        """
        Args:
            layer: SparseLifeLinear 层
            importance_beta: 重要性 EMA 系数
            min_connections_ratio: 最小连接保留比例
        """
        self.layer = layer
        self.evaluator = ConnectionImportanceEvaluator(layer, beta=importance_beta)
        self.min_connections_ratio = min_connections_ratio
        
        # 统计
        self.total_pruned = 0
        self.total_grown = 0
        self.evolution_history = []
        
    def attach(self):
        """开始监控"""
        self.evaluator.attach()
        
    def detach(self):
        """停止监控"""
        self.evaluator.detach()
        
    def evolve(self, optimizer, prune_ratio: float = 0.1, 
               grow_ratio: float = 0.05) -> dict:
        """
        执行一次进化操作（剪枝 + 生长）
        
        Args:
            optimizer: 优化器
            prune_ratio: 剪枝比例
            grow_ratio: 生长比例（相对于剪枝数量）
            
        Returns:
            进化统计信息
        """
        stats = {
            'before_connections': self.layer.num_connections,
            'before_sparsity': self.layer.sparsity,
        }
        
        # 1. 剪枝
        if prune_ratio > 0:
            keep_mask = self.layer.get_pruning_candidates(prune_ratio)
            
            # 确保不低于最小连接数
            min_connections = int(self.layer.max_connections * self.min_connections_ratio)
            if keep_mask.sum() < min_connections:
                # 保留重要性最高的 min_connections 个
                importance = self.evaluator.get_importance()
                top_indices = torch.topk(importance, min_connections).indices
                keep_mask = torch.zeros_like(keep_mask)
                keep_mask[top_indices] = True
            
            num_pruned = self.layer.prune_connections(optimizer, keep_mask)
            stats['pruned'] = num_pruned
            self.total_pruned += num_pruned
            
            # 重置评估器（因为连接索引变化）
            self.evaluator.reset()
        else:
            stats['pruned'] = 0
        
        # 2. 生长
        if grow_ratio > 0:
            num_grow = int(stats.get('pruned', 0) * grow_ratio)
            if num_grow > 0:
                new_edges = self.layer.get_growth_candidates(num_grow)
                num_grown = self.layer.grow_connections(optimizer, new_edges)
                stats['grown'] = num_grown
                self.total_grown += num_grown
                
                # 重置评估器
                self.evaluator.reset()
            else:
                stats['grown'] = 0
        else:
            stats['grown'] = 0
        
        stats['after_connections'] = self.layer.num_connections
        stats['after_sparsity'] = self.layer.sparsity
        stats['net_change'] = stats['after_connections'] - stats['before_connections']
        
        self.evolution_history.append(stats)
        
        return stats
    
    def get_summary(self) -> dict:
        """获取进化总结"""
        return {
            'total_pruned': self.total_pruned,
            'total_grown': self.total_grown,
            'net_reduction': self.total_pruned - self.total_grown,
            'current_connections': self.layer.num_connections,
            'current_sparsity': self.layer.sparsity,
            'evolution_steps': len(self.evolution_history),
        }


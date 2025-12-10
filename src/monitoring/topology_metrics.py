"""
拓扑度量计算器 (Topology Metrics Calculator)

实现 Fisher 信息熵、层级熵、拓扑健康分数（THS）等度量。

参考文档：《LNN 高级优化策略 v2.4》第 2 章
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Union, Tuple, Optional
from collections import defaultdict

from src.core.life_linear import LifeLinear
from src.core.life_conv import LifeConv2d


class TopologyMetricsCalculator:
    """
    拓扑度量计算器
    
    核心功能：
    1. Fisher 信息熵（神经元级）
    2. 层级 Fisher 熵
    3. 拓扑健康分数（THS）
    4. 多时间尺度 Fisher 聚合
    """
    
    def __init__(
        self, 
        life_layers: List[Union[LifeLinear, LifeConv2d]],
        enable_multiscale: bool = False,
        beta_short: float = 0.9,
        beta_long: float = 0.999
    ):
        """
        Args:
            life_layers: 所有 Life 层的列表
            enable_multiscale: 是否启用多时间尺度 Fisher
            beta_short: 短期 Fisher EMA 衰减因子
            beta_long: 长期 Fisher EMA 衰减因子
        """
        self.life_layers = life_layers
        self.enable_multiscale = enable_multiscale
        self.beta_short = beta_short
        self.beta_long = beta_long
        
        # 多时间尺度 Fisher 存储
        if enable_multiscale:
            self.fisher_short = {}
            self.fisher_long = {}
            self.fisher_m2 = {}  # 用于计算方差的二阶矩
            self._init_multiscale_storage()
    
    def _init_multiscale_storage(self):
        """初始化多时间尺度 Fisher 存储"""
        for layer in self.life_layers:
            layer_id = id(layer)
            if isinstance(layer, LifeLinear):
                size = layer.out_features
            else:  # LifeConv2d
                size = layer.out_channels
            
            device = layer.weight.device
            self.fisher_short[layer_id] = torch.zeros(size, device=device)
            self.fisher_long[layer_id] = torch.zeros(size, device=device)
            self.fisher_m2[layer_id] = torch.zeros(size, device=device)
    
    @torch.no_grad()
    def compute_fisher_entropy(self) -> float:
        """
        计算神经元级 Fisher 信息熵
        
        公式：H_FI = -∑ p_i log(p_i)
        其中 p_i = F_i / ∑F_j
        
        Returns:
            float: Fisher 信息熵值 [0, log(N)]
        """
        all_fisher_scores = []
        
        for layer in self.life_layers:
            if hasattr(layer, 'evaluator'):
                scores = layer.evaluator.get_score()
                all_fisher_scores.append(scores)
        
        if not all_fisher_scores:
            return 0.0
        
        # 全局归一化
        flat_scores = torch.cat(all_fisher_scores)
        if flat_scores.sum() < 1e-10:
            return 0.0
        
        # 计算概率分布
        p = flat_scores / (flat_scores.sum() + 1e-10)
        
        # 计算熵（避免 log(0)）
        p_safe = torch.clamp(p, min=1e-10)
        entropy = -(p * torch.log(p_safe)).sum()
        
        return entropy.item()
    
    @torch.no_grad()
    def compute_layer_entropy(self) -> float:
        """
        计算层级 Fisher 熵
        
        衡量各层贡献的均衡性
        
        Returns:
            float: 层级熵值 [0, log(L)]
        """
        layer_fisher_sums = []
        
        for layer in self.life_layers:
            if hasattr(layer, 'evaluator'):
                scores = layer.evaluator.get_score()
                layer_fisher_sums.append(scores.sum().item())
        
        if not layer_fisher_sums:
            return 0.0
        
        # 转换为概率分布
        total = sum(layer_fisher_sums) + 1e-10
        layer_probs = np.array(layer_fisher_sums) / total
        
        # 计算熵
        layer_probs = np.clip(layer_probs, 1e-10, 1.0)
        entropy = -np.sum(layer_probs * np.log(layer_probs))
        
        return float(entropy)
    
    @torch.no_grad()
    def compute_layer_importance_distribution(self) -> Dict[str, float]:
        """
        计算每层的 Fisher 分数占比
        
        Returns:
            Dict[layer_name, importance_ratio]
        """
        layer_importance = {}
        total_fisher = 0.0
        
        # 第一遍：计算总和
        for i, layer in enumerate(self.life_layers):
            if hasattr(layer, 'evaluator'):
                scores = layer.evaluator.get_score()
                layer_sum = scores.sum().item()
                layer_importance[f'layer_{i}'] = layer_sum
                total_fisher += layer_sum
        
        # 第二遍：归一化
        if total_fisher > 0:
            for key in layer_importance:
                layer_importance[key] /= total_fisher
        
        return layer_importance
    
    @torch.no_grad()
    def update_multiscale_fisher(self):
        """
        更新多时间尺度 Fisher 统计量
        
        必须在每个 batch 的 backward 之后调用
        """
        if not self.enable_multiscale:
            return
        
        for layer in self.life_layers:
            layer_id = id(layer)
            
            if not hasattr(layer, 'evaluator'):
                continue
            
            # 获取当前 Fisher 分数
            current_fisher = layer.evaluator.get_score()
            current_size = current_fisher.size(0)
            
            # 检查大小是否匹配（手术后可能改变）
            need_reinit = False
            if layer_id in self.fisher_short:
                if self.fisher_short[layer_id].size(0) != current_size:
                    need_reinit = True
            else:
                need_reinit = True
            
            # 如果大小不匹配，重新初始化
            if need_reinit:
                device = current_fisher.device
                self.fisher_short[layer_id] = current_fisher.clone()
                self.fisher_long[layer_id] = current_fisher.clone()
                self.fisher_m2[layer_id] = torch.zeros_like(current_fisher)
                continue
            
            # 更新短期 EMA
            self.fisher_short[layer_id] = (
                self.beta_short * self.fisher_short[layer_id] + 
                (1 - self.beta_short) * current_fisher
            )
            
            # 更新长期 EMA
            self.fisher_long[layer_id] = (
                self.beta_long * self.fisher_long[layer_id] + 
                (1 - self.beta_long) * current_fisher
            )
            
            # 更新二阶矩（用于方差计算）
            delta = current_fisher - self.fisher_long[layer_id]
            self.fisher_m2[layer_id] += delta ** 2
    
    @torch.no_grad()
    def compute_fisher_variance(self, layer_id: int) -> torch.Tensor:
        """
        计算 Fisher 分数的方差（稳定性指标）
        
        Args:
            layer_id: 层的 ID（通过 id(layer) 获取）
        
        Returns:
            Tensor: 每个神经元的 Fisher 方差
        """
        if not self.enable_multiscale or layer_id not in self.fisher_m2:
            return torch.zeros(1)
        
        # Welford's online algorithm for variance
        # 添加安全检查，避免除零
        variance = self.fisher_m2[layer_id] / (torch.abs(self.fisher_long[layer_id]) + 1e-8)
        return torch.sqrt(torch.clamp(variance, min=0.0))
    
    @torch.no_grad()
    def compute_pruning_priority(
        self, 
        layer_id: int,
        use_variance: bool = True
    ) -> torch.Tensor:
        """
        计算剪枝优先级分数
        
        PruneScore = F_mean / (F_std + ε)
        低分数 + 低方差 = 稳定的无用 → 高优先级剪除
        
        Args:
            layer_id: 层的 ID
            use_variance: 是否使用方差调整
        
        Returns:
            Tensor: 剪枝优先级分数（值越小越应该剪枝）
        """
        if not self.enable_multiscale or layer_id not in self.fisher_long:
            return torch.ones(1)
        
        f_mean = self.fisher_long[layer_id]
        
        if use_variance and layer_id in self.fisher_m2:
            f_std = self.compute_fisher_variance(layer_id)
            priority = f_mean / (f_std + 1e-6)
        else:
            priority = f_mean
        
        return priority
    
    @torch.no_grad()
    def compute_ths(
        self,
        life_layers: List[Union[LifeLinear, LifeConv2d]],
        layer_grads: Dict[str, float],
        w1: float = 0.5,
        w2: float = 0.3,
        w3: float = 0.2
    ) -> float:
        """
        计算拓扑健康分数（THS）- Alias for compute_topology_health_score with compatible signature
        
        Args:
            life_layers: 传入以保持兼容性 (self.life_layers already exists)
            layer_grads: 梯度流字典
            w1, w2, w3: 权重
        """
        # Calculate min gradient flow from the provided dict
        if layer_grads:
            min_gradient_flow = min(layer_grads.values())
        else:
            min_gradient_flow = 0.0
            
        return self.compute_topology_health_score(min_gradient_flow, w1, w2, w3)

    @torch.no_grad()
    def compute_ths(
        self,
        life_layers: List[Union[LifeLinear, LifeConv2d]],
        layer_grads: Dict[str, float],
        w1: float = 0.5,
        w2: float = 0.3,
        w3: float = 0.2
    ) -> float:
        """
        计算拓扑健康分数（THS）- Alias for compute_topology_health_score with compatible signature
        
        Args:
            life_layers: 传入以保持兼容性 (self.life_layers already exists)
            layer_grads: 梯度流字典
            w1, w2, w3: 权重
        """
        # Calculate min gradient flow from the provided dict
        if layer_grads:
            min_gradient_flow = min(layer_grads.values())
        else:
            min_gradient_flow = 0.0
            
        return self.compute_topology_health_score(min_gradient_flow, w1, w2, w3)

    @torch.no_grad()
    def compute_topology_health_score(
        self,
        min_gradient_flow: float,
        w1: float = 0.5,
        w2: float = 0.3,
        w3: float = 0.2
    ) -> float:
        """
        计算拓扑健康分数（THS）
        
        THS = w1 * H_FI/log(N) + w2 * H_layer/log(L) + w3 * GFS_min
        
        Args:
            min_gradient_flow: 最小梯度流强度（需要外部计算）
            w1, w2, w3: 权重（默认 0.5, 0.3, 0.2）
        
        Returns:
            float: THS 分数 [0, 1]
        """
        # 计算神经元熵（归一化）
        fisher_entropy = self.compute_fisher_entropy()
        total_neurons = sum(
            layer.out_features if isinstance(layer, LifeLinear) else layer.out_channels
            for layer in self.life_layers
        )
        max_fisher_entropy = np.log(total_neurons) if total_neurons > 0 else 1.0
        normalized_fisher_entropy = fisher_entropy / max_fisher_entropy
        
        # 计算层级熵（归一化）
        layer_entropy = self.compute_layer_entropy()
        num_layers = len(self.life_layers)
        max_layer_entropy = np.log(num_layers) if num_layers > 0 else 1.0
        normalized_layer_entropy = layer_entropy / max_layer_entropy
        
        # 梯度流强度已归一化到 [0, 1]（假设）
        normalized_gfs = min_gradient_flow
        
        # 综合评分
        ths = (
            w1 * normalized_fisher_entropy + 
            w2 * normalized_layer_entropy + 
            w3 * normalized_gfs
        )
        
        return float(ths)
    
    @torch.no_grad()
    def get_multiscale_fisher_scores(
        self, 
        layer: Union[LifeLinear, LifeConv2d]
    ) -> Dict[str, torch.Tensor]:
        """
        获取某层的多时间尺度 Fisher 分数
        
        Args:
            layer: Life 层
        
        Returns:
            Dict with keys: 'short', 'long', 'variance', 'priority'
        """
        if not self.enable_multiscale:
            return {}
        
        layer_id = id(layer)
        
        result = {
            'short': self.fisher_short.get(layer_id, torch.zeros(1)),
            'long': self.fisher_long.get(layer_id, torch.zeros(1)),
            'variance': self.compute_fisher_variance(layer_id),
            'priority': self.compute_pruning_priority(layer_id)
        }
        
        return result
    
    @torch.no_grad()
    def should_prune_neuron_multiscale(
        self,
        layer: Union[LifeLinear, LifeConv2d],
        neuron_idx: int,
        threshold_short: float = 0.01,
        threshold_long: float = 0.01
    ) -> bool:
        """
        基于多时间尺度 Fisher 的双重门控剪枝决策
        
        只有当短期和长期 Fisher 都低时才剪枝
        
        Args:
            layer: Life 层
            neuron_idx: 神经元索引
            threshold_short: 短期阈值
            threshold_long: 长期阈值
        
        Returns:
            bool: 是否应该剪枝
        """
        if not self.enable_multiscale:
            return False
        
        layer_id = id(layer)
        
        if layer_id not in self.fisher_short or layer_id not in self.fisher_long:
            return False
        
        f_short = self.fisher_short[layer_id][neuron_idx].item()
        f_long = self.fisher_long[layer_id][neuron_idx].item()
        
        # 双重门控：短期低 AND 长期低
        return (f_short < threshold_short) and (f_long < threshold_long)
    
    def get_summary_stats(self) -> Dict[str, float]:
        """
        获取所有度量的摘要统计
        
        Returns:
            Dict with keys: 'fisher_entropy', 'layer_entropy', 'total_neurons', 'num_layers'
        """
        total_neurons = sum(
            layer.out_features if isinstance(layer, LifeLinear) else layer.out_channels
            for layer in self.life_layers
        )
        
        stats = {
            'fisher_entropy': self.compute_fisher_entropy(),
            'layer_entropy': self.compute_layer_entropy(),
            'total_neurons': total_neurons,
            'num_layers': len(self.life_layers)
        }
        
        # 添加层级重要性分布
        layer_dist = self.compute_layer_importance_distribution()
        for key, value in layer_dist.items():
            stats[f'importance_{key}'] = value
        
        return stats
    
    def reset_multiscale_stats(self):
        """重置多时间尺度统计量（用于手术后）"""
        if self.enable_multiscale:
            self._init_multiscale_storage()


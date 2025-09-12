# -*- coding: utf-8 -*-
"""
生命神经网络深度-宽度协调器
实现网络深度和宽度的平衡增长策略

核心理念：
1. 深度优先：当网络容量不足时，优先增加深度
2. 宽度限制：为每层神经元数量设置动态上限
3. 平衡增长：根据任务特性和性能指标动态调整策略
4. 梯度优化：确保深层网络的有效训练

作者：DengLinWarehouse
版本：v1.0
"""

import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


@dataclass
class NetworkGrowthMetrics:
    """网络增长指标"""
    current_depth: int              # 当前网络深度
    current_width: List[int]        # 当前各层宽度
    total_neurons: int              # 总神经元数量
    total_parameters: int           # 总参数数量
    gradient_flow_health: float     # 梯度流健康度 (0-1)
    feature_diversity: float        # 特征多样性 (0-1)
    memory_efficiency: float        # 记忆效率 (0-1)
    generalization_score: float     # 泛化评分 (0-1)


@dataclass
class GrowthConstraints:
    """增长约束条件"""
    max_total_neurons: int = 100000         # 最大总神经元数
    max_layer_width: int = 2048             # 单层最大宽度
    max_network_depth: int = 50             # 最大网络深度
    width_growth_ratio: float = 0.2         # 宽度增长比例限制
    depth_priority_threshold: float = 0.8   # 深度优先阈值
    gradient_health_threshold: float = 0.3  # 梯度健康阈值


class DepthWidthStrategy(ABC):
    """深度-宽度增长策略抽象基类"""
    
    @abstractmethod
    def should_grow_depth(self, metrics: NetworkGrowthMetrics, constraints: GrowthConstraints) -> bool:
        """判断是否应该增加深度"""
        pass
    
    @abstractmethod
    def should_grow_width(self, metrics: NetworkGrowthMetrics, constraints: GrowthConstraints) -> bool:
        """判断是否应该增加宽度"""
        pass
    
    @abstractmethod
    def calculate_optimal_layer_insertion(self, network: nn.Module, metrics: NetworkGrowthMetrics) -> Tuple[int, Dict[str, Any]]:
        """计算最优层插入位置和配置"""
        pass


class BalancedGrowthStrategy(DepthWidthStrategy):
    """平衡增长策略"""
    
    def __init__(self, task_type: str = "classification"):
        self.task_type = task_type
        
        # 任务特定的策略参数
        if task_type == "classification":
            self.depth_preference = 0.7  # 分类任务偏好深度
            self.width_tolerance = 0.3
        elif task_type == "regression":
            self.depth_preference = 0.5  # 回归任务平衡策略
            self.width_tolerance = 0.5
        else:
            self.depth_preference = 0.6  # 默认略偏好深度
            self.width_tolerance = 0.4
    
    def should_grow_depth(self, metrics: NetworkGrowthMetrics, constraints: GrowthConstraints) -> bool:
        """判断是否应该增加深度"""
        conditions = []
        
        # 1. 梯度流健康度检查
        gradient_ok = metrics.gradient_flow_health > constraints.gradient_health_threshold
        conditions.append(gradient_ok)
        
        # 2. 当前深度未达到上限
        depth_ok = metrics.current_depth < constraints.max_network_depth
        conditions.append(depth_ok)
        
        # 3. 宽度已接近单层上限
        max_current_width = max(metrics.current_width) if metrics.current_width else 0
        width_near_limit = max_current_width >= constraints.max_layer_width * 0.8
        
        # 4. 特征多样性不足（深度可以提升）
        feature_diversity_low = metrics.feature_diversity < 0.6
        
        # 5. 深度优先策略
        depth_priority = (
            width_near_limit or 
            feature_diversity_low or 
            metrics.generalization_score < 0.7
        )
        
        # 综合判断
        should_grow = all(conditions) and depth_priority
        
        logger.info(f"深度增长决策: gradient_ok={gradient_ok}, depth_ok={depth_ok}, "
                   f"width_near_limit={width_near_limit}, feature_diversity_low={feature_diversity_low}, "
                   f"should_grow={should_grow}")
        
        return should_grow
    
    def should_grow_width(self, metrics: NetworkGrowthMetrics, constraints: GrowthConstraints) -> bool:
        """判断是否应该增加宽度"""
        conditions = []
        
        # 1. 总神经元数量未达到上限
        neurons_ok = metrics.total_neurons < constraints.max_total_neurons
        conditions.append(neurons_ok)
        
        # 2. 梯度流健康
        gradient_ok = metrics.gradient_flow_health > constraints.gradient_health_threshold
        conditions.append(gradient_ok)
        
        # 3. 记忆效率需要提升
        memory_efficiency_low = metrics.memory_efficiency < 0.8
        
        # 4. 深度增长不可行或不必要
        depth_growth_blocked = not self.should_grow_depth(metrics, constraints)
        
        # 5. 宽度增长空间检查
        avg_width = np.mean(metrics.current_width) if metrics.current_width else 0
        width_growth_ok = avg_width < constraints.max_layer_width * 0.9
        
        # 综合判断
        should_grow = (
            all(conditions) and 
            depth_growth_blocked and 
            memory_efficiency_low and 
            width_growth_ok
        )
        
        logger.info(f"宽度增长决策: neurons_ok={neurons_ok}, gradient_ok={gradient_ok}, "
                   f"memory_efficiency_low={memory_efficiency_low}, depth_growth_blocked={depth_growth_blocked}, "
                   f"should_grow={should_grow}")
        
        return should_grow
    
    def calculate_optimal_layer_insertion(self, network: nn.Module, metrics: NetworkGrowthMetrics) -> Tuple[int, Dict[str, Any]]:
        """计算最优层插入位置和配置"""
        # 分析网络结构
        layers = list(network.children())
        layer_scores = []
        
        for i, layer in enumerate(layers):
            score = self._calculate_layer_insertion_score(layer, i, len(layers), metrics)
            layer_scores.append((i, score))
        
        # 选择最优插入位置
        best_position = max(layer_scores, key=lambda x: x[1])[0]
        
        # 根据位置确定层类型和配置
        layer_config = self._determine_layer_config(best_position, layers, metrics)
        
        return best_position, layer_config
    
    def _calculate_layer_insertion_score(self, layer: nn.Module, position: int, total_layers: int, 
                                       metrics: NetworkGrowthMetrics) -> float:
        """计算层插入位置评分"""
        score = 0.0
        
        # 1. 位置权重（中间位置得分更高）
        relative_pos = position / max(1, total_layers - 1)
        position_weight = 1.0 - abs(relative_pos - 0.5) * 2  # 中间位置权重最高
        score += position_weight * 0.3
        
        # 2. 层类型权重
        if hasattr(layer, 'weight') and layer.weight is not None:
            # 根据层的参数数量判断复杂度
            param_count = layer.weight.numel()
            complexity_weight = min(1.0, param_count / 10000)  # 归一化
            score += complexity_weight * 0.3
        
        # 3. 梯度流权重
        if hasattr(layer, 'weight') and layer.weight.grad is not None:
            grad_norm = layer.weight.grad.norm().item()
            gradient_weight = min(1.0, grad_norm / 1.0)  # 归一化梯度范数
            score += gradient_weight * 0.4
        
        return score
    
    def _determine_layer_config(self, position: int, layers: List[nn.Module], 
                              metrics: NetworkGrowthMetrics) -> Dict[str, Any]:
        """确定新增层的配置"""
        config = {
            'layer_type': 'linear',
            'activation': 'relu',
            'use_batch_norm': True,
            'use_dropout': False,
            'use_residual': True  # 深层网络默认使用残差连接
        }
        
        # 根据位置调整配置
        if position < len(layers) // 3:
            # 前1/3：特征提取层
            config['activation'] = 'relu'
            config['use_dropout'] = False
        elif position < 2 * len(layers) // 3:
            # 中1/3：特征变换层
            config['activation'] = 'relu'
            config['use_dropout'] = True
            config['dropout_rate'] = 0.1
        else:
            # 后1/3：决策层
            config['activation'] = 'relu'
            config['use_dropout'] = True
            config['dropout_rate'] = 0.2
        
        # 根据网络深度调整
        if metrics.current_depth > 10:
            config['use_residual'] = True
            config['use_batch_norm'] = True
        
        return config


class DepthWidthCoordinator:
    """深度-宽度协调器主类"""
    
    def __init__(self, strategy: DepthWidthStrategy, constraints: GrowthConstraints = None):
        self.strategy = strategy
        self.constraints = constraints or GrowthConstraints()
        self.growth_history = []
        self.performance_history = []
        
    def analyze_network_metrics(self, network: nn.Module, 
                               training_metrics: Dict[str, float]) -> NetworkGrowthMetrics:
        """分析网络当前状态指标"""
        # 计算网络深度
        depth = self._calculate_network_depth(network)
        
        # 计算各层宽度
        width = self._calculate_layer_widths(network)
        
        # 计算总神经元数量
        total_neurons = sum(width)
        
        # 计算总参数数量
        total_params = sum(p.numel() for p in network.parameters())
        
        # 计算梯度流健康度
        gradient_health = self._calculate_gradient_flow_health(network)
        
        # 计算特征多样性
        feature_diversity = self._calculate_feature_diversity(network)
        
        # 从训练指标中提取相关信息
        memory_efficiency = training_metrics.get('train_accuracy', 0.0)
        generalization_score = training_metrics.get('val_accuracy', 0.0)
        
        return NetworkGrowthMetrics(
            current_depth=depth,
            current_width=width,
            total_neurons=total_neurons,
            total_parameters=total_params,
            gradient_flow_health=gradient_health,
            feature_diversity=feature_diversity,
            memory_efficiency=memory_efficiency,
            generalization_score=generalization_score
        )
    
    def make_growth_decision(self, network: nn.Module, 
                           training_metrics: Dict[str, float]) -> Dict[str, Any]:
        """做出网络增长决策"""
        metrics = self.analyze_network_metrics(network, training_metrics)
        
        # 记录历史
        self.growth_history.append(metrics)
        self.performance_history.append(training_metrics)
        
        decision = {
            'should_grow': False,
            'growth_type': None,
            'growth_config': {},
            'reasoning': [],
            'metrics': metrics
        }
        
        # 深度增长决策
        if self.strategy.should_grow_depth(metrics, self.constraints):
            position, config = self.strategy.calculate_optimal_layer_insertion(network, metrics)
            
            decision.update({
                'should_grow': True,
                'growth_type': 'depth',
                'growth_config': {
                    'insertion_position': position,
                    'layer_config': config
                },
                'reasoning': ['梯度流健康', '深度优先策略', '特征多样性需求']
            })
        
        # 宽度增长决策（仅当深度不增长时）
        elif self.strategy.should_grow_width(metrics, self.constraints):
            width_config = self._calculate_width_growth_config(network, metrics)
            
            decision.update({
                'should_grow': True,
                'growth_type': 'width',
                'growth_config': width_config,
                'reasoning': ['深度增长受限', '记忆容量需求', '宽度增长空间充足']
            })
        
        else:
            decision['reasoning'] = ['网络容量充足', '性能指标良好', '增长条件不满足']
        
        return decision
    
    def _calculate_network_depth(self, network: nn.Module) -> int:
        """计算网络深度"""
        depth = 0
        for module in network.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                depth += 1
        return depth
    
    def _calculate_layer_widths(self, network: nn.Module) -> List[int]:
        """计算各层宽度"""
        widths = []
        for module in network.modules():
            if isinstance(module, nn.Linear):
                widths.append(module.out_features)
            elif isinstance(module, (nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                widths.append(module.out_channels)
        return widths
    
    def _calculate_gradient_flow_health(self, network: nn.Module) -> float:
        """计算梯度流健康度"""
        grad_norms = []
        
        for param in network.parameters():
            if param.grad is not None:
                grad_norms.append(param.grad.norm().item())
        
        if not grad_norms:
            return 0.0
        
        # 计算梯度范数的统计信息
        mean_grad = np.mean(grad_norms)
        std_grad = np.std(grad_norms)
        
        # 健康的梯度流应该有适中的均值和较小的方差
        health_score = 1.0 / (1.0 + std_grad / max(mean_grad, 1e-8))
        health_score *= min(1.0, mean_grad / 0.1)  # 理想梯度范数约为0.1
        
        return min(1.0, health_score)
    
    def _calculate_feature_diversity(self, network: nn.Module) -> float:
        """计算特征多样性"""
        # 简化实现：基于权重矩阵的秩
        diversity_scores = []
        
        for module in network.modules():
            if isinstance(module, nn.Linear) and module.weight is not None:
                weight_matrix = module.weight.detach().cpu().numpy()
                # 计算权重矩阵的有效秩
                rank = np.linalg.matrix_rank(weight_matrix)
                max_rank = min(weight_matrix.shape)
                diversity = rank / max_rank if max_rank > 0 else 0.0
                diversity_scores.append(diversity)
        
        return np.mean(diversity_scores) if diversity_scores else 0.0
    
    def _calculate_width_growth_config(self, network: nn.Module, 
                                     metrics: NetworkGrowthMetrics) -> Dict[str, Any]:
        """计算宽度增长配置"""
        config = {
            'growth_layers': [],
            'growth_amounts': [],
            'total_new_neurons': 0
        }
        
        # 为表现较差的层增加宽度
        layers = list(network.modules())
        linear_layers = [(i, layer) for i, layer in enumerate(layers) 
                        if isinstance(layer, nn.Linear)]
        
        for i, (layer_idx, layer) in enumerate(linear_layers):
            current_width = layer.out_features
            max_allowed = int(self.constraints.max_layer_width * 0.9)
            
            if current_width < max_allowed:
                # 计算增长量（基于当前性能和层位置）
                growth_ratio = min(0.1, (max_allowed - current_width) / current_width)
                growth_amount = max(1, int(current_width * growth_ratio))
                
                config['growth_layers'].append(layer_idx)
                config['growth_amounts'].append(growth_amount)
                config['total_new_neurons'] += growth_amount
        
        return config
    
    def get_optimization_recommendations(self, metrics: NetworkGrowthMetrics) -> List[str]:
        """获取优化建议"""
        recommendations = []
        
        if metrics.gradient_flow_health < 0.5:
            recommendations.append("建议添加残差连接或调整学习率以改善梯度流")
        
        if metrics.feature_diversity < 0.6:
            recommendations.append("建议增加网络深度以提升特征学习能力")
        
        if metrics.memory_efficiency > 0.9 and metrics.generalization_score < 0.7:
            recommendations.append("检测到过拟合，建议增加正则化或减少网络容量")
        
        if metrics.total_neurons > self.constraints.max_total_neurons * 0.8:
            recommendations.append("网络规模接近上限，建议优化现有结构而非继续扩展")
        
        return recommendations


def create_depth_width_coordinator(task_type: str = "classification",
                                 max_neurons: int = 100000,
                                 max_depth: int = 50) -> DepthWidthCoordinator:
    """创建深度-宽度协调器的便捷函数"""
    strategy = BalancedGrowthStrategy(task_type=task_type)
    constraints = GrowthConstraints(
        max_total_neurons=max_neurons,
        max_network_depth=max_depth
    )
    
    return DepthWidthCoordinator(strategy=strategy, constraints=constraints)

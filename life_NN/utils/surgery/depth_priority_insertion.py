# -*- coding: utf-8 -*-
"""
深度优先层级插入策略
实现对网络深度扩展的智能管理和层级插入

核心特性：
1. 深度优先策略：当网络容量不足时优先增加深度
2. 残差连接支持：确保深层网络的有效训练
3. 梯度流优化：维护深层网络的梯度传播质量
4. 层级位置分析：智能选择最优插入位置

作者：DengLinWarehouse
版本：v1.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional, Union, Any
import numpy as np
import logging
from dataclasses import dataclass
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


@dataclass
class LayerInsertionCandidate:
    """层级插入候选位置"""
    position: int                    # 插入位置
    layer_type: str                 # 层类型
    input_dim: int                  # 输入维度
    output_dim: int                 # 输出维度
    insertion_score: float          # 插入评分
    gradient_flow_score: float      # 梯度流评分
    feature_complexity_score: float # 特征复杂度评分
    position_preference_score: float # 位置偏好评分


class ResidualBlock(nn.Module):
    """残差块实现，支持维度变换"""
    
    def __init__(self, input_dim: int, output_dim: int, 
                 activation: str = 'relu', use_batch_norm: bool = True,
                 dropout_rate: float = 0.0):
        super().__init__()
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_batch_norm = use_batch_norm
        
        # 主路径
        self.main_path = nn.Sequential()
        self.main_path.add_module('linear', nn.Linear(input_dim, output_dim))
        
        if use_batch_norm:
            self.main_path.add_module('batch_norm', nn.BatchNorm1d(output_dim))
        
        if activation == 'relu':
            self.main_path.add_module('activation', nn.ReLU(inplace=True))
        elif activation == 'gelu':
            self.main_path.add_module('activation', nn.GELU())
        elif activation == 'leaky_relu':
            self.main_path.add_module('activation', nn.LeakyReLU(inplace=True))
        
        if dropout_rate > 0:
            self.main_path.add_module('dropout', nn.Dropout(dropout_rate))
        
        # 残差连接路径
        if input_dim != output_dim:
            self.shortcut = nn.Linear(input_dim, output_dim)
        else:
            self.shortcut = nn.Identity()
    
    def forward(self, x):
        main_out = self.main_path(x)
        shortcut_out = self.shortcut(x)
        return main_out + shortcut_out


class AttentionLayer(nn.Module):
    """注意力层，用于增强特征学习"""
    
    def __init__(self, input_dim: int, attention_dim: int = None):
        super().__init__()
        
        if attention_dim is None:
            attention_dim = max(16, input_dim // 8)
        
        self.attention_dim = attention_dim
        self.query = nn.Linear(input_dim, attention_dim)
        self.key = nn.Linear(input_dim, attention_dim)
        self.value = nn.Linear(input_dim, input_dim)
        self.scale = attention_dim ** -0.5
        
    def forward(self, x):
        batch_size = x.size(0)
        
        q = self.query(x)  # [batch_size, attention_dim]
        k = self.key(x)    # [batch_size, attention_dim]
        v = self.value(x)  # [batch_size, input_dim]
        
        # 简化的自注意力机制
        attention_weights = torch.softmax(torch.sum(q * k, dim=1, keepdim=True) * self.scale, dim=0)
        attended = attention_weights * v
        
        return x + attended  # 残差连接


class DepthPriorityInsertion:
    """深度优先插入策略主类"""
    
    def __init__(self, max_depth: int = 50, max_width_per_layer: int = 2048):
        self.max_depth = max_depth
        self.max_width_per_layer = max_width_per_layer
        self.insertion_history = []
        
    def analyze_insertion_candidates(self, network: nn.Module) -> List[LayerInsertionCandidate]:
        """分析所有可能的插入位置"""
        candidates = []
        
        # 获取网络的线性层序列
        linear_layers = self._extract_linear_layers(network)
        
        for i in range(len(linear_layers)):
            candidate = self._evaluate_insertion_position(linear_layers, i)
            if candidate:
                candidates.append(candidate)
        
        # 按插入评分排序
        candidates.sort(key=lambda x: x.insertion_score, reverse=True)
        
        return candidates
    
    def should_prioritize_depth(self, network: nn.Module, 
                              training_metrics: Dict[str, float]) -> bool:
        """判断是否应该优先增加深度"""
        criteria = []
        
        # 1. 网络深度检查
        current_depth = self._calculate_network_depth(network)
        depth_ok = current_depth < self.max_depth
        criteria.append(depth_ok)
        
        # 2. 梯度流健康度检查
        gradient_health = self._assess_gradient_flow_health(network)
        gradient_ok = gradient_health > 0.3
        criteria.append(gradient_ok)
        
        # 3. 性能停滞检查
        performance_stagnant = self._detect_performance_stagnation(training_metrics)
        criteria.append(performance_stagnant)
        
        # 4. 宽度饱和检查
        width_saturated = self._check_width_saturation(network)
        criteria.append(width_saturated)
        
        should_prioritize = all(criteria[:2]) and any(criteria[2:])
        
        logger.info(f"深度优先判断: depth_ok={depth_ok}, gradient_ok={gradient_ok}, "
                   f"performance_stagnant={performance_stagnant}, width_saturated={width_saturated}, "
                   f"should_prioritize={should_prioritize}")
        
        return should_prioritize
    
    def create_optimal_layer(self, candidate: LayerInsertionCandidate,
                           network_context: Dict[str, Any]) -> nn.Module:
        """创建最优的新层"""
        layer_type = candidate.layer_type
        input_dim = candidate.input_dim
        output_dim = candidate.output_dim
        
        # 根据网络深度和位置选择层类型
        current_depth = network_context.get('current_depth', 5)
        
        if layer_type == 'residual':
            # 深层网络使用残差块
            layer = ResidualBlock(
                input_dim=input_dim,
                output_dim=output_dim,
                activation='relu',
                use_batch_norm=current_depth > 5,
                dropout_rate=0.1 if current_depth > 10 else 0.0
            )
        elif layer_type == 'attention':
            # 注意力层用于特征增强
            layer = AttentionLayer(input_dim=input_dim)
        elif layer_type == 'bottleneck':
            # 瓶颈层用于特征压缩
            bottleneck_dim = max(input_dim // 4, 32)
            layer = nn.Sequential(
                nn.Linear(input_dim, bottleneck_dim),
                nn.ReLU(inplace=True),
                nn.Linear(bottleneck_dim, output_dim),
                nn.ReLU(inplace=True)
            )
        else:
            # 标准线性层
            layer = ResidualBlock(
                input_dim=input_dim,
                output_dim=output_dim,
                activation='relu',
                use_batch_norm=True
            )
        
        return layer
    
    def _extract_linear_layers(self, network: nn.Module) -> List[Tuple[int, nn.Module]]:
        """提取网络中的线性层"""
        linear_layers = []
        
        for i, module in enumerate(network.modules()):
            if isinstance(module, nn.Linear):
                linear_layers.append((i, module))
        
        return linear_layers
    
    def _evaluate_insertion_position(self, linear_layers: List[Tuple[int, nn.Module]], 
                                   position: int) -> Optional[LayerInsertionCandidate]:
        """评估特定位置的插入候选"""
        if position >= len(linear_layers):
            return None
        
        current_layer = linear_layers[position][1]
        
        # 计算输入输出维度
        input_dim = current_layer.in_features
        output_dim = current_layer.out_features
        
        # 计算各项评分
        gradient_score = self._calculate_gradient_flow_score(current_layer)
        complexity_score = self._calculate_feature_complexity_score(current_layer, position, len(linear_layers))
        position_score = self._calculate_position_preference_score(position, len(linear_layers))
        
        # 综合插入评分
        insertion_score = (
            gradient_score * 0.4 +
            complexity_score * 0.3 +
            position_score * 0.3
        )
        
        # 确定层类型
        layer_type = self._determine_optimal_layer_type(
            position, len(linear_layers), input_dim, output_dim
        )
        
        return LayerInsertionCandidate(
            position=position,
            layer_type=layer_type,
            input_dim=input_dim,
            output_dim=output_dim,
            insertion_score=insertion_score,
            gradient_flow_score=gradient_score,
            feature_complexity_score=complexity_score,
            position_preference_score=position_score
        )
    
    def _calculate_gradient_flow_score(self, layer: nn.Module) -> float:
        """计算梯度流评分"""
        if not hasattr(layer, 'weight') or layer.weight.grad is None:
            return 0.5  # 默认中等评分
        
        grad_norm = layer.weight.grad.norm().item()
        
        # 理想的梯度范数在0.01到1.0之间
        if 0.01 <= grad_norm <= 1.0:
            score = 1.0
        elif grad_norm < 0.01:
            score = grad_norm / 0.01  # 梯度过小
        else:
            score = 1.0 / grad_norm  # 梯度过大
        
        return min(1.0, max(0.0, score))
    
    def _calculate_feature_complexity_score(self, layer: nn.Module, 
                                          position: int, total_layers: int) -> float:
        """计算特征复杂度评分"""
        # 基于层的大小和位置计算复杂度
        if not hasattr(layer, 'weight'):
            return 0.5
        
        param_count = layer.weight.numel()
        relative_position = position / max(1, total_layers - 1)
        
        # 中间层的复杂度通常更高
        position_complexity = 1.0 - abs(relative_position - 0.5) * 2
        
        # 参数数量复杂度
        param_complexity = min(1.0, param_count / 100000)
        
        return (position_complexity + param_complexity) / 2
    
    def _calculate_position_preference_score(self, position: int, total_layers: int) -> float:
        """计算位置偏好评分"""
        relative_position = position / max(1, total_layers - 1)
        
        # 偏好在网络的前2/3位置插入新层
        if relative_position <= 0.66:
            score = 1.0 - relative_position * 0.5  # 前面位置得分更高
        else:
            score = 0.5 - (relative_position - 0.66) * 1.5  # 后面位置得分较低
        
        return max(0.0, min(1.0, score))
    
    def _determine_optimal_layer_type(self, position: int, total_layers: int,
                                    input_dim: int, output_dim: int) -> str:
        """确定最优的层类型"""
        relative_position = position / max(1, total_layers - 1)
        
        # 根据位置和维度选择层类型
        if relative_position < 0.3:
            # 前1/3：特征提取，使用残差块
            return 'residual'
        elif relative_position < 0.7:
            # 中1/3：特征变换，考虑注意力机制
            if input_dim == output_dim and input_dim >= 64:
                return 'attention'
            else:
                return 'residual'
        else:
            # 后1/3：决策层，使用标准层或瓶颈层
            if input_dim > output_dim * 2:
                return 'bottleneck'
            else:
                return 'residual'
    
    def _calculate_network_depth(self, network: nn.Module) -> int:
        """计算网络深度"""
        depth = 0
        for module in network.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                depth += 1
        return depth
    
    def _assess_gradient_flow_health(self, network: nn.Module) -> float:
        """评估梯度流健康度"""
        grad_norms = []
        
        for param in network.parameters():
            if param.grad is not None:
                grad_norms.append(param.grad.norm().item())
        
        if not grad_norms:
            return 0.0
        
        # 计算梯度范数的统计信息
        mean_grad = np.mean(grad_norms)
        std_grad = np.std(grad_norms)
        
        # 健康的梯度应该有适中的均值和较小的方差
        health = 1.0 / (1.0 + std_grad / max(mean_grad, 1e-8))
        health *= min(1.0, mean_grad / 0.1)
        
        return min(1.0, health)
    
    def _detect_performance_stagnation(self, training_metrics: Dict[str, float]) -> bool:
        """检测性能停滞"""
        # 简化实现：检查验证准确率是否过低
        val_accuracy = training_metrics.get('val_accuracy', 0.0)
        train_accuracy = training_metrics.get('train_accuracy', 0.0)
        
        # 如果验证准确率明显低于训练准确率，可能需要更深的网络
        performance_gap = train_accuracy - val_accuracy
        return performance_gap > 0.15 or val_accuracy < 0.6
    
    def _check_width_saturation(self, network: nn.Module) -> bool:
        """检查宽度饱和"""
        total_width = 0
        layer_count = 0
        
        for module in network.modules():
            if isinstance(module, nn.Linear):
                total_width += module.out_features
                layer_count += 1
        
        if layer_count == 0:
            return False
        
        avg_width = total_width / layer_count
        return avg_width > self.max_width_per_layer * 0.7
    
    def get_insertion_statistics(self) -> Dict[str, Any]:
        """获取插入统计信息"""
        return {
            'total_insertions': len(self.insertion_history),
            'insertion_types': {},
            'average_insertion_score': 0.0,
            'depth_growth_trend': []
        }


def create_depth_priority_inserter(max_depth: int = 50, 
                                 max_width_per_layer: int = 2048) -> DepthPriorityInsertion:
    """创建深度优先插入器的便捷函数"""
    return DepthPriorityInsertion(
        max_depth=max_depth,
        max_width_per_layer=max_width_per_layer
    )

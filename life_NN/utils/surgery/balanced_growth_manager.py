# -*- coding: utf-8 -*-
"""
平衡增长管理器
集成深度-宽度协调和深度优先插入，实现LNN的平衡增长

核心功能：
1. 统一管理网络深度和宽度的扩展
2. 实施深度优先策略，限制宽度无限扩展
3. 动态调整增长策略，适应训练状态
4. 提供完整的增长决策和执行流程

作者：DengLinWarehouse
版本：v1.0
"""

import torch
import torch.nn as nn
from typing import Dict, List, Tuple, Optional, Any, Union
import logging
from dataclasses import dataclass
import numpy as np
from collections import deque

from .depth_width_coordinator import (
    DepthWidthCoordinator, 
    BalancedGrowthStrategy, 
    GrowthConstraints,
    NetworkGrowthMetrics
)
from .depth_priority_insertion import (
    DepthPriorityInsertion,
    LayerInsertionCandidate,
    ResidualBlock,
    AttentionLayer
)

logger = logging.getLogger(__name__)


@dataclass
class GrowthDecision:
    """增长决策结果"""
    should_grow: bool                    # 是否应该增长
    growth_type: str                     # 增长类型: 'depth', 'width', 'none'
    growth_priority: float               # 增长优先级 (0-1)
    target_layers: List[int]             # 目标层索引
    growth_config: Dict[str, Any]        # 增长配置
    reasoning: List[str]                 # 决策理由
    expected_improvement: float          # 预期改善程度
    risk_assessment: float               # 风险评估


@dataclass
class GrowthConstraintsProfile:
    """增长约束配置文件"""
    # 基础约束
    max_total_neurons: int = 100000
    max_network_depth: int = 50
    max_layer_width: int = 2048
    
    # 深度优先策略
    depth_priority_threshold: float = 0.8
    width_growth_limit_ratio: float = 0.3
    depth_growth_preference: float = 0.7
    
    # 性能要求
    min_gradient_health: float = 0.3
    min_feature_diversity: float = 0.5
    max_overfitting_tolerance: float = 0.15
    
    # 增长频率控制
    growth_cooldown_epochs: int = 5
    max_growth_per_epoch: int = 2
    conservative_growth_threshold: float = 0.6


class BalancedGrowthManager:
    """平衡增长管理器主类"""
    
    def __init__(self, 
                 task_type: str = "classification",
                 constraints_profile: GrowthConstraintsProfile = None,
                 enable_depth_priority: bool = True):
        
        self.task_type = task_type
        self.constraints_profile = constraints_profile or GrowthConstraintsProfile()
        self.enable_depth_priority = enable_depth_priority
        
        # 初始化组件
        self._init_components()
        
        # 历史记录
        self.growth_history = deque(maxlen=100)
        self.performance_history = deque(maxlen=100)
        self.decision_history = deque(maxlen=50)
        
        # 状态管理
        self.last_growth_epoch = -1
        self.consecutive_no_growth = 0
        self.total_depth_growths = 0
        self.total_width_growths = 0
        
    def _init_components(self):
        """初始化核心组件"""
        # 深度-宽度协调器
        strategy = BalancedGrowthStrategy(task_type=self.task_type)
        constraints = GrowthConstraints(
            max_total_neurons=self.constraints_profile.max_total_neurons,
            max_network_depth=self.constraints_profile.max_network_depth,
            max_layer_width=self.constraints_profile.max_layer_width,
            depth_priority_threshold=self.constraints_profile.depth_priority_threshold
        )
        self.depth_width_coordinator = DepthWidthCoordinator(strategy, constraints)
        
        # 深度优先插入器
        if self.enable_depth_priority:
            self.depth_inserter = DepthPriorityInsertion(
                max_depth=self.constraints_profile.max_network_depth,
                max_width_per_layer=self.constraints_profile.max_layer_width
            )
        else:
            self.depth_inserter = None
    
    def make_growth_decision(self, 
                           network: nn.Module,
                           training_metrics: Dict[str, float],
                           current_epoch: int = 0) -> GrowthDecision:
        """制定网络增长决策"""
        
        # 检查冷却期
        if self._is_in_cooldown(current_epoch):
            return self._create_no_growth_decision("处于增长冷却期")
        
        # 分析网络当前状态
        metrics = self.depth_width_coordinator.analyze_network_metrics(network, training_metrics)
        
        # 记录历史
        self.performance_history.append(training_metrics)
        
        # 基础增长决策
        base_decision = self.depth_width_coordinator.make_growth_decision(network, training_metrics)
        
        # 深度优先决策增强
        if self.enable_depth_priority and base_decision['should_grow']:
            enhanced_decision = self._enhance_with_depth_priority(
                network, base_decision, metrics, training_metrics
            )
        else:
            enhanced_decision = base_decision
        
        # 转换为标准格式
        growth_decision = self._convert_to_growth_decision(enhanced_decision, metrics)
        
        # 记录决策
        self.decision_history.append(growth_decision)
        self.last_growth_epoch = current_epoch if growth_decision.should_grow else self.last_growth_epoch
        
        # 更新统计
        if growth_decision.should_grow:
            if growth_decision.growth_type == 'depth':
                self.total_depth_growths += 1
            elif growth_decision.growth_type == 'width':
                self.total_width_growths += 1
            self.consecutive_no_growth = 0
        else:
            self.consecutive_no_growth += 1
        
        return growth_decision
    
    def execute_growth(self, 
                      network: nn.Module, 
                      growth_decision: GrowthDecision) -> Dict[str, Any]:
        """执行网络增长"""
        if not growth_decision.should_grow:
            return {'success': False, 'reason': 'No growth required'}
        
        try:
            if growth_decision.growth_type == 'depth':
                result = self._execute_depth_growth(network, growth_decision)
            elif growth_decision.growth_type == 'width':
                result = self._execute_width_growth(network, growth_decision)
            else:
                return {'success': False, 'reason': f'Unknown growth type: {growth_decision.growth_type}'}
            
            # 记录增长历史
            self.growth_history.append({
                'type': growth_decision.growth_type,
                'config': growth_decision.growth_config,
                'result': result,
                'metrics_before': getattr(growth_decision, 'metrics_before', {}),
                'timestamp': len(self.growth_history)
            })
            
            return result
            
        except Exception as e:
            logger.error(f"Growth execution failed: {e}")
            return {'success': False, 'reason': str(e)}
    
    def _enhance_with_depth_priority(self, 
                                   network: nn.Module,
                                   base_decision: Dict[str, Any],
                                   metrics: NetworkGrowthMetrics,
                                   training_metrics: Dict[str, float]) -> Dict[str, Any]:
        """使用深度优先策略增强决策"""
        
        # 检查是否应该优先深度增长
        should_prioritize_depth = self.depth_inserter.should_prioritize_depth(
            network, training_metrics
        )
        
        if not should_prioritize_depth:
            return base_decision
        
        # 分析深度插入候选
        candidates = self.depth_inserter.analyze_insertion_candidates(network)
        
        if not candidates:
            return base_decision
        
        # 选择最佳候选
        best_candidate = candidates[0]
        
        # 评估深度增长的优势
        depth_advantage = self._evaluate_depth_growth_advantage(
            best_candidate, metrics, training_metrics
        )
        
        # 如果深度增长优势明显，覆盖原决策
        if depth_advantage > 0.7:
            return {
                'should_grow': True,
                'growth_type': 'depth',
                'growth_config': {
                    'insertion_candidate': best_candidate,
                    'insertion_position': best_candidate.position,
                    'layer_config': {
                        'layer_type': best_candidate.layer_type,
                        'input_dim': best_candidate.input_dim,
                        'output_dim': best_candidate.output_dim
                    }
                },
                'reasoning': base_decision.get('reasoning', []) + [
                    '深度优先策略激活',
                    f'最佳插入位置: {best_candidate.position}',
                    f'深度增长优势: {depth_advantage:.3f}'
                ],
                'metrics': metrics
            }
        
        return base_decision
    
    def _evaluate_depth_growth_advantage(self,
                                       candidate: LayerInsertionCandidate,
                                       metrics: NetworkGrowthMetrics,
                                       training_metrics: Dict[str, float]) -> float:
        """评估深度增长的优势"""
        advantage_score = 0.0
        
        # 1. 插入候选质量 (40%)
        advantage_score += candidate.insertion_score * 0.4
        
        # 2. 当前网络深度饱和度 (30%)
        depth_saturation = min(1.0, metrics.current_depth / 20)  # 假设20层为理想深度
        if depth_saturation < 0.8:
            advantage_score += (1.0 - depth_saturation) * 0.3
        
        # 3. 性能改善潜力 (30%)
        val_accuracy = training_metrics.get('val_accuracy', 0.0)
        train_accuracy = training_metrics.get('train_accuracy', 0.0)
        
        # 如果存在过拟合或性能不足，深度增长可能有帮助
        overfitting = train_accuracy - val_accuracy
        if overfitting > 0.1 or val_accuracy < 0.7:
            advantage_score += 0.3
        
        return min(1.0, advantage_score)
    
    def _convert_to_growth_decision(self, 
                                  enhanced_decision: Dict[str, Any],
                                  metrics: NetworkGrowthMetrics) -> GrowthDecision:
        """转换为标准增长决策格式"""
        
        if not enhanced_decision['should_grow']:
            return GrowthDecision(
                should_grow=False,
                growth_type='none',
                growth_priority=0.0,
                target_layers=[],
                growth_config={},
                reasoning=enhanced_decision.get('reasoning', ['无需增长']),
                expected_improvement=0.0,
                risk_assessment=0.0
            )
        
        growth_type = enhanced_decision['growth_type']
        growth_config = enhanced_decision.get('growth_config', {})
        
        # 计算增长优先级
        priority = self._calculate_growth_priority(enhanced_decision, metrics)
        
        # 计算预期改善和风险
        expected_improvement = self._estimate_expected_improvement(growth_type, metrics)
        risk_assessment = self._assess_growth_risk(growth_type, metrics)
        
        # 确定目标层
        target_layers = self._determine_target_layers(growth_config)
        
        return GrowthDecision(
            should_grow=True,
            growth_type=growth_type,
            growth_priority=priority,
            target_layers=target_layers,
            growth_config=growth_config,
            reasoning=enhanced_decision.get('reasoning', []),
            expected_improvement=expected_improvement,
            risk_assessment=risk_assessment
        )
    
    def _execute_depth_growth(self, 
                            network: nn.Module, 
                            growth_decision: GrowthDecision) -> Dict[str, Any]:
        """执行深度增长"""
        
        growth_config = growth_decision.growth_config
        
        if 'insertion_candidate' in growth_config:
            # 使用深度优先插入
            candidate = growth_config['insertion_candidate']
            
            # 创建新层
            new_layer = self.depth_inserter.create_optimal_layer(
                candidate, 
                {'current_depth': len(list(network.modules()))}
            )
            
            # 插入新层（这里需要实现具体的网络修改逻辑）
            success = self._insert_layer_at_position(network, candidate.position, new_layer)
            
            return {
                'success': success,
                'new_layer_type': candidate.layer_type,
                'insertion_position': candidate.position,
                'new_layer_config': {
                    'input_dim': candidate.input_dim,
                    'output_dim': candidate.output_dim
                }
            }
        else:
            # 使用传统深度增长
            return self._traditional_depth_growth(network, growth_config)
    
    def _execute_width_growth(self, 
                            network: nn.Module, 
                            growth_decision: GrowthDecision) -> Dict[str, Any]:
        """执行宽度增长"""
        
        growth_config = growth_decision.growth_config
        target_layers = growth_decision.target_layers
        
        modified_layers = []
        
        for layer_idx in target_layers:
            if layer_idx < len(list(network.modules())):
                # 实现宽度增长逻辑
                success = self._expand_layer_width(network, layer_idx, growth_config)
                if success:
                    modified_layers.append(layer_idx)
        
        return {
            'success': len(modified_layers) > 0,
            'modified_layers': modified_layers,
            'total_new_neurons': growth_config.get('total_new_neurons', 0)
        }
    
    def _insert_layer_at_position(self, 
                                network: nn.Module, 
                                position: int, 
                                new_layer: nn.Module) -> bool:
        """在指定位置插入新层"""
        # 这里需要实现具体的网络结构修改逻辑
        # 由于PyTorch的动态图特性，这通常需要重构整个网络
        logger.warning("Layer insertion requires network reconstruction - not implemented in this demo")
        return False
    
    def _expand_layer_width(self, 
                          network: nn.Module, 
                          layer_idx: int, 
                          growth_config: Dict[str, Any]) -> bool:
        """扩展层宽度"""
        # 这里需要实现具体的层宽度扩展逻辑
        logger.warning("Layer width expansion requires careful weight initialization - not implemented in this demo")
        return False
    
    def _traditional_depth_growth(self, 
                                network: nn.Module, 
                                growth_config: Dict[str, Any]) -> Dict[str, Any]:
        """传统深度增长方法"""
        return {'success': False, 'reason': 'Traditional depth growth not implemented'}
    
    def _is_in_cooldown(self, current_epoch: int) -> bool:
        """检查是否处于增长冷却期"""
        if self.last_growth_epoch < 0:
            return False
        return current_epoch - self.last_growth_epoch < self.constraints_profile.growth_cooldown_epochs
    
    def _create_no_growth_decision(self, reason: str) -> GrowthDecision:
        """创建无增长决策"""
        return GrowthDecision(
            should_grow=False,
            growth_type='none',
            growth_priority=0.0,
            target_layers=[],
            growth_config={},
            reasoning=[reason],
            expected_improvement=0.0,
            risk_assessment=0.0
        )
    
    def _calculate_growth_priority(self, 
                                 enhanced_decision: Dict[str, Any],
                                 metrics: NetworkGrowthMetrics) -> float:
        """计算增长优先级"""
        base_priority = 0.5
        
        # 根据网络状态调整优先级
        if metrics.gradient_flow_health < 0.5:
            base_priority += 0.3
        
        if metrics.generalization_score < 0.6:
            base_priority += 0.2
        
        return min(1.0, base_priority)
    
    def _estimate_expected_improvement(self, 
                                     growth_type: str,
                                     metrics: NetworkGrowthMetrics) -> float:
        """估计预期改善程度"""
        if growth_type == 'depth':
            return min(0.1, (1.0 - metrics.feature_diversity) * 0.2)
        elif growth_type == 'width':
            return min(0.05, (1.0 - metrics.memory_efficiency) * 0.1)
        return 0.0
    
    def _assess_growth_risk(self, 
                          growth_type: str,
                          metrics: NetworkGrowthMetrics) -> float:
        """评估增长风险"""
        base_risk = 0.1
        
        if growth_type == 'depth':
            # 深度增长的主要风险是梯度消失
            if metrics.gradient_flow_health < 0.5:
                base_risk += 0.3
        elif growth_type == 'width':
            # 宽度增长的主要风险是过拟合
            if metrics.memory_efficiency > 0.9:
                base_risk += 0.4
        
        return min(1.0, base_risk)
    
    def _determine_target_layers(self, growth_config: Dict[str, Any]) -> List[int]:
        """确定目标层索引"""
        if 'insertion_position' in growth_config:
            return [growth_config['insertion_position']]
        elif 'growth_layers' in growth_config:
            return growth_config['growth_layers']
        return []
    
    def get_growth_statistics(self) -> Dict[str, Any]:
        """获取增长统计信息"""
        return {
            'total_depth_growths': self.total_depth_growths,
            'total_width_growths': self.total_width_growths,
            'consecutive_no_growth': self.consecutive_no_growth,
            'growth_history_length': len(self.growth_history),
            'depth_width_ratio': (
                self.total_depth_growths / max(1, self.total_depth_growths + self.total_width_growths)
            ),
            'recent_growth_trend': list(self.decision_history)[-10:] if self.decision_history else []
        }
    
    def get_optimization_recommendations(self) -> List[str]:
        """获取优化建议"""
        recommendations = []
        
        stats = self.get_growth_statistics()
        
        if stats['depth_width_ratio'] < 0.3:
            recommendations.append("建议增加深度增长频率，当前过度依赖宽度扩展")
        
        if stats['consecutive_no_growth'] > 10:
            recommendations.append("长期无增长，建议检查增长约束是否过于严格")
        
        if self.total_depth_growths == 0:
            recommendations.append("尚未进行深度增长，建议检查深度优先策略配置")
        
        return recommendations


def create_balanced_growth_manager(
    task_type: str = "classification",
    max_neurons: int = 100000,
    max_depth: int = 50,
    enable_depth_priority: bool = True
) -> BalancedGrowthManager:
    """创建平衡增长管理器的便捷函数"""
    
    constraints = GrowthConstraintsProfile(
        max_total_neurons=max_neurons,
        max_network_depth=max_depth,
        max_layer_width=min(2048, max_neurons // 10)
    )
    
    return BalancedGrowthManager(
        task_type=task_type,
        constraints_profile=constraints,
        enable_depth_priority=enable_depth_priority
    )

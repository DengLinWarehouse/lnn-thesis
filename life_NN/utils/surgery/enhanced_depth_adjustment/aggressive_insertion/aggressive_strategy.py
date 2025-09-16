# -*- coding: utf-8 -*-
"""
激进插入策略主类

统一管理激进式层级插入的各个组件。

作者：DengLinWarehouse
版本：v2.0 - 模块化重构版
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn

from .health_evaluator import NetworkHealthEvaluator, RescueModeController
from .insertion_finder import OpportunityFinder
from .layer_factory import AdaptiveLayerFactory, RescueLayerFactory, BridgeLayerFactory


class AggressiveInsertionStrategy:
    """激进式层级插入策略"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化激进式插入策略
        
        参数:
            config: 配置参数字典
        """
        self.config = config or {}
        
        # 初始化各个组件
        self.health_evaluator = NetworkHealthEvaluator()
        self.rescue_controller = RescueModeController(config)
        self.opportunity_finder = OpportunityFinder(config)
        
        # 初始化层工厂
        self.adaptive_factory = AdaptiveLayerFactory()
        self.rescue_factory = RescueLayerFactory()
        self.bridge_factory = BridgeLayerFactory()
        
        # 策略统计
        self.insertion_count = 0
        self.rescue_insertions = 0
        self.strategy_statistics = {
            'total_insertions': 0,
            'successful_insertions': 0,
            'rescue_mode_activations': 0,
            'strategy_usage': {}
        }
    
    def evaluate_network_health(self, network: nn.Module, 
                              training_metrics: Dict[str, float]) -> Dict[str, float]:
        """
        多维度网络健康评估
        
        参数:
            network: 目标网络
            training_metrics: 训练指标字典
        
        返回:
            健康评估结果字典
        """
        return self.health_evaluator.evaluate_network_health(network, training_metrics)
    
    def should_activate_rescue_mode(self, health_scores: Dict[str, float],
                                  training_metrics: Dict[str, float]) -> bool:
        """
        判断是否应该激活救援模式
        
        参数:
            health_scores: 健康评估结果
            training_metrics: 训练指标
        
        返回:
            是否激活救援模式
        """
        return self.rescue_controller.should_activate_rescue_mode(health_scores, training_metrics)
    
    def find_insertion_opportunities(self, network: nn.Module,
                                   health_scores: Dict[str, float],
                                   training_metrics: Dict[str, float]) -> List[Dict]:
        """
        寻找层级插入机会（激进策略）
        
        参数:
            network: 目标网络
            health_scores: 健康评估结果
            training_metrics: 训练指标
        
        返回:
            插入机会列表
        """
        # 判断救援模式
        rescue_mode = self.rescue_controller.should_activate_rescue_mode(health_scores, training_metrics)
        
        # 查找插入机会
        opportunities = self.opportunity_finder.find_insertion_opportunities(
            network, health_scores, training_metrics, rescue_mode
        )
        
        return opportunities
    
    def create_insertion_layer(self, opportunity: Dict[str, Any]) -> Optional[nn.Module]:
        """
        根据插入机会创建新层
        
        参数:
            opportunity: 插入机会字典
            
        返回:
            创建的新层
        """
        strategy = opportunity['strategy']
        prev_layer = opportunity['prev_layer']
        next_layer = opportunity['next_layer']
        rescue_mode = opportunity.get('rescue_mode', False)
        
        try:
            if strategy == 'linear_to_linear_relaxed':
                return self.adaptive_factory.create_adaptive_linear(prev_layer, next_layer)
            elif strategy == 'conv_to_conv_relaxed':
                return self.adaptive_factory.create_adaptive_conv(prev_layer, next_layer)
            elif strategy == 'conv_to_linear_aggressive':
                return self.bridge_factory.create_conv_to_linear_bridge(prev_layer, next_layer)
            elif strategy == 'linear_to_conv_experimental':
                return self.bridge_factory.create_linear_to_conv_bridge(prev_layer, next_layer)
            elif strategy == 'rescue_attention':
                return self.rescue_factory.create_rescue_attention(prev_layer, next_layer)
            elif strategy == 'rescue_residual':
                return self.rescue_factory.create_rescue_residual(prev_layer, next_layer)
            elif strategy == 'universal_rescue':
                return self.rescue_factory.create_universal_rescue_layer(prev_layer, next_layer)
            else:
                print(f"未知的插入策略: {strategy}")
                return None
                
        except Exception as e:
            print(f"创建插入层失败 ({strategy}): {e}")
            return None
    
    def update_network_state(self, training_metrics: Dict[str, float]):
        """
        更新网络状态
        
        参数:
            training_metrics: 训练指标
        """
        self.rescue_controller.update_network_state(training_metrics)
    
    def get_strategy_statistics(self) -> Dict[str, Any]:
        """
        获取策略统计信息
        
        返回:
            策略统计字典
        """
        # 更新统计信息
        rescue_status = self.rescue_controller.get_rescue_mode_status()
        
        self.strategy_statistics.update({
            'total_insertions': self.insertion_count,
            'rescue_mode_activations': rescue_status['activation_count'],
            'rescue_mode_active': rescue_status['is_active'],
            'health_evaluation_count': len(self.health_evaluator.evaluation_history),
            'rescue_effectiveness': self.rescue_controller.get_rescue_effectiveness()
        })
        
        return self.strategy_statistics.copy()
    
    def reset_strategy_state(self):
        """重置策略状态"""
        self.insertion_count = 0
        self.rescue_insertions = 0
        self.strategy_statistics = {
            'total_insertions': 0,
            'successful_insertions': 0,
            'rescue_mode_activations': 0,
            'strategy_usage': {}
        }
        
        # 重置各组件状态
        self.rescue_controller.reset_rescue_mode()
        self.health_evaluator.evaluation_history.clear()
        
        print("🔄 激进插入策略状态已重置")
    
    def get_comprehensive_report(self, network: nn.Module, 
                               training_metrics: Dict[str, float]) -> Dict[str, Any]:
        """
        获取综合报告
        
        参数:
            network: 目标网络
            training_metrics: 训练指标
            
        返回:
            综合报告字典
        """
        health_report = self.health_evaluator.get_health_report(network, training_metrics)
        rescue_status = self.rescue_controller.get_rescue_mode_status()
        strategy_stats = self.get_strategy_statistics()
        
        return {
            'health_report': health_report,
            'rescue_status': rescue_status,
            'strategy_statistics': strategy_stats,
            'recommendations': self._generate_strategy_recommendations(health_report, rescue_status)
        }
    
    def _generate_strategy_recommendations(self, health_report: Dict[str, Any], 
                                         rescue_status: Dict[str, Any]) -> List[str]:
        """生成策略建议"""
        recommendations = []
        
        if rescue_status['is_active']:
            recommendations.append("当前处于救援模式，建议密切监控网络恢复情况")
        
        if health_report['health_scores']['overall_health'] < 0.4:
            recommendations.append("网络健康度较低，建议激活更激进的插入策略")
        
        if len(health_report['health_issues']) > 2:
            recommendations.append("存在多个健康问题，建议进行全面的网络重构")
        
        if rescue_status['activation_count'] > 5:
            recommendations.append("救援模式激活频繁，建议调整网络初始化或训练策略")
        
        if not recommendations:
            recommendations.append("网络状态良好，继续当前策略")
        
        return recommendations

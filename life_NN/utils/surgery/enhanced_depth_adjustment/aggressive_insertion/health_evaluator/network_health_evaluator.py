# -*- coding: utf-8 -*-
"""
网络健康评估器

多维度评估网络的健康状态。

作者：DengLinWarehouse
版本：v1.0 - 健康评估模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from life_NN.models.layers.life_linear import LifeLinear
from life_NN.models.layers.life_conv import LifeConv2d


class NetworkHealthEvaluator:
    """网络健康评估器"""
    
    def __init__(self):
        """初始化网络健康评估器"""
        self.evaluation_history = []
        self.health_weights = {
            'accuracy_health': 0.4,
            'loss_health': 0.3,
            'gradient_health': 0.2,
            'structure_health': 0.1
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
        health_scores = {}
        
        # 1. 准确率健康度
        accuracy = training_metrics.get('accuracy', 0.0)
        health_scores['accuracy_health'] = min(accuracy / 0.8, 1.0)  # 80%为满分
        
        # 2. 损失健康度
        loss = training_metrics.get('loss', float('inf'))
        health_scores['loss_health'] = max(0.0, 1.0 - loss / 3.0)  # 损失3.0以上为0分
        
        # 3. 梯度健康度
        gradient_norm = training_metrics.get('gradient_norm', 0.0)
        health_scores['gradient_health'] = min(gradient_norm / 1.0, 1.0)  # 梯度范数1.0为满分
        
        # 4. 结构健康度（神经元存活率）
        structure_health = self._evaluate_structure_health(network)
        health_scores['structure_health'] = structure_health
        
        # 5. 综合健康度
        overall_health = sum(health_scores[key] * self.health_weights[key] 
                           for key in self.health_weights.keys())
        health_scores['overall_health'] = overall_health
        
        # 记录评估历史
        self.evaluation_history.append(health_scores.copy())
        
        return health_scores
    
    def _evaluate_structure_health(self, network: nn.Module) -> float:
        """评估网络结构健康度"""
        total_neurons = 0
        alive_neurons = 0
        
        for module in network.modules():
            if isinstance(module, (LifeLinear, LifeConv2d)):
                if hasattr(module, 'alive_mask'):
                    total_neurons += module.alive_mask.numel()
                    alive_neurons += module.alive_mask.sum().item()
        
        structure_health = alive_neurons / max(total_neurons, 1)
        return structure_health
    
    def get_health_trend(self, window_size: int = 10) -> Dict[str, float]:
        """
        获取健康度趋势
        
        参数:
            window_size: 滑动窗口大小
            
        返回:
            健康度趋势字典
        """
        if len(self.evaluation_history) < 2:
            return {'trend': 0.0, 'stability': 1.0}
        
        recent_evaluations = self.evaluation_history[-window_size:]
        
        # 计算整体健康度趋势
        overall_healths = [eval_result['overall_health'] for eval_result in recent_evaluations]
        
        if len(overall_healths) >= 2:
            trend = overall_healths[-1] - overall_healths[0]
            stability = 1.0 - (max(overall_healths) - min(overall_healths))
        else:
            trend = 0.0
            stability = 1.0
        
        return {
            'trend': trend,
            'stability': max(0.0, stability),
            'current_health': overall_healths[-1] if overall_healths else 0.0,
            'avg_health': sum(overall_healths) / len(overall_healths) if overall_healths else 0.0
        }
    
    def diagnose_health_issues(self, health_scores: Dict[str, float]) -> List[str]:
        """
        诊断健康问题
        
        参数:
            health_scores: 健康评估结果
            
        返回:
            问题诊断列表
        """
        issues = []
        
        if health_scores.get('accuracy_health', 1.0) < 0.5:
            issues.append('准确率过低')
        
        if health_scores.get('loss_health', 1.0) < 0.5:
            issues.append('损失过高')
        
        if health_scores.get('gradient_health', 1.0) < 0.3:
            issues.append('梯度消失或爆炸')
        
        if health_scores.get('structure_health', 1.0) < 0.7:
            issues.append('神经元大量死亡')
        
        if health_scores.get('overall_health', 1.0) < 0.4:
            issues.append('整体健康度严重不足')
        
        return issues
    
    def get_health_report(self, network: nn.Module, 
                         training_metrics: Dict[str, float]) -> Dict[str, Any]:
        """
        获取完整的健康报告
        
        参数:
            network: 目标网络
            training_metrics: 训练指标
            
        返回:
            完整健康报告
        """
        health_scores = self.evaluate_network_health(network, training_metrics)
        health_trend = self.get_health_trend()
        health_issues = self.diagnose_health_issues(health_scores)
        
        return {
            'health_scores': health_scores,
            'health_trend': health_trend,
            'health_issues': health_issues,
            'recommendation': self._generate_recommendation(health_scores, health_issues)
        }
    
    def _generate_recommendation(self, health_scores: Dict[str, float], 
                               issues: List[str]) -> str:
        """生成健康改善建议"""
        if not issues:
            return "网络健康状态良好，继续当前训练策略"
        
        if '准确率过低' in issues:
            return "建议增加网络容量或调整学习率"
        elif '损失过高' in issues:
            return "建议检查数据质量或降低学习率"
        elif '梯度消失或爆炸' in issues:
            return "建议激活救援模式，插入残差连接"
        elif '神经元大量死亡' in issues:
            return "建议激活救援模式，插入新的生命层"
        else:
            return "建议激活救援模式，进行激进式网络重构"

# -*- coding: utf-8 -*-
"""
指标分析器

分析各种性能指标。

作者：DengLinWarehouse
版本：v1.0 - 指标分析模块
"""

from typing import Dict, List, Optional, Any
import torch
import torch.nn as nn


class MetricsAnalyzer:
    """指标分析器"""
    
    def __init__(self):
        """初始化指标分析器"""
        pass
    
    def analyze_metrics(self, metrics: Dict[str, float]) -> Dict[str, Any]:
        """
        分析性能指标
        
        参数:
            metrics: 性能指标字典
            
        返回:
            分析结果
        """
        analysis = {
            'overall_score': self._calculate_overall_score(metrics),
            'metric_grades': self._grade_metrics(metrics),
            'recommendations': self._generate_recommendations(metrics)
        }
        
        return analysis
    
    def _calculate_overall_score(self, metrics: Dict[str, float]) -> float:
        """计算综合评分"""
        weights = {
            'accuracy': 0.4,
            'loss': -0.3,  # 损失越低越好
            'gradient_norm': 0.2,
            'learning_rate': 0.1
        }
        
        score = 0.0
        total_weight = 0.0
        
        for metric, value in metrics.items():
            if metric in weights:
                weight = weights[metric]
                if metric == 'loss':
                    # 损失需要反向计算
                    normalized_value = max(0, 1 - value / 5.0)  # 假设损失5.0为最差
                else:
                    normalized_value = min(1.0, value)
                
                score += weight * normalized_value
                total_weight += abs(weight)
        
        return score / total_weight if total_weight > 0 else 0.0
    
    def _grade_metrics(self, metrics: Dict[str, float]) -> Dict[str, str]:
        """给指标评级"""
        grades = {}
        
        for metric, value in metrics.items():
            if metric == 'accuracy':
                if value >= 0.9:
                    grade = 'A'
                elif value >= 0.8:
                    grade = 'B'
                elif value >= 0.7:
                    grade = 'C'
                elif value >= 0.6:
                    grade = 'D'
                else:
                    grade = 'F'
            elif metric == 'loss':
                if value <= 0.1:
                    grade = 'A'
                elif value <= 0.5:
                    grade = 'B'
                elif value <= 1.0:
                    grade = 'C'
                elif value <= 2.0:
                    grade = 'D'
                else:
                    grade = 'F'
            else:
                # 其他指标的简单评级
                if value >= 0.8:
                    grade = 'A'
                elif value >= 0.6:
                    grade = 'B'
                elif value >= 0.4:
                    grade = 'C'
                elif value >= 0.2:
                    grade = 'D'
                else:
                    grade = 'F'
            
            grades[metric] = grade
        
        return grades
    
    def _generate_recommendations(self, metrics: Dict[str, float]) -> List[str]:
        """生成改进建议"""
        recommendations = []
        
        accuracy = metrics.get('accuracy', 0.0)
        loss = metrics.get('loss', float('inf'))
        gradient_norm = metrics.get('gradient_norm', 0.0)
        
        if accuracy < 0.6:
            recommendations.append("准确率较低，建议增加网络容量或调整学习策略")
        
        if loss > 2.0:
            recommendations.append("损失过高，建议检查数据质量或降低学习率")
        
        if gradient_norm < 0.01:
            recommendations.append("梯度范数过小，可能存在梯度消失问题")
        elif gradient_norm > 10.0:
            recommendations.append("梯度范数过大，可能存在梯度爆炸问题")
        
        if not recommendations:
            recommendations.append("各项指标表现良好，继续当前训练策略")
        
        return recommendations

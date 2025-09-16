# -*- coding: utf-8 -*-
"""
性能跟踪器

跟踪和分析网络性能指标。

作者：DengLinWarehouse
版本：v1.0 - 性能跟踪模块
"""

from typing import Dict, List, Optional, Any
import torch
import torch.nn as nn


class PerformanceTracker:
    """性能跟踪器"""
    
    def __init__(self):
        """初始化性能跟踪器"""
        self.performance_history = []
        self.baseline_performance = None
        self.performance_trends = {}
        
    def update_performance_tracking(self, 
                                  current_performance: Dict[str, float],
                                  layer_health_scores: Dict[str, float]) -> Dict[str, Any]:
        """
        更新性能跟踪
        
        参数:
            current_performance: 当前性能指标
            layer_health_scores: 层健康评分
            
        返回:
            性能分析结果
        """
        # 记录性能历史
        performance_record = {
            'performance': current_performance.copy(),
            'health_scores': layer_health_scores.copy(),
            'timestamp': len(self.performance_history)
        }
        self.performance_history.append(performance_record)
        
        # 设置基线性能
        if self.baseline_performance is None:
            self.baseline_performance = current_performance.copy()
        
        # 分析性能趋势
        trend_analysis = self._analyze_performance_trends()
        
        # 计算性能改善
        improvement_analysis = self._calculate_performance_improvement(current_performance)
        
        return {
            'trend_analysis': trend_analysis,
            'improvement_analysis': improvement_analysis,
            'performance_record': performance_record
        }
    
    def _analyze_performance_trends(self, window_size: int = 10) -> Dict[str, Any]:
        """分析性能趋势"""
        if len(self.performance_history) < 2:
            return {'trend': 'insufficient_data'}
        
        recent_records = self.performance_history[-window_size:]
        
        trends = {}
        for metric in ['accuracy', 'loss', 'gradient_norm']:
            values = [record['performance'].get(metric, 0) for record in recent_records]
            if len(values) >= 2:
                trend = values[-1] - values[0]
                trends[metric] = {
                    'trend': trend,
                    'direction': 'improving' if trend > 0 else 'declining' if trend < 0 else 'stable'
                }
        
        return trends
    
    def _calculate_performance_improvement(self, current_performance: Dict[str, float]) -> Dict[str, float]:
        """计算性能改善"""
        if self.baseline_performance is None:
            return {'improvement': 0.0}
        
        improvements = {}
        for metric, current_value in current_performance.items():
            baseline_value = self.baseline_performance.get(metric, current_value)
            if baseline_value != 0:
                improvement = (current_value - baseline_value) / abs(baseline_value)
                improvements[f'{metric}_improvement'] = improvement
        
        return improvements
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """获取性能摘要"""
        if not self.performance_history:
            return {'status': 'no_data'}
        
        latest = self.performance_history[-1]
        
        return {
            'latest_performance': latest['performance'],
            'latest_health': latest['health_scores'],
            'history_length': len(self.performance_history),
            'baseline_performance': self.baseline_performance,
            'trends': self._analyze_performance_trends()
        }

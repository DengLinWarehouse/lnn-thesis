# -*- coding: utf-8 -*-
"""
评分调整器

根据网络状态调整插入机会评分。

作者：DengLinWarehouse
版本：v1.0 - 评分调整模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn


class ScoreAdjuster:
    """评分调整器"""
    
    def __init__(self):
        """初始化评分调整器"""
        pass
    
    def adjust_score(self, base_score: float, 
                    health_scores: Dict[str, float],
                    training_metrics: Dict[str, float],
                    rescue_mode: bool) -> float:
        """
        调整插入机会评分
        
        参数:
            base_score: 基础评分
            health_scores: 健康评估结果
            training_metrics: 训练指标
            rescue_mode: 是否为救援模式
            
        返回:
            调整后的评分
        """
        # 根据健康状况调整
        score = self._adjust_score_by_health(base_score, health_scores, rescue_mode)
        
        # 根据训练指标调整
        score = self._adjust_score_by_metrics(score, training_metrics, rescue_mode)
        
        return max(0.0, min(1.0, score))
    
    def _adjust_score_by_health(self, base_score: float, 
                               health_scores: Dict[str, float],
                               rescue_mode: bool) -> float:
        """根据网络健康状况调整评分"""
        overall_health = health_scores.get('overall_health', 0.5)
        
        if rescue_mode:
            # 救援模式下，健康度越低，插入需求越强
            health_bonus = (1.0 - overall_health) * 0.3
            return min(base_score + health_bonus, 1.0)
        else:
            # 正常模式下，适度调整
            health_adjustment = (overall_health - 0.5) * 0.1
            return max(base_score + health_adjustment, 0.1)
    
    def _adjust_score_by_metrics(self, base_score: float,
                                training_metrics: Dict[str, float],
                                rescue_mode: bool) -> float:
        """根据训练指标调整评分"""
        accuracy = training_metrics.get('accuracy', 0.5)
        loss = training_metrics.get('loss', 1.0)
        
        if rescue_mode:
            # 救援模式下，表现越差，插入需求越强
            performance_penalty = max(0.0, (0.5 - accuracy) * 0.4)
            loss_penalty = max(0.0, (loss - 1.0) * 0.1)
            return min(base_score + performance_penalty + loss_penalty, 1.0)
        else:
            # 正常模式下，根据表现适度调整
            performance_adjustment = (accuracy - 0.5) * 0.1
            return max(base_score + performance_adjustment, 0.1)
    
    def get_score_breakdown(self, base_score: float,
                           health_scores: Dict[str, float],
                           training_metrics: Dict[str, float],
                           rescue_mode: bool) -> Dict[str, float]:
        """
        获取评分调整的详细分解
        
        参数:
            base_score: 基础评分
            health_scores: 健康评估结果
            training_metrics: 训练指标
            rescue_mode: 是否为救援模式
            
        返回:
            评分分解字典
        """
        breakdown = {
            'base_score': base_score,
            'health_adjustment': 0.0,
            'metrics_adjustment': 0.0,
            'rescue_mode_bonus': 0.0,
            'final_score': base_score
        }
        
        # 健康状况调整
        overall_health = health_scores.get('overall_health', 0.5)
        if rescue_mode:
            health_adjustment = (1.0 - overall_health) * 0.3
        else:
            health_adjustment = (overall_health - 0.5) * 0.1
        
        breakdown['health_adjustment'] = health_adjustment
        
        # 训练指标调整
        accuracy = training_metrics.get('accuracy', 0.5)
        loss = training_metrics.get('loss', 1.0)
        
        if rescue_mode:
            performance_penalty = max(0.0, (0.5 - accuracy) * 0.4)
            loss_penalty = max(0.0, (loss - 1.0) * 0.1)
            metrics_adjustment = performance_penalty + loss_penalty
        else:
            metrics_adjustment = (accuracy - 0.5) * 0.1
        
        breakdown['metrics_adjustment'] = metrics_adjustment
        
        # 救援模式奖励
        if rescue_mode:
            breakdown['rescue_mode_bonus'] = 0.1
        
        # 计算最终评分
        final_score = base_score + health_adjustment + metrics_adjustment
        if rescue_mode:
            final_score += breakdown['rescue_mode_bonus']
        
        breakdown['final_score'] = max(0.0, min(1.0, final_score))
        
        return breakdown

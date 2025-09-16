# -*- coding: utf-8 -*-
"""
插入机会查找器

寻找和评估层级插入机会。

作者：DengLinWarehouse
版本：v1.0 - 机会查找模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from life_NN.models.layers.life_linear import LifeLinear
from life_NN.models.layers.life_conv import LifeConv2d

from .compatibility_checker import CompatibilityChecker
from .score_adjuster import ScoreAdjuster


class OpportunityFinder:
    """插入机会查找器"""
    
    def __init__(self, config: Optional[Dict] = None):
        """初始化机会查找器"""
        self.config = config or {}
        self.compatibility_checker = CompatibilityChecker()
        self.score_adjuster = ScoreAdjuster()
        
        # 激进模式参数
        self.aggressive_params = {
            'max_insertions_per_epoch': 5,
            'insertion_probability': 0.8,
            'compatibility_threshold': 0.4,
            'cooldown_period': 20,
            'min_network_depth': 1,
            'max_network_depth': 50
        }
        self.aggressive_params.update(self.config.get('aggressive_params', {}))
    
    def find_insertion_opportunities(self, network: nn.Module,
                                   health_scores: Dict[str, float],
                                   training_metrics: Dict[str, float],
                                   rescue_mode: bool = False) -> List[Dict]:
        """
        寻找层级插入机会（激进策略）
        
        参数:
            network: 目标网络
            health_scores: 健康评估结果
            training_metrics: 训练指标
            rescue_mode: 是否为救援模式
        
        返回:
            插入机会列表
        """
        opportunities = []
        
        # 根据模式选择不同的策略参数
        if rescue_mode:
            compatibility_threshold = 0.2  # 救援模式下进一步降低门槛
            max_insertions = self.aggressive_params['max_insertions_per_epoch']
            insertion_probability = 0.9  # 救援模式下提高插入概率
        else:
            compatibility_threshold = self.aggressive_params['compatibility_threshold']
            max_insertions = 3  # 正常模式下适度激进
            insertion_probability = self.aggressive_params['insertion_probability']
        
        # 获取增强模板
        enhanced_templates = self._get_enhanced_templates()
        
        # 遍历所有可能的插入位置
        layers = list(network.modules())
        for i in range(len(layers) - 1):
            if len(opportunities) >= max_insertions:
                break
                
            prev_layer = layers[i]
            next_layer = layers[i + 1]
            
            # 跳过非生命层（但在救援模式下放宽限制）
            if not rescue_mode:
                if not isinstance(prev_layer, (LifeLinear, LifeConv2d)):
                    continue
                if not isinstance(next_layer, (LifeLinear, LifeConv2d)):
                    continue
            
            # 评估所有可能的插入策略
            for strategy_name, template in enhanced_templates.items():
                if self.compatibility_checker.check_compatibility(prev_layer, next_layer, strategy_name):
                    base_score = template['compatibility_score']
                    
                    # 根据网络健康状况和训练指标调整评分
                    adjusted_score = self.score_adjuster.adjust_score(
                        base_score, health_scores, training_metrics, rescue_mode
                    )
                    
                    # 检查是否满足插入条件
                    if (adjusted_score >= compatibility_threshold and 
                        torch.rand(1).item() < insertion_probability):
                        
                        opportunities.append({
                            'position': i + 1,
                            'strategy': strategy_name,
                            'template': template,
                            'score': adjusted_score,
                            'prev_layer': prev_layer,
                            'next_layer': next_layer,
                            'rescue_mode': rescue_mode
                        })
        
        # 按评分排序，优先选择高分机会
        opportunities.sort(key=lambda x: x['score'], reverse=True)
        
        return opportunities[:max_insertions]
    
    def _get_enhanced_templates(self) -> Dict[str, Dict]:
        """获取增强插入模板"""
        return {
            'linear_to_linear_relaxed': {
                'compatibility_score': 0.8,
                'description': '放宽条件的全连接层插入'
            },
            'conv_to_conv_relaxed': {
                'compatibility_score': 0.7,
                'description': '放宽条件的卷积层插入'
            },
            'conv_to_linear_aggressive': {
                'compatibility_score': 0.6,
                'description': '激进的卷积到全连接插入'
            },
            'linear_to_conv_experimental': {
                'compatibility_score': 0.5,
                'description': '实验性全连接到卷积插入'
            },
            'rescue_attention': {
                'compatibility_score': 0.9,
                'description': '救援模式注意力层'
            },
            'rescue_residual': {
                'compatibility_score': 0.8,
                'description': '救援模式残差连接'
            },
            'universal_rescue': {
                'compatibility_score': 0.7,
                'description': '通用救援层'
            }
        }

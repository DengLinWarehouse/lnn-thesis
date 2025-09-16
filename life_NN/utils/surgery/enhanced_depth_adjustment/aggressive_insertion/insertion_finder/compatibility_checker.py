# -*- coding: utf-8 -*-
"""
兼容性检查器

检查层级插入的兼容性条件。

作者：DengLinWarehouse
版本：v1.0 - 兼容性检查模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from life_NN.models.layers.life_linear import LifeLinear
from life_NN.models.layers.life_conv import LifeConv2d


class CompatibilityChecker:
    """兼容性检查器"""
    
    def __init__(self):
        """初始化兼容性检查器"""
        pass
    
    def check_compatibility(self, prev_layer: nn.Module, next_layer: nn.Module, strategy: str) -> bool:
        """
        检查层级插入兼容性
        
        参数:
            prev_layer: 前一层
            next_layer: 后一层
            strategy: 插入策略
            
        返回:
            是否兼容
        """
        if strategy == 'linear_to_linear_relaxed':
            return self._check_linear_to_linear_relaxed(prev_layer, next_layer)
        elif strategy == 'conv_to_conv_relaxed':
            return self._check_conv_to_conv_relaxed(prev_layer, next_layer)
        elif strategy == 'conv_to_linear_aggressive':
            return self._check_conv_to_linear_aggressive(prev_layer, next_layer)
        elif strategy == 'linear_to_conv_experimental':
            return self._check_linear_to_conv_experimental(prev_layer, next_layer)
        elif strategy == 'rescue_attention':
            return self._check_rescue_attention_feasible(prev_layer, next_layer)
        elif strategy == 'rescue_residual':
            return self._check_rescue_residual_feasible(prev_layer, next_layer)
        elif strategy == 'universal_rescue':
            return self._check_universal_rescue_condition(prev_layer, next_layer)
        else:
            return False
    
    def _check_linear_to_linear_relaxed(self, prev_layer: nn.Module, next_layer: nn.Module) -> bool:
        """放宽条件的全连接层检查"""
        if isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeLinear):
            return True
        
        # 放宽条件：允许普通Linear层
        if isinstance(prev_layer, (LifeLinear, nn.Linear)) and isinstance(next_layer, (LifeLinear, nn.Linear)):
            return True
        
        return False
    
    def _check_conv_to_conv_relaxed(self, prev_layer: nn.Module, next_layer: nn.Module) -> bool:
        """放宽条件的卷积层检查"""
        if isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeConv2d):
            return True
        
        # 放宽条件：允许普通Conv2d层
        if isinstance(prev_layer, (LifeConv2d, nn.Conv2d)) and isinstance(next_layer, (LifeConv2d, nn.Conv2d)):
            return True
        
        return False
    
    def _check_conv_to_linear_aggressive(self, prev_layer: nn.Module, next_layer: nn.Module) -> bool:
        """激进的卷积到全连接检查"""
        return (isinstance(prev_layer, (LifeConv2d, nn.Conv2d)) and 
                isinstance(next_layer, (LifeLinear, nn.Linear)))
    
    def _check_linear_to_conv_experimental(self, prev_layer: nn.Module, next_layer: nn.Module) -> bool:
        """实验性全连接到卷积检查"""
        # 这是实验性功能，需要特殊的维度重塑
        return (isinstance(prev_layer, (LifeLinear, nn.Linear)) and 
                isinstance(next_layer, (LifeConv2d, nn.Conv2d)))
    
    def _check_rescue_attention_feasible(self, prev_layer: nn.Module, next_layer: nn.Module) -> bool:
        """检查救援注意力层可行性"""
        # 注意力层可以插入到任何两个生命层之间
        return (isinstance(prev_layer, (LifeLinear, LifeConv2d)) or 
                isinstance(next_layer, (LifeLinear, LifeConv2d)))
    
    def _check_rescue_residual_feasible(self, prev_layer: nn.Module, next_layer: nn.Module) -> bool:
        """检查救援残差连接可行性"""
        # 残差连接需要维度匹配
        prev_dim = self._get_output_dim(prev_layer)
        next_dim = self._get_input_dim(next_layer)
        
        return prev_dim is not None and next_dim is not None and prev_dim == next_dim
    
    def _check_universal_rescue_condition(self, prev_layer: nn.Module, next_layer: nn.Module) -> bool:
        """检查通用救援条件"""
        # 通用救援层可以插入到任何位置
        return True
    
    def _get_output_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输出维度"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.out_features
        elif isinstance(layer, (LifeConv2d, nn.Conv2d)):
            return layer.out_channels
        return None
    
    def _get_input_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输入维度"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.in_features
        elif isinstance(layer, (LifeConv2d, nn.Conv2d)):
            return layer.in_channels
        return None

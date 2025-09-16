# -*- coding: utf-8 -*-
"""
自适应层工厂

创建各种自适应层。

作者：DengLinWarehouse
版本：v1.0 - 自适应层工厂模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from life_NN.models.layers.life_linear import LifeLinear
from life_NN.models.layers.life_conv import LifeConv2d


class AdaptiveLayerFactory:
    """自适应层工厂"""
    
    def __init__(self):
        """初始化自适应层工厂"""
        pass
    
    def create_adaptive_linear(self, prev_layer: nn.Module, next_layer: nn.Module) -> nn.Module:
        """创建自适应线性层"""
        prev_dim = self._get_output_dim(prev_layer)
        next_dim = self._get_input_dim(next_layer)
        
        if prev_dim is None or next_dim is None:
            raise ValueError("无法确定层维度")
        
        # 选择合适的隐藏维度
        hidden_dim = max(prev_dim, next_dim)
        
        return LifeLinear(
            in_features=prev_dim,
            out_features=hidden_dim,
            bias=True,
            life_init=2.5,
            death_threshold=0.1,
            life_decay=0.001,
            name="adaptive_linear_insertion"
        )
    
    def create_adaptive_conv(self, prev_layer: nn.Module, next_layer: nn.Module) -> nn.Module:
        """创建自适应卷积层"""
        prev_channels = self._get_output_channels(prev_layer)
        next_channels = self._get_input_channels(next_layer)
        
        if prev_channels is None or next_channels is None:
            raise ValueError("无法确定卷积层通道数")
        
        # 选择合适的输出通道数
        out_channels = max(prev_channels, next_channels)
        
        return LifeConv2d(
            in_channels=prev_channels,
            out_channels=out_channels,
            kernel_size=3,
            padding=1,
            bias=True,
            life_init=2.5,
            death_threshold=0.1,
            life_decay=0.001,
            name="adaptive_conv_insertion"
        )
    
    def _get_output_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输出维度"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.out_features
        return None
    
    def _get_input_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输入维度"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.in_features
        return None
    
    def _get_output_channels(self, layer: nn.Module) -> Optional[int]:
        """获取卷积层的输出通道数"""
        if isinstance(layer, (LifeConv2d, nn.Conv2d)):
            return layer.out_channels
        return None
    
    def _get_input_channels(self, layer: nn.Module) -> Optional[int]:
        """获取卷积层的输入通道数"""
        if isinstance(layer, (LifeConv2d, nn.Conv2d)):
            return layer.in_channels
        return None

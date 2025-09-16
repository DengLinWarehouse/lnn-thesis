# -*- coding: utf-8 -*-
"""
桥接层工厂

创建不同类型层之间的桥接层。

作者：DengLinWarehouse
版本：v1.0 - 桥接层工厂模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from life_NN.models.layers.life_linear import LifeLinear
from life_NN.models.layers.life_conv import LifeConv2d


class BridgeLayerFactory:
    """桥接层工厂"""
    
    def __init__(self):
        """初始化桥接层工厂"""
        pass
    
    def create_conv_to_linear_bridge(self, prev_layer: nn.Module, next_layer: nn.Module) -> nn.Module:
        """创建卷积到全连接的桥接层"""
        prev_channels = self._get_output_channels(prev_layer)
        next_features = self._get_input_features(next_layer)
        
        class ConvToLinearBridge(nn.Module):
            def __init__(self, in_channels, out_features):
                super().__init__()
                # 自适应池化到固定大小
                self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
                self.flatten = nn.Flatten()
                # 计算池化后的特征数
                pooled_features = in_channels * 4 * 4
                self.bridge = LifeLinear(
                    in_features=pooled_features,
                    out_features=out_features,
                    bias=True,
                    life_init=2.0,
                    death_threshold=0.12,
                    life_decay=0.001,
                    name="conv_to_linear_bridge"
                )
                
            def forward(self, x):
                x = self.adaptive_pool(x)
                x = self.flatten(x)
                return self.bridge(x)
        
        return ConvToLinearBridge(prev_channels, next_features)
    
    def create_linear_to_conv_bridge(self, prev_layer: nn.Module, next_layer: nn.Module) -> nn.Module:
        """创建全连接到卷积的桥接层"""
        prev_features = self._get_output_features(prev_layer)
        next_channels = self._get_input_channels(next_layer)
        
        class LinearToConvBridge(nn.Module):
            def __init__(self, in_features, out_channels):
                super().__init__()
                # 计算重塑后的特征图大小
                self.spatial_size = 8  # 固定为8x8
                bridge_features = out_channels * self.spatial_size * self.spatial_size
                
                self.bridge = LifeLinear(
                    in_features=in_features,
                    out_features=bridge_features,
                    bias=True,
                    life_init=2.0,
                    death_threshold=0.12,
                    life_decay=0.001,
                    name="linear_to_conv_bridge"
                )
                self.out_channels = out_channels
                
            def forward(self, x):
                x = self.bridge(x)
                # 重塑为卷积特征图格式
                batch_size = x.size(0)
                return x.view(batch_size, self.out_channels, self.spatial_size, self.spatial_size)
        
        return LinearToConvBridge(prev_features, next_channels)
    
    def create_dimension_adapter(self, input_dim: int, output_dim: int) -> nn.Module:
        """创建维度适配器"""
        if input_dim == output_dim:
            return nn.Identity()
        
        return LifeLinear(
            in_features=input_dim,
            out_features=output_dim,
            bias=True,
            life_init=1.5,
            death_threshold=0.15,
            life_decay=0.002,
            name="dimension_adapter"
        )
    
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
    
    def _get_output_features(self, layer: nn.Module) -> Optional[int]:
        """获取全连接层的输出特征数"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.out_features
        return None
    
    def _get_input_features(self, layer: nn.Module) -> Optional[int]:
        """获取全连接层的输入特征数"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.in_features
        return None

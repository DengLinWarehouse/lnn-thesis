# -*- coding: utf-8 -*-
"""
连接管理器

管理新层的插入和网络连接调整。

作者：DengLinWarehouse
版本：v1.0 - 连接管理模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
from ..adaptive_layers import AdaptiveLayer


class ConnectionManager:
    """连接管理器"""
    
    def __init__(self):
        """初始化连接管理器"""
        pass
    
    def create_new_layer(self, config: Dict[str, Any]) -> Optional[nn.Module]:
        """根据配置创建新层"""
        try:
            layer_type = config.get('layer_type', 'enhanced_linear')
            
            if layer_type in ['enhanced_linear', 'residual_linear', 'adaptive']:
                return AdaptiveLayer(
                    input_dim=config['input_dim'],
                    output_dim=config['output_dim'],
                    layer_type=layer_type,
                    activation=config.get('activation', 'adaptive'),
                    use_residual=config.get('use_residual', True),
                    use_attention=config.get('use_attention', False),
                    life_config=config.get('life_config')
                )
            else:
                print(f"不支持的层类型: {layer_type}")
                return None
                
        except Exception as e:
            print(f"创建新层失败: {e}")
            return None
    
    def execute_insertion_and_adjustment(
        self,
        network: LifeSequential,
        position: int,
        new_layer: nn.Module,
        prev_layer: nn.Module,
        next_layer: nn.Module
    ) -> bool:
        """执行插入和连接调整"""
        try:
            # 在指定位置插入新层
            network.layers.insert(position, new_layer)
            
            # 如果需要调整连接维度
            if not self._check_dimension_compatibility(prev_layer, new_layer, next_layer):
                # 尝试自动调整
                if not self._auto_adjust_connections(network, position, new_layer):
                    # 如果自动调整失败，移除插入的层
                    network.layers.pop(position)
                    return False
            
            print(f"成功在位置{position}插入新层")
            return True
            
        except Exception as e:
            print(f"插入执行失败: {e}")
            return False
    
    def _check_dimension_compatibility(
        self, 
        prev_layer: nn.Module, 
        new_layer: nn.Module, 
        next_layer: nn.Module
    ) -> bool:
        """检查维度兼容性"""
        prev_out = self._get_layer_output_dim(prev_layer)
        new_in = self._get_layer_input_dim(new_layer)
        new_out = self._get_layer_output_dim(new_layer)
        next_in = self._get_layer_input_dim(next_layer)
        
        if prev_out != new_in:
            print(f"前层输出维度({prev_out})与新层输入维度({new_in})不匹配")
            return False
        
        if new_out != next_in:
            print(f"新层输出维度({new_out})与后层输入维度({next_in})不匹配")
            return False
        
        return True
    
    def _auto_adjust_connections(
        self, 
        network: LifeSequential, 
        position: int, 
        new_layer: nn.Module
    ) -> bool:
        """自动调整连接"""
        # 简化实现：目前不支持自动调整
        # 在实际应用中，这里可以添加更复杂的维度调整逻辑
        print("自动连接调整功能尚未实现")
        return False
    
    def _get_layer_output_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输出维度"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.out_features
        elif isinstance(layer, (LifeConv2d, nn.Conv2d)):
            return layer.out_channels
        elif isinstance(layer, AdaptiveLayer):
            return layer.output_dim
        return None
    
    def _get_layer_input_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输入维度"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.in_features
        elif isinstance(layer, (LifeConv2d, nn.Conv2d)):
            return layer.in_channels
        elif isinstance(layer, AdaptiveLayer):
            return layer.input_dim
        return None

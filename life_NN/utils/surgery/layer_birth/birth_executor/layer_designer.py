# -*- coding: utf-8 -*-
"""
层设计器

设计新插入层的配置和结构。

作者：DengLinWarehouse
版本：v1.0 - 层设计模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d


class LayerDesigner:
    """层设计器"""
    
    def __init__(self):
        """初始化层设计器"""
        pass
    
    def design_new_layer(
        self,
        prev_layer: nn.Module,
        next_layer: nn.Module,
        reason: str,
        config: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict[str, Any]]:
        """设计新层配置"""
        # 获取维度信息
        input_dim = self._get_layer_output_dim(prev_layer)
        output_dim = self._get_layer_input_dim(next_layer)
        
        if input_dim is None or output_dim is None:
            return None
        
        # 根据插入原因选择层类型
        layer_type = "enhanced_linear"
        use_residual = True
        use_attention = False
        activation = "adaptive"
        
        if reason == "gradient_anomaly":
            layer_type = "residual_linear"
            use_residual = True
            activation = "gelu"
        elif reason == "capacity_saturation":
            use_attention = True
            activation = "adaptive"
        elif reason == "overfit_signal":
            layer_type = "enhanced_linear"
            use_residual = False
            activation = "relu"
        
        # 确定新层的维度
        if input_dim == output_dim:
            new_input_dim = input_dim
            new_output_dim = output_dim
        else:
            # 维度不匹配时，使用中间维度
            new_input_dim = input_dim
            new_output_dim = max(input_dim, output_dim)
        
        layer_config = {
            'input_dim': new_input_dim,
            'output_dim': new_output_dim,
            'layer_type': layer_type,
            'activation': activation,
            'use_residual': use_residual,
            'use_attention': use_attention,
            'life_config': {
                'life_init': 3.0,
                'life_min': 0.0,
                'life_max': 10.0,
                'life_decay': 0.0005,
                'death_threshold': 0.15,
                'kill_fraction_max': 0.05
            }
        }
        
        # 应用用户自定义配置
        if config:
            layer_config.update(config)
        
        return layer_config
    
    def _get_layer_output_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输出维度"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.out_features
        elif isinstance(layer, (LifeConv2d, nn.Conv2d)):
            return layer.out_channels
        return None
    
    def _get_layer_input_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输入维度"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.in_features
        elif isinstance(layer, (LifeConv2d, nn.Conv2d)):
            return layer.in_channels
        return None

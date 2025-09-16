# -*- coding: utf-8 -*-
"""
插入验证器

验证层级插入的条件和环境。

作者：DengLinWarehouse
版本：v1.0 - 插入验证模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential


class InsertionValidator:
    """插入验证器"""
    
    def __init__(self):
        """初始化插入验证器"""
        self.max_network_depth = 20
        self.min_insertion_position = 1
    
    def validate_insertion_conditions(self, network: LifeSequential, position: int) -> bool:
        """验证插入条件"""
        layers = network.layers
        n_layers = len(layers)
        
        # 检查位置合法性
        if position < self.min_insertion_position or position >= n_layers:
            print("插入位置不合法，不能在输入层前或输出层后插入")
            return False
        
        # 检查网络深度限制
        if n_layers >= self.max_network_depth:
            print(f"网络深度过大({n_layers})，无法继续插入层")
            return False
        
        # 检查相邻层的兼容性
        if not self._check_layer_compatibility(layers, position):
            return False
        
        return True
    
    def analyze_insertion_environment(
        self, 
        network: LifeSequential, 
        position: int
    ) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
        """分析插入环境"""
        layers = network.layers
        
        # 获取前一层和后一层
        prev_layer = layers[position - 1]
        next_layer = layers[position]
        
        # 确保至少有一个是生命层，便于连接
        prev_is_life = isinstance(prev_layer, (LifeLinear, LifeConv2d))
        next_is_life = isinstance(next_layer, (LifeLinear, LifeConv2d))
        
        if not (prev_is_life or next_is_life):
            print("插入位置的相邻层都不是生命层，无法建立有效连接")
            return None, None
        
        return prev_layer, next_layer
    
    def _check_layer_compatibility(self, layers: List[nn.Module], position: int) -> bool:
        """检查层兼容性"""
        prev_layer = layers[position - 1]
        next_layer = layers[position]
        
        # 检查维度兼容性
        prev_output_dim = self._get_layer_output_dim(prev_layer)
        next_input_dim = self._get_layer_input_dim(next_layer)
        
        if prev_output_dim is None or next_input_dim is None:
            print("无法确定相邻层的维度信息")
            return False
        
        if prev_output_dim != next_input_dim:
            print(f"相邻层维度不匹配: {prev_output_dim} -> {next_input_dim}")
            return False
        
        return True
    
    def _get_layer_output_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输出维度"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.out_features
        elif isinstance(layer, (LifeConv2d, nn.Conv2d)):
            return layer.out_channels
        elif isinstance(layer, (nn.ReLU, nn.GELU, nn.Tanh, nn.Sigmoid)):
            # 激活函数不改变维度，需要查看前一层
            return None
        else:
            return None
    
    def _get_layer_input_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输入维度"""
        if isinstance(layer, (LifeLinear, nn.Linear)):
            return layer.in_features
        elif isinstance(layer, (LifeConv2d, nn.Conv2d)):
            return layer.in_channels
        elif isinstance(layer, (nn.ReLU, nn.GELU, nn.Tanh, nn.Sigmoid)):
            # 激活函数不改变维度，需要查看后一层
            return None
        else:
            return None
    
    def validate_layer_config(self, config: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        验证层配置的有效性
        
        参数:
            config: 层配置字典
            
        返回:
            (是否有效, 错误信息列表)
        """
        errors = []
        
        required_keys = ['input_dim', 'output_dim', 'layer_type']
        for key in required_keys:
            if key not in config:
                errors.append(f"缺少必要配置项: {key}")
        
        # 检查维度有效性
        if 'input_dim' in config and config['input_dim'] <= 0:
            errors.append("input_dim必须大于0")
        
        if 'output_dim' in config and config['output_dim'] <= 0:
            errors.append("output_dim必须大于0")
        
        # 检查层类型有效性
        valid_layer_types = ['enhanced_linear', 'residual_linear', 'adaptive']
        if 'layer_type' in config and config['layer_type'] not in valid_layer_types:
            errors.append(f"不支持的层类型: {config['layer_type']}")
        
        return len(errors) == 0, errors
    
    def check_network_health(self, network: LifeSequential) -> Dict[str, Any]:
        """
        检查网络健康状态
        
        参数:
            network: 目标网络
            
        返回:
            健康状态报告
        """
        health_report = {
            'total_layers': len(network.layers),
            'life_layers': 0,
            'dead_layers': 0,
            'avg_life_value': 0.0,
            'min_life_value': float('inf'),
            'max_life_value': 0.0,
            'health_score': 0.0
        }
        
        life_values = []
        
        for layer in network.layers:
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                health_report['life_layers'] += 1
                
                if hasattr(layer, 'life') and layer.life is not None:
                    avg_life = torch.mean(layer.life).item()
                    life_values.append(avg_life)
                    
                    health_report['min_life_value'] = min(health_report['min_life_value'], avg_life)
                    health_report['max_life_value'] = max(health_report['max_life_value'], avg_life)
                    
                    # 检查是否有死亡的神经元
                    if hasattr(layer, 'alive_mask') and layer.alive_mask is not None:
                        if not torch.any(layer.alive_mask):
                            health_report['dead_layers'] += 1
        
        if life_values:
            health_report['avg_life_value'] = sum(life_values) / len(life_values)
            health_report['health_score'] = min(1.0, health_report['avg_life_value'] / 2.0)
        
        if health_report['min_life_value'] == float('inf'):
            health_report['min_life_value'] = 0.0
        
        return health_report

# -*- coding: utf-8 -*-
"""
层调整管理器

管理具体的层级调整操作。

作者：DengLinWarehouse
版本：v1.0 - 层调整管理模块
"""

from typing import Dict, List, Optional, Any, Tuple
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential


class LayerAdjustmentManager:
    """层调整管理器"""
    
    def __init__(self):
        """初始化层调整管理器"""
        self.insertion_count = 0
        self.deletion_count = 0
        
    def insert_layer(self, 
                    network: LifeSequential,
                    position: int,
                    layer_config: Dict[str, Any]) -> bool:
        """
        在指定位置插入新层
        
        参数:
            network: 目标网络
            position: 插入位置
            layer_config: 层配置
            
        返回:
            是否成功
        """
        try:
            # 创建新层
            new_layer = self._create_layer_from_config(layer_config)
            if new_layer is None:
                return False
            
            # 执行插入
            if hasattr(network, 'layers'):
                network.layers.insert(position, new_layer)
            else:
                # 对于 nn.Sequential，需要重建网络
                layers = list(network.children())
                layers.insert(position, new_layer)
                # 重建网络结构
                network._modules.clear()
                for i, layer in enumerate(layers):
                    network.add_module(str(i), layer)
            
            self.insertion_count += 1
            return True
            
        except Exception as e:
            print(f"层插入失败: {e}")
            return False
    
    def remove_layer(self, 
                    network: LifeSequential,
                    position: int) -> bool:
        """
        移除指定位置的层
        
        参数:
            network: 目标网络
            position: 移除位置
            
        返回:
            是否成功
        """
        try:
            if hasattr(network, 'layers'):
                if 0 <= position < len(network.layers):
                    removed_layer = network.layers.pop(position)
                    self.deletion_count += 1
                    return True
            else:
                layers = list(network.children())
                if 0 <= position < len(layers):
                    layers.pop(position)
                    # 重建网络结构
                    network._modules.clear()
                    for i, layer in enumerate(layers):
                        network.add_module(str(i), layer)
                    self.deletion_count += 1
                    return True
            
            return False
            
        except Exception as e:
            print(f"层移除失败: {e}")
            return False
    
    def _create_layer_from_config(self, config: Dict[str, Any]) -> Optional[nn.Module]:
        """根据配置创建层"""
        layer_type = config.get('layer_type', 'LifeLinear')
        
        try:
            if layer_type == 'LifeLinear':
                return self._create_life_linear(config)
            elif layer_type == 'LifeConv2d':
                return self._create_life_conv2d(config)
            elif layer_type == 'Adaptive':
                return self._create_adaptive_layer(config)
            else:
                print(f"未知的层类型: {layer_type}")
                return None
                
        except Exception as e:
            print(f"创建层失败: {e}")
            return None
    
    def _create_life_linear(self, config: Dict[str, Any]) -> LifeLinear:
        """创建LifeLinear层"""
        return LifeLinear(
            in_features=config.get('in_features', 128),
            out_features=config.get('out_features', 128),
            bias=config.get('bias', True),
            life_init=config.get('life_init', 2.5),
            death_threshold=config.get('death_threshold', 0.1),
            life_decay=config.get('life_decay', 0.001),
            name=config.get('name', 'inserted_life_linear')
        )
    
    def _create_life_conv2d(self, config: Dict[str, Any]) -> LifeConv2d:
        """创建LifeConv2d层"""
        return LifeConv2d(
            in_channels=config.get('in_channels', 64),
            out_channels=config.get('out_channels', 64),
            kernel_size=config.get('kernel_size', 3),
            stride=config.get('stride', 1),
            padding=config.get('padding', 1),
            bias=config.get('bias', True),
            life_init=config.get('life_init', 2.5),
            death_threshold=config.get('death_threshold', 0.1),
            life_decay=config.get('life_decay', 0.001),
            name=config.get('name', 'inserted_life_conv2d')
        )
    
    def _create_adaptive_layer(self, config: Dict[str, Any]) -> nn.Module:
        """创建自适应层"""
        # 简化的自适应层实现
        class AdaptiveInsertionLayer(nn.Module):
            def __init__(self, config):
                super().__init__()
                self.config = config
                
                # 根据配置创建基础层
                if config.get('base_type') == 'linear':
                    self.base_layer = nn.Linear(
                        config.get('in_features', 128),
                        config.get('out_features', 128)
                    )
                else:
                    self.base_layer = nn.Conv2d(
                        config.get('in_channels', 64),
                        config.get('out_channels', 64),
                        kernel_size=config.get('kernel_size', 3),
                        padding=config.get('padding', 1)
                    )
                
                # 添加激活函数
                activation = config.get('activation', 'relu')
                if activation == 'relu':
                    self.activation = nn.ReLU()
                elif activation == 'gelu':
                    self.activation = nn.GELU()
                else:
                    self.activation = nn.ReLU()
                
                # 可选的残差连接
                self.use_residual = config.get('use_residual', False)
                
            def forward(self, x):
                out = self.base_layer(x)
                out = self.activation(out)
                
                if self.use_residual and x.shape == out.shape:
                    out = out + x
                
                return out
        
        return AdaptiveInsertionLayer(config)
    
    def validate_insertion_position(self, 
                                   network: LifeSequential,
                                   position: int) -> Tuple[bool, str]:
        """
        验证插入位置的有效性
        
        参数:
            network: 目标网络
            position: 插入位置
            
        返回:
            (是否有效, 错误信息)
        """
        if hasattr(network, 'layers'):
            layers = network.layers
        else:
            layers = list(network.children())
        
        if position < 0 or position > len(layers):
            return False, f"插入位置{position}超出范围[0, {len(layers)}]"
        
        if position == 0:
            return False, "不能在网络开头插入层"
        
        if position == len(layers):
            return False, "不能在网络末尾插入层"
        
        return True, ""
    
    def get_adjustment_statistics(self) -> Dict[str, int]:
        """获取调整统计信息"""
        return {
            'total_insertions': self.insertion_count,
            'total_deletions': self.deletion_count,
            'net_layer_change': self.insertion_count - self.deletion_count
        }

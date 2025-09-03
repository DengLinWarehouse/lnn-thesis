"""
层级协调器核心模块

管理网络层级动态变化的核心功能：
- 结构检查点管理
- 网络完整性验证
- 基础协调逻辑

作者：DengLinWarehouse
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Any, Union
import torch
import torch.nn as nn
import torch.optim as optim
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
import copy


class StructuralCheckpoint:
    """结构检查点 - 支持网络结构变化的回滚"""
    
    def __init__(self, network: LifeSequential, optimizer: Optional[optim.Optimizer] = None):
        self.timestamp = torch.tensor(0.0)
        self.network_state = self._capture_network_state(network)
        self.optimizer_state = self._capture_optimizer_state(optimizer) if optimizer else None
        
    def _capture_network_state(self, network: LifeSequential) -> Dict[str, Any]:
        """捕获网络状态"""
        state = {
            'layer_count': len(network.layers),
            'layer_types': [type(layer).__name__ for layer in network.layers],
            'layer_states': [],
            'layer_configs': []
        }
        
        for i, layer in enumerate(network.layers):
            # 保存层的状态字典
            layer_state = copy.deepcopy(layer.state_dict())
            state['layer_states'].append(layer_state)
            
            # 保存层的配置信息
            layer_config = self._extract_layer_config(layer)
            state['layer_configs'].append(layer_config)
        
        return state
    
    def _extract_layer_config(self, layer: nn.Module) -> Dict[str, Any]:
        """提取层的配置信息"""
        config = {'type': type(layer).__name__}
        
        if isinstance(layer, LifeLinear):
            config.update({
                'in_features': layer.in_features,
                'out_features': layer.out_features,
                'bias': layer.bias is not None,
                'life_init': getattr(layer, 'life_init_default', 1.0),
                'life_min': layer.life_min,
                'life_max': layer.life_max,
                'life_decay': layer.life_decay,
                'death_threshold': layer.death_threshold,
                'kill_fraction_max': layer.kill_fraction_max
            })
        elif isinstance(layer, LifeConv2d):
            config.update({
                'in_channels': layer.in_channels,
                'out_channels': layer.out_channels,
                'kernel_size': layer.kernel_size,
                'stride': layer.stride,
                'padding': layer.padding,
                'bias': layer.bias is not None
            })
        elif isinstance(layer, (nn.ReLU, nn.GELU, nn.Tanh)):
            config['activation'] = type(layer).__name__
        
        return config
    
    def _capture_optimizer_state(self, optimizer: optim.Optimizer) -> Dict[str, Any]:
        """捕获优化器状态"""
        return {
            'type': type(optimizer).__name__,
            'state_dict': copy.deepcopy(optimizer.state_dict()),
            'param_groups': copy.deepcopy(optimizer.param_groups)
        }
    
    def restore_network(self, network: LifeSequential) -> bool:
        """恢复网络结构"""
        try:
            print("开始恢复网络结构...")
            
            # 清空现有层
            network.layers.clear()
            
            # 重建层
            for i, (layer_config, layer_state) in enumerate(zip(
                self.network_state['layer_configs'], 
                self.network_state['layer_states']
            )):
                layer = self._recreate_layer(layer_config)
                if layer is None:
                    print(f"无法重建第{i}层")
                    return False
                
                # 加载状态
                try:
                    layer.load_state_dict(layer_state)
                except Exception as e:
                    print(f"加载第{i}层状态失败: {e}")
                    return False
                
                network.layers.append(layer)
            
            print("网络结构恢复成功")
            return True
            
        except Exception as e:
            print(f"网络恢复失败: {e}")
            return False
    
    def _recreate_layer(self, config: Dict[str, Any]) -> Optional[nn.Module]:
        """根据配置重建层"""
        layer_type = config['type']
        
        try:
            if layer_type == 'LifeLinear':
                return LifeLinear(
                    in_features=config['in_features'],
                    out_features=config['out_features'],
                    bias=config['bias'],
                    life_init=config.get('life_init', 1.0),
                    life_min=config.get('life_min', 0.0),
                    life_max=config.get('life_max', 10.0),
                    life_decay=config.get('life_decay', 0.001),
                    death_threshold=config.get('death_threshold', 0.1),
                    kill_fraction_max=config.get('kill_fraction_max', 0.1)
                )
            elif layer_type == 'LifeConv2d':
                return LifeConv2d(
                    in_channels=config['in_channels'],
                    out_channels=config['out_channels'],
                    kernel_size=config['kernel_size'],
                    stride=config.get('stride', 1),
                    padding=config.get('padding', 0),
                    bias=config['bias']
                )
            elif layer_type == 'ReLU':
                return nn.ReLU()
            elif layer_type == 'GELU':
                return nn.GELU()
            elif layer_type == 'Tanh':
                return nn.Tanh()
            else:
                print(f"未知的层类型: {layer_type}")
                return None
                
        except Exception as e:
            print(f"重建层失败 ({layer_type}): {e}")
            return None
    
    def restore_optimizer(self, optimizer: optim.Optimizer) -> bool:
        """恢复优化器状态"""
        if self.optimizer_state is None:
            return False
        
        try:
            optimizer.load_state_dict(self.optimizer_state['state_dict'])
            print("优化器状态恢复成功")
            return True
            
        except Exception as e:
            print(f"优化器恢复失败: {e}")
            return False


class NetworkIntegrityValidator:
    """网络完整性验证器"""
    
    @staticmethod
    def validate_network_structure(network: LifeSequential) -> Tuple[bool, List[str]]:
        """验证网络结构的完整性"""
        issues = []
        layers = network.layers
        
        if len(layers) == 0:
            issues.append("网络没有任何层")
            return False, issues
        
        # 检查层间维度匹配
        for i in range(len(layers) - 1):
            current_layer = layers[i]
            next_layer = layers[i + 1]
            
            # 获取输出和输入维度
            current_out_dim = NetworkIntegrityValidator._get_output_dim(current_layer)
            next_in_dim = NetworkIntegrityValidator._get_input_dim(next_layer)
            
            # 跳过无法检查的层
            if current_out_dim is None or next_in_dim is None:
                continue
            
            # 检查维度匹配
            if current_out_dim != next_in_dim:
                issues.append(f"第{i}层输出维度({current_out_dim})与第{i+1}层输入维度({next_in_dim})不匹配")
        
        # 检查生命层的状态
        for i, layer in enumerate(layers):
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                layer_issues = NetworkIntegrityValidator._validate_life_layer(layer, i)
                issues.extend(layer_issues)
        
        # 检查网络连通性
        connectivity_issues = NetworkIntegrityValidator._check_connectivity(layers)
        issues.extend(connectivity_issues)
        
        return len(issues) == 0, issues
    
    @staticmethod
    def _get_output_dim(layer: nn.Module) -> Optional[int]:
        """获取层的输出维度"""
        if isinstance(layer, LifeLinear):
            return layer.out_features
        elif isinstance(layer, LifeConv2d):
            return layer.out_channels
        elif isinstance(layer, nn.Linear):
            return layer.out_features
        return None
    
    @staticmethod
    def _get_input_dim(layer: nn.Module) -> Optional[int]:
        """获取层的输入维度"""
        if isinstance(layer, LifeLinear):
            return layer.in_features
        elif isinstance(layer, LifeConv2d):
            return layer.in_channels
        elif isinstance(layer, nn.Linear):
            return layer.in_features
        return None
    
    @staticmethod
    def _validate_life_layer(layer: Union[LifeLinear, LifeConv2d], layer_idx: int) -> List[str]:
        """验证生命层的状态"""
        issues = []
        
        # 检查生命相关属性
        if not hasattr(layer, 'life') or layer.life is None:
            issues.append(f"第{layer_idx}层缺少生命属性")
        elif torch.any(layer.life < 0):
            issues.append(f"第{layer_idx}层存在负生命值")
        
        if not hasattr(layer, 'alive_mask') or layer.alive_mask is None:
            issues.append(f"第{layer_idx}层缺少存活掩码")
        elif not torch.any(layer.alive_mask):
            issues.append(f"第{layer_idx}层所有神经元都已死亡")
        
        # 检查维度一致性
        if hasattr(layer, 'life') and hasattr(layer, 'alive_mask'):
            if layer.life.shape != layer.alive_mask.shape:
                issues.append(f"第{layer_idx}层生命值与存活掩码维度不匹配")
        
        return issues
    
    @staticmethod
    def _check_connectivity(layers: List[nn.Module]) -> List[str]:
        """检查网络连通性"""
        issues = []
        
        # 简化的连通性检查：确保至少有一条从输入到输出的路径
        life_layers = [i for i, layer in enumerate(layers) if isinstance(layer, (LifeLinear, LifeConv2d))]
        
        if len(life_layers) == 0:
            issues.append("网络中没有生命层")
        elif len(life_layers) == 1:
            # 只有一个生命层，检查是否完全死亡
            layer = layers[life_layers[0]]
            if hasattr(layer, 'alive_mask') and not torch.any(layer.alive_mask):
                issues.append("唯一的生命层已完全死亡，网络失去功能")
        
        return issues

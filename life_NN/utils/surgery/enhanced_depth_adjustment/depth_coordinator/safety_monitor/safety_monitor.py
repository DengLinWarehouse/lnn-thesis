# -*- coding: utf-8 -*-
"""
安全监控器

监控网络调整的安全性。

作者：DengLinWarehouse
版本：v1.0 - 安全监控模块
"""

from typing import Dict, List, Optional, Any
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential

from .warning_manager import WarningManager


class SafetyMonitor:
    """安全监控器"""
    
    def __init__(self):
        """初始化安全监控器"""
        self.warning_manager = WarningManager()
        self.safety_thresholds = {
            'max_network_depth': 12,         # 降低最大深度限制，强制触发删除
            'min_network_depth': 2,
            'max_layer_size': 10000,
            'min_alive_ratio': 0.1,
            'max_adjustment_frequency': 0.1  # 每10步最多1次调整
        }
        
    def perform_safety_check(self, 
                           network: LifeSequential,
                           adjustment_result: Dict[str, Any],
                           current_step: int,
                           last_adjustment_step: int) -> Dict[str, Any]:
        """
        执行安全检查
        
        参数:
            network: 目标网络
            adjustment_result: 调整结果
            current_step: 当前步数
            last_adjustment_step: 上次调整步数
            
        返回:
            安全检查结果
        """
        safety_result = {
            'passed': True,
            'warnings': [],
            'critical_issues': [],
            'recommendations': []
        }
        
        # 1. 网络深度检查
        depth_check = self._check_network_depth(network)
        if not depth_check['passed']:
            safety_result['passed'] = False
            safety_result['critical_issues'].extend(depth_check['issues'])
        safety_result['warnings'].extend(depth_check['warnings'])
        
        # 2. 层大小检查
        size_check = self._check_layer_sizes(network)
        safety_result['warnings'].extend(size_check['warnings'])
        
        # 3. 神经元存活率检查
        alive_check = self._check_neuron_survival_rate(network)
        if not alive_check['passed']:
            safety_result['warnings'].extend(alive_check['warnings'])
        
        # 4. 调整频率检查
        frequency_check = self._check_adjustment_frequency(current_step, last_adjustment_step)
        if not frequency_check['passed']:
            safety_result['warnings'].extend(frequency_check['warnings'])
        
        # 5. 网络连接性检查
        connectivity_check = self._check_network_connectivity(network)
        if not connectivity_check['passed']:
            safety_result['passed'] = False
            safety_result['critical_issues'].extend(connectivity_check['issues'])
        
        # 6. 生成建议
        safety_result['recommendations'] = self._generate_safety_recommendations(
            network, adjustment_result, safety_result
        )
        
        return safety_result
    
    def _check_network_depth(self, network: LifeSequential) -> Dict[str, Any]:
        """检查网络深度"""
        result = {
            'passed': True,
            'warnings': [],
            'issues': []
        }
        
        if hasattr(network, 'layers'):
            depth = len(network.layers)
        else:
            depth = len(list(network.children()))
        
        if depth > self.safety_thresholds['max_network_depth']:
            result['passed'] = False
            result['issues'].append(f"网络深度过大: {depth} > {self.safety_thresholds['max_network_depth']}")
        elif depth < self.safety_thresholds['min_network_depth']:
            result['passed'] = False
            result['issues'].append(f"网络深度过小: {depth} < {self.safety_thresholds['min_network_depth']}")
        elif depth > self.safety_thresholds['max_network_depth'] * 0.8:
            result['warnings'].append(f"网络深度接近上限: {depth}")
        
        return result
    
    def _check_layer_sizes(self, network: LifeSequential) -> Dict[str, Any]:
        """检查层大小"""
        result = {
            'warnings': []
        }
        
        if hasattr(network, 'layers'):
            layers = network.layers
        else:
            layers = list(network.children())
        
        for i, layer in enumerate(layers):
            if isinstance(layer, (LifeLinear, nn.Linear)):
                size = layer.in_features * layer.out_features
                if size > self.safety_thresholds['max_layer_size']:
                    result['warnings'].append(f"第{i}层参数过多: {size}")
            elif isinstance(layer, (LifeConv2d, nn.Conv2d)):
                size = (layer.in_channels * layer.out_channels * 
                       layer.kernel_size[0] * layer.kernel_size[1])
                if size > self.safety_thresholds['max_layer_size']:
                    result['warnings'].append(f"第{i}层参数过多: {size}")
        
        return result
    
    def _check_neuron_survival_rate(self, network: LifeSequential) -> Dict[str, Any]:
        """检查神经元存活率"""
        result = {
            'passed': True,
            'warnings': []
        }
        
        total_neurons = 0
        alive_neurons = 0
        
        if hasattr(network, 'layers'):
            layers = network.layers
        else:
            layers = list(network.children())
        
        for layer in layers:
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                if hasattr(layer, 'alive_mask') and layer.alive_mask is not None:
                    total_neurons += layer.alive_mask.numel()
                    alive_neurons += layer.alive_mask.sum().item()
        
        if total_neurons > 0:
            survival_rate = alive_neurons / total_neurons
            if survival_rate < self.safety_thresholds['min_alive_ratio']:
                result['passed'] = False
                result['warnings'].append(f"神经元存活率过低: {survival_rate:.3f}")
            elif survival_rate < self.safety_thresholds['min_alive_ratio'] * 2:
                result['warnings'].append(f"神经元存活率较低: {survival_rate:.3f}")
        
        return result
    
    def _check_adjustment_frequency(self, current_step: int, last_adjustment_step: int) -> Dict[str, Any]:
        """检查调整频率"""
        result = {
            'passed': True,
            'warnings': []
        }
        
        if last_adjustment_step >= 0:
            steps_since_last = current_step - last_adjustment_step
            min_interval = int(1 / self.safety_thresholds['max_adjustment_frequency'])
            
            if steps_since_last < min_interval:
                result['passed'] = False
                result['warnings'].append(f"调整过于频繁，距离上次调整仅{steps_since_last}步")
        
        return result
    
    def _check_network_connectivity(self, network: LifeSequential) -> Dict[str, Any]:
        """检查网络连接性"""
        result = {
            'passed': True,
            'issues': []
        }
        
        try:
            if hasattr(network, 'layers'):
                layers = network.layers
            else:
                layers = list(network.children())
            
            # 检查相邻层的维度匹配
            for i in range(len(layers) - 1):
                current_layer = layers[i]
                next_layer = layers[i + 1]
                
                # 跳过激活函数等非参数层
                if not hasattr(current_layer, 'weight') or not hasattr(next_layer, 'weight'):
                    continue
                
                # 检查维度匹配
                if isinstance(current_layer, (LifeLinear, nn.Linear)) and isinstance(next_layer, (LifeLinear, nn.Linear)):
                    if current_layer.out_features != next_layer.in_features:
                        result['passed'] = False
                        result['issues'].append(f"第{i}层和第{i+1}层维度不匹配")
                elif isinstance(current_layer, (LifeConv2d, nn.Conv2d)) and isinstance(next_layer, (LifeConv2d, nn.Conv2d)):
                    if current_layer.out_channels != next_layer.in_channels:
                        result['passed'] = False
                        result['issues'].append(f"第{i}层和第{i+1}层通道数不匹配")
        
        except Exception as e:
            result['passed'] = False
            result['issues'].append(f"连接性检查出错: {str(e)}")
        
        return result
    
    def _generate_safety_recommendations(self, 
                                       network: LifeSequential,
                                       adjustment_result: Dict[str, Any],
                                       safety_result: Dict[str, Any]) -> List[str]:
        """生成安全建议"""
        recommendations = []
        
        if safety_result['critical_issues']:
            recommendations.append("存在严重安全问题，建议暂停自动调整")
        
        if len(safety_result['warnings']) > 3:
            recommendations.append("警告过多，建议检查网络配置")
        
        if 'network_changed' in adjustment_result and adjustment_result['network_changed']:
            recommendations.append("网络结构已改变，建议进行验证测试")
        
        if not recommendations:
            recommendations.append("安全检查通过，可以继续训练")
        
        return recommendations
    
    def update_safety_thresholds(self, new_thresholds: Dict[str, Any]):
        """更新安全阈值"""
        self.safety_thresholds.update(new_thresholds)
        print(f"安全阈值已更新: {new_thresholds}")
    
    def get_safety_status(self) -> Dict[str, Any]:
        """获取安全状态"""
        return {
            'thresholds': self.safety_thresholds.copy(),
            'warning_stats': self.warning_manager.get_warning_statistics()
        }

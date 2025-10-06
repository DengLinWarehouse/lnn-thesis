"""
手术服务接口定义

定义神经网络手术操作的统一接口，包括神经元剪枝、再生、层级调整等。
解决surgery模块的复杂依赖问题。

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
import torch.nn as nn


class ISurgeryService(ABC):
    """手术服务统一接口"""
    
    @abstractmethod
    def perform_neuron_surgery(self, model: nn.Module, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行神经元手术操作
        
        Args:
            model: 神经网络模型
            config: 手术配置
            
        Returns:
            Dict[str, Any]: 手术结果统计
        """
        pass
    
    @abstractmethod
    def perform_layer_surgery(self, model: nn.Module, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行层级手术操作
        
        Args:
            model: 神经网络模型
            config: 手术配置
            
        Returns:
            Dict[str, Any]: 手术结果统计
        """
        pass
    
    @abstractmethod
    def analyze_network_health(self, model: nn.Module) -> Dict[str, Any]:
        """
        分析网络健康状况
        
        Args:
            model: 神经网络模型
            
        Returns:
            Dict[str, Any]: 网络健康报告
        """
        pass
    
    @abstractmethod
    def get_surgery_recommendations(self, model: nn.Module, metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        获取手术建议
        
        Args:
            model: 神经网络模型
            metrics: 性能指标
            
        Returns:
            List[Dict[str, Any]]: 手术建议列表
        """
        pass


class INeuronSurgery(ABC):
    """神经元手术接口"""
    
    @abstractmethod
    def prune_neurons(self, layer: nn.Module, indices: List[int]) -> nn.Module:
        """剪枝指定神经元"""
        pass
    
    @abstractmethod
    def add_neurons(self, layer: nn.Module, count: int) -> nn.Module:
        """添加新神经元"""
        pass


class ILayerSurgery(ABC):
    """层级手术接口"""
    
    @abstractmethod
    def insert_layer(self, model: nn.Module, position: int, layer: nn.Module) -> nn.Module:
        """插入新层"""
        pass
    
    @abstractmethod
    def remove_layer(self, model: nn.Module, position: int) -> nn.Module:
        """移除指定层"""
        pass


class ICoordinator(ABC):
    """协调器统一接口"""
    
    @abstractmethod
    def can_handle(self, context: 'CoordinationContext') -> bool:
        """判断是否能处理指定上下文"""
        pass
    
    @abstractmethod
    def coordinate(self, context: 'CoordinationContext') -> Dict[str, Any]:
        """执行协调操作"""
        pass
    
    @abstractmethod
    def get_coordinator_name(self) -> str:
        """获取协调器名称"""
        pass

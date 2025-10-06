"""
模型服务接口定义

定义模型相关服务的统一接口，包括模型构建、生命机制管理等。
实现模型层的纯粹化设计。

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional, Tuple
import torch.nn as nn


class IModelService(ABC):
    """模型服务统一接口"""
    
    @abstractmethod
    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """
        构建模型
        
        Args:
            config: 模型配置
            
        Returns:
            nn.Module: 构建的模型
        """
        pass
    
    @abstractmethod
    def get_model_info(self, model: nn.Module) -> Dict[str, Any]:
        """
        获取模型信息
        
        Args:
            model: 神经网络模型
            
        Returns:
            Dict[str, Any]: 模型信息
        """
        pass
    
    @abstractmethod
    def validate_model_config(self, config: Dict[str, Any]) -> bool:
        """
        验证模型配置
        
        Args:
            config: 模型配置
            
        Returns:
            bool: 验证结果
        """
        pass


class ILifeLayer(ABC):
    """生命层接口"""
    
    @abstractmethod
    def get_life_stats(self) -> Dict[str, Any]:
        """获取生命统计信息"""
        pass
    
    @abstractmethod
    def step_life(self) -> None:
        """执行生命步骤更新"""
        pass
    
    @abstractmethod
    def compact_out(self) -> Tuple[List[int], int]:
        """压缩输出神经元"""
        pass
    
    @abstractmethod
    def grow_out(self, count: int) -> int:
        """增长输出神经元"""
        pass


class IImportanceEvaluator(ABC):
    """重要性评估器接口"""
    
    @abstractmethod
    def compute_importance(self, layer: nn.Module, input_data: Any) -> Dict[str, Any]:
        """计算重要性"""
        pass
    
    @abstractmethod
    def update_importance_weights(self, weights: Dict[str, float]) -> None:
        """更新重要性权重"""
        pass
    
    @abstractmethod
    def get_importance_statistics(self) -> Dict[str, Any]:
        """获取重要性统计"""
        pass


class IModelFactory(ABC):
    """模型工厂接口"""
    
    @abstractmethod
    def create_backbone(self, backbone_type: str, config: Dict[str, Any]) -> nn.Module:
        """创建主干网络"""
        pass
    
    @abstractmethod
    def create_head(self, head_type: str, config: Dict[str, Any]) -> nn.Module:
        """创建分类头"""
        pass
    
    @abstractmethod
    def create_life_layer(self, layer_type: str, config: Dict[str, Any]) -> ILifeLayer:
        """创建生命层"""
        pass

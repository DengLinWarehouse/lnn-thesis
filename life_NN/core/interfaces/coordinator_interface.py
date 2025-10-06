# life_NN/core/interfaces/coordinator_interface.py
"""
协调器接口定义

定义了协调器的标准接口，用于统一管理不同类型的协调器。

作者: DengLinWarehouse
版本: 1.0 - 架构重构版
日期: 2025年9月22日
"""

from abc import ABC, abstractmethod
from typing import Dict, Any
from enum import Enum


class CoordinationType(Enum):
    """
    协调器类型枚举
    
    定义了不同类型的协调器，用于分类管理。
    """
    EVOLUTION = "evolution"         # 进化协调器
    OPTIMIZATION = "optimization"   # 优化协调器
    MONITORING = "monitoring"       # 监控协调器
    GENERAL = "general"            # 通用协调器
    DEPTH_WIDTH = "depth_width"     # 深度宽度协调
    LAYER_DYNAMICS = "layer_dynamics"  # 层级动态协调
    SURGERY = "surgery"             # 手术协调
    TRAINING = "training"           # 训练协调


class ICoordinator(ABC):
    """
    协调器接口
    
    定义了所有协调器必须实现的标准接口。
    """
    
    @abstractmethod
    def get_type(self) -> CoordinationType:
        """
        获取协调器类型
        
        Returns:
            协调器类型
        """
        pass
    
    @abstractmethod
    def coordinate(self, context: 'CoordinationContext') -> Dict[str, Any]:
        """
        执行协调逻辑
        
        Args:
            context: 协调上下文，包含协调所需的所有信息
            
        Returns:
            协调结果字典
        """
        pass
    
    @abstractmethod
    def register_service(self, service_name: str, service_instance: Any):
        """
        注册服务
        
        Args:
            service_name: 服务名称
            service_instance: 服务实例
        """
        pass

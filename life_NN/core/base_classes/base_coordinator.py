"""
基础协调器类

提供所有协调器的通用基础功能，解决协调器功能重叠问题。

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from abc import ABC, abstractmethod
from typing import Dict, Any, List
from ..interfaces.surgery_interface import ICoordinator
from .coordination_context import CoordinationContext, CoordinationResult, CoordinationPriority
from .base_service import BaseService


class BaseCoordinator(BaseService, ICoordinator):
    """基础协调器类"""
    
    def __init__(self, coordinator_name: str, config: Dict[str, Any] = None):
        """
        初始化基础协调器
        
        Args:
            coordinator_name: 协调器名称
            config: 协调器配置
        """
        super().__init__(f"Coordinator.{coordinator_name}", config)
        self.coordinator_name = coordinator_name
        self.coordination_count = 0
        self.success_count = 0
        self.failure_count = 0
    
    def can_handle(self, context: CoordinationContext) -> bool:
        """
        判断是否能处理指定上下文（子类必须实现）
        
        Args:
            context: 协调上下文
            
        Returns:
            bool: 是否能处理
        """
        return self._can_handle_context(context)
    
    @abstractmethod
    def _can_handle_context(self, context: CoordinationContext) -> bool:
        """子类实现的具体判断逻辑"""
        pass
    
    def coordinate(self, context: CoordinationContext) -> Dict[str, Any]:
        """
        执行协调操作
        
        Args:
            context: 协调上下文
            
        Returns:
            Dict[str, Any]: 协调结果
        """
        if not self.can_handle(context):
            return self._create_skip_result("协调器无法处理此上下文")
        
        self.coordination_count += 1
        self.log_operation(f"开始协调", {"coordination_count": self.coordination_count})
        
        try:
            result = self._do_coordinate(context)
            
            if result.get('success', False):
                self.success_count += 1
                self.logger.info(f"✅ {self.coordinator_name} 协调成功")
            else:
                self.failure_count += 1
                self.logger.warning(f"⚠️ {self.coordinator_name} 协调失败: {result.get('message', '未知错误')}")
            
            # 添加到上下文历史
            context.add_to_history(self.coordinator_name, "coordinate", result)
            
            return result
            
        except Exception as e:
            self.failure_count += 1
            error_result = self._create_error_result(str(e))
            self.handle_error(e, "协调执行")
            context.add_to_history(self.coordinator_name, "coordinate", error_result)
            return error_result
    
    @abstractmethod
    def _do_coordinate(self, context: CoordinationContext) -> Dict[str, Any]:
        """子类实现的具体协调逻辑"""
        pass
    
    def get_coordinator_name(self) -> str:
        """获取协调器名称"""
        return self.coordinator_name
    
    def get_coordination_stats(self) -> Dict[str, Any]:
        """获取协调统计信息"""
        total = self.coordination_count
        success_rate = (self.success_count / total * 100) if total > 0 else 0
        
        return {
            'coordinator_name': self.coordinator_name,
            'total_coordinations': total,
            'successful_coordinations': self.success_count,
            'failed_coordinations': self.failure_count,
            'success_rate': round(success_rate, 2)
        }
    
    def _create_success_result(self, message: str, data: Dict[str, Any] = None) -> Dict[str, Any]:
        """创建成功结果"""
        return {
            'success': True,
            'message': message,
            'coordinator': self.coordinator_name,
            'data': data or {}
        }
    
    def _create_error_result(self, message: str, data: Dict[str, Any] = None) -> Dict[str, Any]:
        """创建错误结果"""
        return {
            'success': False,
            'message': message,
            'coordinator': self.coordinator_name,
            'data': data or {}
        }
    
    def _create_skip_result(self, reason: str) -> Dict[str, Any]:
        """创建跳过结果"""
        return {
            'success': True,
            'message': f"跳过协调: {reason}",
            'coordinator': self.coordinator_name,
            'skipped': True,
            'data': {}
        }
    
    def reset_stats(self) -> None:
        """重置统计信息"""
        self.coordination_count = 0
        self.success_count = 0
        self.failure_count = 0
        self.logger.info(f"🔄 {self.coordinator_name} 统计信息已重置")
    
    def __repr__(self) -> str:
        return (f"{self.__class__.__name__}(name='{self.coordinator_name}', "
                f"coordinations={self.coordination_count}, "
                f"success_rate={self.get_coordination_stats()['success_rate']}%)")

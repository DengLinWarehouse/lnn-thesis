# life_NN/services/coordinator_service.py
"""
统一协调器服务实现

整合所有协调器功能，解决Manager/Controller/Coordinator类重叠问题，提供：
1. 统一的协调器注册和管理
2. 不同类型协调器的统一接口
3. 协调器间的通信和协作
4. 协调器生命周期管理
5. 协调器性能监控和优化

作者: DengLinWarehouse
版本: 1.0 - 架构重构版
日期: 2025年9月22日
"""

from typing import Dict, Any, List, Optional, Type, Union
import logging
from enum import Enum
import time
from abc import ABC, abstractmethod

import torch
import torch.nn as nn

from life_NN.core.interfaces.coordinator_interface import ICoordinator, CoordinationType
from life_NN.core.base_classes.base_service import BaseService
from life_NN.core.base_classes.coordination_context import CoordinationContext


class CoordinatorPriority(Enum):
    """
    协调器优先级枚举
    
    定义了不同协调器的执行优先级。
    """
    CRITICAL = 1    # 关键协调器（如安全机制）
    HIGH = 2        # 高优先级（如性能监控）
    NORMAL = 3      # 普通优先级（如一般优化）
    LOW = 4         # 低优先级（如统计收集）


class CoordinatorStatus(Enum):
    """
    协调器状态枚举
    """
    INACTIVE = "inactive"       # 未激活
    ACTIVE = "active"           # 活跃状态
    PAUSED = "paused"           # 暂停状态
    ERROR = "error"             # 错误状态
    DISABLED = "disabled"       # 禁用状态


class CoordinatorRegistry:
    """
    协调器注册表
    
    管理所有协调器的注册、查找和生命周期。
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self._coordinators: Dict[str, Dict[str, Any]] = {}
        self._type_mapping: Dict[CoordinationType, List[str]] = {
            CoordinationType.EVOLUTION: [],
            CoordinationType.OPTIMIZATION: [],
            CoordinationType.MONITORING: [],
            CoordinationType.GENERAL: []
        }
    
    def register_coordinator(self, 
                           name: str, 
                           coordinator: ICoordinator,
                           priority: CoordinatorPriority = CoordinatorPriority.NORMAL,
                           auto_activate: bool = True) -> bool:
        """
        注册协调器
        
        Args:
            name: 协调器名称
            coordinator: 协调器实例
            priority: 优先级
            auto_activate: 是否自动激活
            
        Returns:
            注册是否成功
        """
        try:
            if name in self._coordinators:
                self.logger.warning(f"⚠️ 协调器 '{name}' 已存在，将被覆盖")
            
            # 注册协调器
            coordinator_info = {
                'instance': coordinator,
                'type': coordinator.get_type(),
                'priority': priority,
                'status': CoordinatorStatus.ACTIVE if auto_activate else CoordinatorStatus.INACTIVE,
                'register_time': time.time(),
                'execution_count': 0,
                'total_execution_time': 0.0,
                'last_execution_time': None,
                'error_count': 0
            }
            
            self._coordinators[name] = coordinator_info
            
            # 更新类型映射
            coord_type = coordinator.get_type()
            if name not in self._type_mapping[coord_type]:
                self._type_mapping[coord_type].append(name)
            
            self.logger.info(f"✅ 协调器 '{name}' 注册成功 - 类型: {coord_type.value}, 优先级: {priority.name}")
            return True
        
        except Exception as e:
            self.logger.error(f"❌ 协调器 '{name}' 注册失败: {e}")
            return False
    
    def unregister_coordinator(self, name: str) -> bool:
        """
        注销协调器
        
        Args:
            name: 协调器名称
            
        Returns:
            注销是否成功
        """
        try:
            if name not in self._coordinators:
                self.logger.warning(f"⚠️ 协调器 '{name}' 不存在")
                return False
            
            # 获取协调器信息
            coord_info = self._coordinators[name]
            coord_type = coord_info['type']
            
            # 从类型映射中移除
            if name in self._type_mapping[coord_type]:
                self._type_mapping[coord_type].remove(name)
            
            # 移除协调器
            del self._coordinators[name]
            
            self.logger.info(f"🗑️ 协调器 '{name}' 已注销")
            return True
        
        except Exception as e:
            self.logger.error(f"❌ 协调器 '{name}' 注销失败: {e}")
            return False
    
    def get_coordinator(self, name: str) -> Optional[ICoordinator]:
        """获取协调器实例"""
        coord_info = self._coordinators.get(name)
        return coord_info['instance'] if coord_info else None
    
    def get_coordinators_by_type(self, coord_type: CoordinationType) -> List[str]:
        """根据类型获取协调器名称列表"""
        return self._type_mapping.get(coord_type, []).copy()
    
    def get_active_coordinators(self) -> List[str]:
        """获取所有活跃的协调器"""
        return [
            name for name, info in self._coordinators.items()
            if info['status'] == CoordinatorStatus.ACTIVE
        ]
    
    def set_coordinator_status(self, name: str, status: CoordinatorStatus) -> bool:
        """设置协调器状态"""
        if name in self._coordinators:
            self._coordinators[name]['status'] = status
            self.logger.info(f"🔄 协调器 '{name}' 状态更新为: {status.value}")
            return True
        return False
    
    def get_coordinator_info(self, name: str) -> Optional[Dict[str, Any]]:
        """获取协调器详细信息"""
        coord_info = self._coordinators.get(name)
        if coord_info:
            # 返回副本，避免外部修改
            return {
                'name': name,
                'type': coord_info['type'].value,
                'priority': coord_info['priority'].name,
                'status': coord_info['status'].value,
                'execution_count': coord_info['execution_count'],
                'total_execution_time': coord_info['total_execution_time'],
                'average_execution_time': (
                    coord_info['total_execution_time'] / coord_info['execution_count']
                    if coord_info['execution_count'] > 0 else 0.0
                ),
                'error_count': coord_info['error_count'],
                'last_execution_time': coord_info['last_execution_time']
            }
        return None
    
    def get_all_coordinators_info(self) -> List[Dict[str, Any]]:
        """获取所有协调器信息"""
        return [self.get_coordinator_info(name) for name in self._coordinators.keys()]


class CoordinatorExecutor:
    """
    协调器执行器
    
    负责协调器的执行、监控和错误处理。
    """
    
    def __init__(self, registry: CoordinatorRegistry):
        self.registry = registry
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def execute_coordinator(self, name: str, context: CoordinationContext) -> Dict[str, Any]:
        """
        执行单个协调器
        
        Args:
            name: 协调器名称
            context: 协调上下文
            
        Returns:
            执行结果
        """
        coord_info = self.registry._coordinators.get(name)
        if not coord_info:
            return {'success': False, 'error': f"协调器 '{name}' 不存在"}
        
        if coord_info['status'] != CoordinatorStatus.ACTIVE:
            return {'success': False, 'error': f"协调器 '{name}' 未激活"}
        
        try:
            # 记录开始时间
            start_time = time.time()
            
            # 执行协调器
            coordinator = coord_info['instance']
            result = coordinator.coordinate(context)
            
            # 记录执行时间
            execution_time = time.time() - start_time
            
            # 更新统计信息
            coord_info['execution_count'] += 1
            coord_info['total_execution_time'] += execution_time
            coord_info['last_execution_time'] = time.time()
            
            self.logger.debug(f"✅ 协调器 '{name}' 执行完成 - 耗时: {execution_time:.4f}s")
            
            return {
                'success': True,
                'result': result,
                'execution_time': execution_time,
                'coordinator_name': name
            }
        
        except Exception as e:
            # 记录错误
            coord_info['error_count'] += 1
            coord_info['status'] = CoordinatorStatus.ERROR
            
            self.logger.error(f"❌ 协调器 '{name}' 执行失败: {e}")
            
            return {
                'success': False,
                'error': str(e),
                'coordinator_name': name
            }
    
    def execute_coordinators_by_type(self, coord_type: CoordinationType, 
                                   context: CoordinationContext) -> List[Dict[str, Any]]:
        """
        按类型执行协调器
        
        Args:
            coord_type: 协调器类型
            context: 协调上下文
            
        Returns:
            执行结果列表
        """
        coordinator_names = self.registry.get_coordinators_by_type(coord_type)
        active_coordinators = [
            name for name in coordinator_names
            if self.registry._coordinators[name]['status'] == CoordinatorStatus.ACTIVE
        ]
        
        if not active_coordinators:
            self.logger.info(f"📭 没有活跃的 {coord_type.value} 类型协调器")
            return []
        
        # 按优先级排序
        sorted_coordinators = sorted(
            active_coordinators,
            key=lambda name: self.registry._coordinators[name]['priority'].value
        )
        
        results = []
        for name in sorted_coordinators:
            result = self.execute_coordinator(name, context)
            results.append(result)
            
            # 如果发生错误且是关键协调器，可能需要停止执行
            if not result['success']:
                coord_info = self.registry._coordinators[name]
                if coord_info['priority'] == CoordinatorPriority.CRITICAL:
                    self.logger.error(f"💥 关键协调器 '{name}' 执行失败，停止后续执行")
                    break
        
        return results
    
    def execute_all_active_coordinators(self, context: CoordinationContext) -> Dict[str, List[Dict[str, Any]]]:
        """
        执行所有活跃的协调器
        
        Args:
            context: 协调上下文
            
        Returns:
            按类型分组的执行结果
        """
        all_results = {}
        
        # 按类型顺序执行
        execution_order = [
            CoordinationType.MONITORING,    # 先执行监控
            CoordinationType.EVOLUTION,     # 然后进化
            CoordinationType.OPTIMIZATION,  # 再优化
            CoordinationType.GENERAL        # 最后通用
        ]
        
        for coord_type in execution_order:
            results = self.execute_coordinators_by_type(coord_type, context)
            all_results[coord_type.value] = results
        
        return all_results


class UnifiedCoordinatorService(BaseService):
    """
    统一协调器服务
    
    整合所有协调器功能，解决Manager/Controller/Coordinator类重叠问题。
    提供统一的协调器管理和执行接口。
    """
    
    def __init__(self):
        """
        初始化统一协调器服务
        """
        super().__init__(service_name="LNN.UnifiedCoordinator")
        
        # 初始化组件
        self.registry = CoordinatorRegistry()
        self.executor = CoordinatorExecutor(self.registry)
        
        # 内置协调器
        self._builtin_coordinators = {}
        
        self.logger.info("👑 统一协调器服务初始化完成")
    
    def _do_initialize(self, *args, **kwargs):
        """
        具体的初始化逻辑
        """
        self.logger.info("📋 统一协调器服务配置完成")
        
        # 注册内置协调器
        self._register_builtin_coordinators()
        
        # 显示注册的协调器统计
        total_coordinators = len(self.registry._coordinators)
        active_coordinators = len(self.registry.get_active_coordinators())
        
        self.logger.info(f"🎯 协调器统计 - 总数: {total_coordinators}, 活跃: {active_coordinators}")
    
    def register_coordinator(self, 
                           name: str, 
                           coordinator: ICoordinator,
                           priority: CoordinatorPriority = CoordinatorPriority.NORMAL,
                           auto_activate: bool = True) -> bool:
        """
        注册协调器
        
        Args:
            name: 协调器名称
            coordinator: 协调器实例
            priority: 优先级
            auto_activate: 是否自动激活
            
        Returns:
            注册是否成功
        """
        return self.registry.register_coordinator(name, coordinator, priority, auto_activate)
    
    def unregister_coordinator(self, name: str) -> bool:
        """
        注销协调器
        
        Args:
            name: 协调器名称
            
        Returns:
            注销是否成功
        """
        return self.registry.unregister_coordinator(name)
    
    def execute_coordination(self, context: CoordinationContext) -> Dict[str, Any]:
        """
        执行协调过程
        
        Args:
            context: 协调上下文
            
        Returns:
            协调执行结果
        """
        self.logger.info(f"🎭 开始协调执行 - 类型: {context.coordination_type.value}")
        
        start_time = time.time()
        
        try:
            # 根据上下文类型执行相应的协调器
            if context.coordination_type == CoordinationType.EVOLUTION:
                results = self.executor.execute_coordinators_by_type(
                    CoordinationType.EVOLUTION, context
                )
            elif context.coordination_type == CoordinationType.OPTIMIZATION:
                results = self.executor.execute_coordinators_by_type(
                    CoordinationType.OPTIMIZATION, context
                )
            elif context.coordination_type == CoordinationType.MONITORING:
                results = self.executor.execute_coordinators_by_type(
                    CoordinationType.MONITORING, context
                )
            else:
                # 执行所有相关协调器
                results = self.executor.execute_all_active_coordinators(context)
            
            execution_time = time.time() - start_time
            
            # 统计执行结果
            success_count = sum(1 for r in results if isinstance(r, dict) and r.get('success', False))
            total_count = len(results) if isinstance(results, list) else sum(len(v) for v in results.values())
            
            coordination_result = {
                'success': True,
                'execution_time': execution_time,
                'total_coordinators': total_count,
                'successful_coordinators': success_count,
                'failed_coordinators': total_count - success_count,
                'results': results,
                'context_status': context.status
            }
            
            self.logger.info(f"✅ 协调执行完成 - 成功: {success_count}/{total_count}, 耗时: {execution_time:.4f}s")
            return coordination_result
        
        except Exception as e:
            self.logger.error(f"❌ 协调执行失败: {e}")
            return {
                'success': False,
                'error': str(e),
                'execution_time': time.time() - start_time
            }
    
    def get_coordinator_statistics(self) -> Dict[str, Any]:
        """
        获取协调器统计信息
        
        Returns:
            统计信息字典
        """
        all_info = self.registry.get_all_coordinators_info()
        
        # 按类型统计
        type_stats = {}
        for coord_type in CoordinationType:
            coordinators = self.registry.get_coordinators_by_type(coord_type)
            active_count = sum(
                1 for name in coordinators
                if self.registry._coordinators[name]['status'] == CoordinatorStatus.ACTIVE
            )
            type_stats[coord_type.value] = {
                'total': len(coordinators),
                'active': active_count,
                'inactive': len(coordinators) - active_count
            }
        
        # 按优先级统计
        priority_stats = {}
        for priority in CoordinatorPriority:
            count = sum(
                1 for info in self.registry._coordinators.values()
                if info['priority'] == priority
            )
            priority_stats[priority.name] = count
        
        # 性能统计
        total_executions = sum(info['execution_count'] for info in self.registry._coordinators.values())
        total_errors = sum(info['error_count'] for info in self.registry._coordinators.values())
        
        return {
            'total_coordinators': len(self.registry._coordinators),
            'active_coordinators': len(self.registry.get_active_coordinators()),
            'type_distribution': type_stats,
            'priority_distribution': priority_stats,
            'performance_stats': {
                'total_executions': total_executions,
                'total_errors': total_errors,
                'error_rate': total_errors / total_executions if total_executions > 0 else 0.0
            },
            'coordinator_details': all_info
        }
    
    def _register_builtin_coordinators(self):
        """注册内置协调器"""
        # 这里可以注册一些内置的协调器
        # 例如：安全监控协调器、性能监控协调器等
        
        try:
            # 注册安全监控协调器
            safety_coordinator = SafetyMonitoringCoordinator()
            self.register_coordinator(
                "safety_monitor",
                safety_coordinator,
                CoordinatorPriority.CRITICAL,
                auto_activate=True
            )
            
            # 注册性能监控协调器
            performance_coordinator = PerformanceMonitoringCoordinator()
            self.register_coordinator(
                "performance_monitor",
                performance_coordinator,
                CoordinatorPriority.HIGH,
                auto_activate=True
            )
            
            self.logger.info("🔧 内置协调器注册完成")
        
        except Exception as e:
            self.logger.warning(f"⚠️ 内置协调器注册失败: {e}")
    
    def activate_coordinator(self, name: str) -> bool:
        """激活协调器"""
        return self.registry.set_coordinator_status(name, CoordinatorStatus.ACTIVE)
    
    def deactivate_coordinator(self, name: str) -> bool:
        """停用协调器"""
        return self.registry.set_coordinator_status(name, CoordinatorStatus.INACTIVE)
    
    def pause_coordinator(self, name: str) -> bool:
        """暂停协调器"""
        return self.registry.set_coordinator_status(name, CoordinatorStatus.PAUSED)
    
    def reset_coordinator_stats(self, name: str) -> bool:
        """重置协调器统计信息"""
        coord_info = self.registry._coordinators.get(name)
        if coord_info:
            coord_info['execution_count'] = 0
            coord_info['total_execution_time'] = 0.0
            coord_info['error_count'] = 0
            coord_info['last_execution_time'] = None
            self.logger.info(f"🔄 协调器 '{name}' 统计信息已重置")
            return True
        return False


# 内置协调器实现

class SafetyMonitoringCoordinator(ICoordinator):
    """
    安全监控协调器
    
    监控训练过程中的安全问题，如梯度爆炸、NaN值等。
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def get_type(self) -> CoordinationType:
        return CoordinationType.MONITORING
    
    def coordinate(self, context: CoordinationContext) -> Dict[str, Any]:
        """执行安全监控"""
        safety_issues = []
        
        try:
            # 检查模型参数
            if context.model:
                for name, param in context.model.named_parameters():
                    if param.grad is not None:
                        # 检查梯度是否包含NaN或Inf
                        if torch.isnan(param.grad).any():
                            safety_issues.append(f"参数 {name} 的梯度包含NaN")
                        if torch.isinf(param.grad).any():
                            safety_issues.append(f"参数 {name} 的梯度包含Inf")
                        
                        # 检查梯度爆炸
                        grad_norm = param.grad.norm().item()
                        if grad_norm > 100.0:  # 阈值可配置
                            safety_issues.append(f"参数 {name} 梯度过大: {grad_norm:.4f}")
            
            # 检查损失值
            current_loss = context.get_metric('loss', None)
            if current_loss is not None:
                import math
                if math.isnan(current_loss) or math.isinf(current_loss):
                    safety_issues.append(f"损失值异常: {current_loss}")
            
            # 如果发现安全问题，更新上下文状态
            if safety_issues:
                context.set_status("error")
                self.logger.warning(f"⚠️ 发现安全问题: {safety_issues}")
            
            return {
                'safety_issues': safety_issues,
                'is_safe': len(safety_issues) == 0,
                'checked_parameters': sum(1 for _ in context.model.parameters()) if context.model else 0
            }
        
        except Exception as e:
            self.logger.error(f"❌ 安全监控失败: {e}")
            return {'error': str(e), 'is_safe': False}
    
    def register_service(self, service_name: str, service_instance: Any):
        """注册服务（占位符实现）"""
        pass


class PerformanceMonitoringCoordinator(ICoordinator):
    """
    性能监控协调器
    
    监控训练性能指标，如内存使用、训练速度等。
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.last_metrics = {}
    
    def get_type(self) -> CoordinationType:
        return CoordinationType.MONITORING
    
    def coordinate(self, context: CoordinationContext) -> Dict[str, Any]:
        """执行性能监控"""
        try:
            performance_metrics = {}
            
            # 监控GPU内存使用
            if torch.cuda.is_available():
                gpu_memory_allocated = torch.cuda.memory_allocated() / 1024**3  # GB
                gpu_memory_reserved = torch.cuda.memory_reserved() / 1024**3   # GB
                performance_metrics['gpu_memory_allocated_gb'] = gpu_memory_allocated
                performance_metrics['gpu_memory_reserved_gb'] = gpu_memory_reserved
            
            # 监控训练速度
            current_step = context.global_step
            current_time = time.time()
            
            if 'last_step' in self.last_metrics and 'last_time' in self.last_metrics:
                step_diff = current_step - self.last_metrics['last_step']
                time_diff = current_time - self.last_metrics['last_time']
                if time_diff > 0:
                    steps_per_second = step_diff / time_diff
                    performance_metrics['steps_per_second'] = steps_per_second
            
            self.last_metrics['last_step'] = current_step
            self.last_metrics['last_time'] = current_time
            
            # 更新上下文指标
            for key, value in performance_metrics.items():
                context.update_metric(key, value)
            
            return {
                'performance_metrics': performance_metrics,
                'monitoring_successful': True
            }
        
        except Exception as e:
            self.logger.error(f"❌ 性能监控失败: {e}")
            return {'error': str(e), 'monitoring_successful': False}
    
    def register_service(self, service_name: str, service_instance: Any):
        """注册服务（占位符实现）"""
        pass

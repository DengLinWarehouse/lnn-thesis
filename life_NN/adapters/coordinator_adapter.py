# life_NN/adapters/coordinator_adapter.py
"""
协调器适配器

为现有的Manager/Controller/Coordinator类提供适配器，使其能够与新的统一协调器服务兼容。
解决功能重叠和接口不一致的问题。

作者: DengLinWarehouse
版本: 1.0 - 架构重构版
日期: 2025年9月22日
"""

import logging
from typing import Dict, Any, Optional, Type, List
from abc import ABC, abstractmethod
import importlib
import inspect

from life_NN.core.interfaces.coordinator_interface import ICoordinator, CoordinationType
from life_NN.core.base_classes.coordination_context import CoordinationContext
from life_NN.services.coordinator_service import CoordinatorPriority


class LegacyCoordinatorAdapter(ICoordinator):
    """
    遗留协调器适配器基类
    
    将旧的Manager/Controller/Coordinator类适配到新的ICoordinator接口。
    """
    
    def __init__(self, legacy_instance: Any, coordinator_type: CoordinationType = CoordinationType.GENERAL):
        """
        初始化适配器
        
        Args:
            legacy_instance: 遗留协调器实例
            coordinator_type: 协调器类型
        """
        self.legacy_instance = legacy_instance
        self.coordinator_type = coordinator_type
        self.logger = logging.getLogger(f"{self.__class__.__name__}.{legacy_instance.__class__.__name__}")
        
        # 分析遗留实例的方法
        self._analyze_legacy_methods()
    
    def _analyze_legacy_methods(self):
        """分析遗留实例的可用方法"""
        self.available_methods = {}
        
        for method_name in dir(self.legacy_instance):
            if not method_name.startswith('_'):
                method = getattr(self.legacy_instance, method_name)
                if callable(method):
                    self.available_methods[method_name] = method
        
        self.logger.debug(f"🔍 发现遗留方法: {list(self.available_methods.keys())}")
    
    def get_type(self) -> CoordinationType:
        """获取协调器类型"""
        return self.coordinator_type
    
    def coordinate(self, context: CoordinationContext) -> Dict[str, Any]:
        """
        执行协调逻辑
        
        尝试调用遗留实例的主要方法。
        """
        try:
            # 尝试不同的方法名称模式
            method_patterns = [
                'coordinate', 'execute', 'run', 'process', 'handle',
                'manage', 'control', 'adjust', 'optimize', 'monitor'
            ]
            
            executed_method = None
            result = None
            
            for pattern in method_patterns:
                if pattern in self.available_methods:
                    method = self.available_methods[pattern]
                    executed_method = pattern
                    
                    # 尝试调用方法
                    try:
                        # 检查方法签名
                        sig = inspect.signature(method)
                        params = list(sig.parameters.keys())
                        
                        if len(params) == 0:
                            # 无参数方法
                            result = method()
                        elif 'context' in params or 'ctx' in params:
                            # 接受上下文参数
                            result = method(context)
                        elif len(params) == 1:
                            # 单参数方法，尝试传递模型或配置
                            if context.model is not None:
                                result = method(context.model)
                            elif context.config:
                                result = method(context.config)
                            else:
                                result = method(context)
                        else:
                            # 多参数方法，尝试传递常用参数
                            kwargs = {}
                            if 'model' in params and context.model is not None:
                                kwargs['model'] = context.model
                            if 'config' in params and context.config:
                                kwargs['config'] = context.config
                            if 'device' in params and context.device:
                                kwargs['device'] = context.device
                            
                            result = method(**kwargs)
                        
                        break  # 成功执行，跳出循环
                    
                    except Exception as e:
                        self.logger.debug(f"⚠️ 方法 '{pattern}' 调用失败: {e}")
                        continue
            
            if executed_method is None:
                # 没有找到合适的方法，尝试默认行为
                self.logger.warning(f"⚠️ 未找到合适的执行方法，使用默认行为")
                result = self._default_coordination(context)
                executed_method = "default"
            
            return {
                'success': True,
                'executed_method': executed_method,
                'result': result,
                'legacy_class': self.legacy_instance.__class__.__name__,
                'available_methods': list(self.available_methods.keys())
            }
        
        except Exception as e:
            self.logger.error(f"❌ 协调执行失败: {e}")
            return {
                'success': False,
                'error': str(e),
                'legacy_class': self.legacy_instance.__class__.__name__
            }
    
    def _default_coordination(self, context: CoordinationContext) -> Dict[str, Any]:
        """默认协调行为"""
        return {
            'message': f"执行了 {self.legacy_instance.__class__.__name__} 的默认协调行为",
            'context_status': context.status
        }
    
    def register_service(self, service_name: str, service_instance: Any):
        """注册服务（适配器实现）"""
        # 如果遗留实例有注册服务的方法，则调用
        if hasattr(self.legacy_instance, 'register_service'):
            self.legacy_instance.register_service(service_name, service_instance)
        elif hasattr(self.legacy_instance, 'set_service'):
            self.legacy_instance.set_service(service_name, service_instance)
        else:
            # 尝试直接设置属性
            setattr(self.legacy_instance, f"{service_name}_service", service_instance)


class EvolutionCoordinatorAdapter(LegacyCoordinatorAdapter):
    """进化协调器适配器"""
    
    def __init__(self, legacy_instance: Any):
        super().__init__(legacy_instance, CoordinationType.EVOLUTION)


class OptimizationCoordinatorAdapter(LegacyCoordinatorAdapter):
    """优化协调器适配器"""
    
    def __init__(self, legacy_instance: Any):
        super().__init__(legacy_instance, CoordinationType.OPTIMIZATION)


class MonitoringCoordinatorAdapter(LegacyCoordinatorAdapter):
    """监控协调器适配器"""
    
    def __init__(self, legacy_instance: Any):
        super().__init__(legacy_instance, CoordinationType.MONITORING)


class CoordinatorAdapterFactory:
    """
    协调器适配器工厂
    
    根据遗留协调器的类型和名称创建相应的适配器。
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        
        # 类型映射规则
        self.type_mapping = {
            # 进化相关
            'evolution': CoordinationType.EVOLUTION,
            'evolutionary': CoordinationType.EVOLUTION,
            'birth': CoordinationType.EVOLUTION,
            'death': CoordinationType.EVOLUTION,
            'mutation': CoordinationType.EVOLUTION,
            'regeneration': CoordinationType.EVOLUTION,
            'growth': CoordinationType.EVOLUTION,
            'adaptive': CoordinationType.EVOLUTION,
            
            # 优化相关
            'optimization': CoordinationType.OPTIMIZATION,
            'optimizer': CoordinationType.OPTIMIZATION,
            'adjustment': CoordinationType.OPTIMIZATION,
            'balance': CoordinationType.OPTIMIZATION,
            'depth': CoordinationType.OPTIMIZATION,
            'width': CoordinationType.OPTIMIZATION,
            'layer': CoordinationType.OPTIMIZATION,
            
            # 监控相关
            'monitor': CoordinationType.MONITORING,
            'monitoring': CoordinationType.MONITORING,
            'safety': CoordinationType.MONITORING,
            'warning': CoordinationType.MONITORING,
            'emergency': CoordinationType.MONITORING,
            'profiler': CoordinationType.MONITORING,
            'health': CoordinationType.MONITORING,
            
            # 管理相关
            'manager': CoordinationType.GENERAL,
            'controller': CoordinationType.GENERAL,
            'coordinator': CoordinationType.GENERAL,
            'lifecycle': CoordinationType.GENERAL,
            'template': CoordinationType.GENERAL,
            'connection': CoordinationType.GENERAL
        }
        
        # 适配器类映射
        self.adapter_mapping = {
            CoordinationType.EVOLUTION: EvolutionCoordinatorAdapter,
            CoordinationType.OPTIMIZATION: OptimizationCoordinatorAdapter,
            CoordinationType.MONITORING: MonitoringCoordinatorAdapter,
            CoordinationType.GENERAL: LegacyCoordinatorAdapter
        }
    
    def create_adapter(self, legacy_instance: Any, 
                      coordinator_type: Optional[CoordinationType] = None) -> LegacyCoordinatorAdapter:
        """
        创建适配器
        
        Args:
            legacy_instance: 遗留协调器实例
            coordinator_type: 指定的协调器类型，None表示自动推断
            
        Returns:
            适配器实例
        """
        if coordinator_type is None:
            coordinator_type = self._infer_coordinator_type(legacy_instance)
        
        adapter_class = self.adapter_mapping.get(coordinator_type, LegacyCoordinatorAdapter)
        
        if adapter_class == LegacyCoordinatorAdapter:
            adapter = adapter_class(legacy_instance, coordinator_type)
        else:
            adapter = adapter_class(legacy_instance)
        
        self.logger.info(
            f"🔧 创建适配器: {legacy_instance.__class__.__name__} -> "
            f"{adapter_class.__name__} ({coordinator_type.value})"
        )
        
        return adapter
    
    def _infer_coordinator_type(self, legacy_instance: Any) -> CoordinationType:
        """
        推断协调器类型
        
        Args:
            legacy_instance: 遗留协调器实例
            
        Returns:
            推断的协调器类型
        """
        class_name = legacy_instance.__class__.__name__.lower()
        
        # 检查类名中的关键词
        for keyword, coord_type in self.type_mapping.items():
            if keyword in class_name:
                self.logger.debug(f"🎯 根据关键词 '{keyword}' 推断类型: {coord_type.value}")
                return coord_type
        
        # 检查模块路径
        module_name = legacy_instance.__class__.__module__.lower()
        for keyword, coord_type in self.type_mapping.items():
            if keyword in module_name:
                self.logger.debug(f"🎯 根据模块路径关键词 '{keyword}' 推断类型: {coord_type.value}")
                return coord_type
        
        # 默认为通用类型
        self.logger.debug(f"🤷 无法推断类型，使用默认: {CoordinationType.GENERAL.value}")
        return CoordinationType.GENERAL


class LegacyCoordinatorRegistry:
    """
    遗留协调器注册表
    
    管理所有需要适配的遗留协调器。
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self.factory = CoordinatorAdapterFactory()
        self.registered_coordinators: Dict[str, Dict[str, Any]] = {}
        
        # 已知的遗留协调器类路径
        self.known_legacy_coordinators = [
            # 进化相关
            'life_NN.utils.surgery.enhanced_depth_adjustment.evolution_coordinator.EvolutionCoordinator',
            'life_NN.utils.adaptive_regeneration_controller.AdaptiveRegenerationController',
            'life_NN.utils.enhanced_regeneration_manager.EnhancedRegenerationManager',
            'life_NN.utils.surgery.balanced_growth_manager.BalancedGrowthManager',
            
            # 优化相关
            'life_NN.utils.surgery.enhanced_depth_adjustment.depth_coordinator.enhanced_coordinator.EnhancedDepthCoordinator',
            'life_NN.utils.surgery.depth_width_coordinator.DepthWidthCoordinator',
            'life_NN.utils.surgery.layer_coordinator_main.LayerDynamicsCoordinator',
            'life_NN.utils.surgery.layer_lifecycle.lifecycle_manager.LayerLifecycleManager',
            'life_NN.utils.surgery.enhanced_depth_adjustment.adjustment_executor.layer_adjustment_manager.LayerAdjustmentManager',
            'life_NN.utils.surgery.layer_birth.birth_executor.connection_manager.ConnectionManager',
            'life_NN.utils.surgery.enhanced_depth_adjustment.initialization.template_manager.TemplateManager',
            
            # 监控相关
            'life_NN.utils.surgery.enhanced_depth_adjustment.depth_coordinator.safety_monitor.warning_manager.WarningManager',
            'life_NN.utils.surgery.enhanced_depth_adjustment.aggressive_insertion.health_evaluator.rescue_mode_controller.RescueModeController',
            'life_NN.utils.surgery.safety_mechanisms.EmergencyController',
            'life_NN.utils.surgery.safety_mechanisms.ComprehensiveSafetyManager',
            'life_NN.utils.profiler_utils.ProfilerManager',
        ]
    
    def auto_discover_and_register(self) -> int:
        """
        自动发现并注册遗留协调器
        
        Returns:
            注册的协调器数量
        """
        registered_count = 0
        
        for class_path in self.known_legacy_coordinators:
            try:
                # 动态导入类
                module_path, class_name = class_path.rsplit('.', 1)
                module = importlib.import_module(module_path)
                legacy_class = getattr(module, class_name)
                
                # 创建实例
                try:
                    # 尝试无参数构造
                    legacy_instance = legacy_class()
                except Exception as e:
                    self.logger.debug(f"⚠️ 无法使用无参数构造器创建 {class_name}: {e}")
                    # 尝试使用默认参数
                    try:
                        sig = inspect.signature(legacy_class.__init__)
                        params = list(sig.parameters.keys())[1:]  # 排除self
                        
                        # 构造默认参数
                        default_args = {}
                        for param_name in params:
                            param = sig.parameters[param_name]
                            if param.default != inspect.Parameter.empty:
                                continue  # 有默认值，跳过
                            
                            # 根据参数名推断默认值
                            if 'config' in param_name.lower():
                                default_args[param_name] = {}
                            elif 'model' in param_name.lower():
                                default_args[param_name] = None
                            elif 'device' in param_name.lower():
                                default_args[param_name] = 'cpu'
                            else:
                                default_args[param_name] = None
                        
                        legacy_instance = legacy_class(**default_args)
                    except Exception as e2:
                        self.logger.warning(f"⚠️ 无法创建 {class_name} 实例: {e2}")
                        continue
                
                # 创建适配器
                adapter = self.factory.create_adapter(legacy_instance)
                
                # 注册适配器
                coordinator_name = f"legacy_{class_name.lower()}"
                self.registered_coordinators[coordinator_name] = {
                    'adapter': adapter,
                    'legacy_class': legacy_class,
                    'legacy_instance': legacy_instance,
                    'class_path': class_path,
                    'coordinator_type': adapter.get_type()
                }
                
                registered_count += 1
                self.logger.info(f"✅ 注册遗留协调器: {coordinator_name}")
            
            except Exception as e:
                self.logger.warning(f"⚠️ 注册遗留协调器 {class_path} 失败: {e}")
        
        self.logger.info(f"🎯 自动发现并注册了 {registered_count} 个遗留协调器")
        return registered_count
    
    def get_adapter(self, coordinator_name: str) -> Optional[LegacyCoordinatorAdapter]:
        """获取适配器"""
        coord_info = self.registered_coordinators.get(coordinator_name)
        return coord_info['adapter'] if coord_info else None
    
    def get_all_adapters(self) -> List[LegacyCoordinatorAdapter]:
        """获取所有适配器"""
        return [info['adapter'] for info in self.registered_coordinators.values()]
    
    def get_adapters_by_type(self, coordinator_type: CoordinationType) -> List[LegacyCoordinatorAdapter]:
        """根据类型获取适配器"""
        return [
            info['adapter'] for info in self.registered_coordinators.values()
            if info['coordinator_type'] == coordinator_type
        ]
    
    def get_registry_statistics(self) -> Dict[str, Any]:
        """获取注册表统计信息"""
        type_counts = {}
        for coord_type in CoordinationType:
            type_counts[coord_type.value] = len(self.get_adapters_by_type(coord_type))
        
        return {
            'total_registered': len(self.registered_coordinators),
            'type_distribution': type_counts,
            'registered_coordinators': list(self.registered_coordinators.keys())
        }


# 全局遗留协调器注册表
_legacy_coordinator_registry = None


def get_legacy_coordinator_registry() -> LegacyCoordinatorRegistry:
    """
    获取全局遗留协调器注册表
    
    Returns:
        注册表实例
    """
    global _legacy_coordinator_registry
    if _legacy_coordinator_registry is None:
        _legacy_coordinator_registry = LegacyCoordinatorRegistry()
    return _legacy_coordinator_registry


def register_all_legacy_coordinators() -> int:
    """
    注册所有遗留协调器
    
    Returns:
        注册的协调器数量
    """
    registry = get_legacy_coordinator_registry()
    return registry.auto_discover_and_register()


# 测试函数

def test_coordinator_adapter():
    """测试协调器适配器"""
    print("🧪 测试协调器适配器...")
    
    # 注册所有遗留协调器
    count = register_all_legacy_coordinators()
    print(f"✅ 注册了 {count} 个遗留协调器")
    
    # 获取统计信息
    registry = get_legacy_coordinator_registry()
    stats = registry.get_registry_statistics()
    print(f"📊 注册表统计: {stats}")
    
    # 测试适配器执行
    adapters = registry.get_all_adapters()
    if adapters:
        test_adapter = adapters[0]
        
        # 创建测试上下文
        from life_NN.core.base_classes.coordination_context import CoordinationContext
        context = CoordinationContext(
            coordination_type=test_adapter.get_type(),
            config={'test': True}
        )
        
        result = test_adapter.coordinate(context)
        print(f"🎯 测试执行结果: {result}")
    
    print("🎉 测试完成!")


if __name__ == "__main__":
    test_coordinator_adapter()

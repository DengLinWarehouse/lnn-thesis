"""
手术模块适配器

这个文件提供了向后兼容的手术模块适配器，让现有代码可以继续使用
原来的surgery模块接口，但底层实际使用新的UnifiedSurgeryService。

主要适配的功能：
1. 神经元手术操作
2. 层级手术操作
3. 协调器功能
4. 网络健康分析

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from typing import Dict, Any, List, Optional, Tuple
import torch.nn as nn
import warnings

# 导入新的统一手术服务
from ..services.surgery_service import UnifiedSurgeryService
from ..core.base_classes.coordination_context import CoordinationContext, CoordinationType


class SurgeryModuleAdapter:
    """
    手术模块适配器
    
    这个适配器提供与原来surgery模块相同的接口，
    但底层使用新的UnifiedSurgeryService实现。
    
    使用方法：
        # 原来的代码可能是这样的
        from life_NN.utils.surgery import some_surgery_function
        
        # 现在可以这样使用适配器
        from life_NN.adapters.surgery_adapter import SurgeryModuleAdapter
        surgery = SurgeryModuleAdapter()
        surgery.perform_neuron_surgery(model, config)
    """
    
    def __init__(self):
        """初始化手术模块适配器"""
        # 创建底层的统一手术服务
        self._service = UnifiedSurgeryService()
        
        # 发出迁移提示
        warnings.warn(
            "原surgery模块已被重构，建议迁移到UnifiedSurgeryService。"
            "当前使用适配器提供兼容性支持。",
            DeprecationWarning,
            stacklevel=2
        )
        
        print("🔧 手术模块适配器初始化完成（兼容模式）")
    
    def perform_neuron_surgery(self, model: nn.Module, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行神经元手术（兼容原接口）
        
        参数说明：
            model (nn.Module): 神经网络模型
            config (Dict[str, Any]): 手术配置
            
        返回值：
            Dict[str, Any]: 手术结果
        """
        print("🔧 通过适配器执行神经元手术")
        return self._service.perform_neuron_surgery(model, config)
    
    def perform_layer_surgery(self, model: nn.Module, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行层级手术（兼容原接口）
        
        参数说明：
            model (nn.Module): 神经网络模型
            config (Dict[str, Any]): 手术配置
            
        返回值：
            Dict[str, Any]: 手术结果
        """
        print("🔧 通过适配器执行层级手术")
        return self._service.perform_layer_surgery(model, config)
    
    def analyze_network_health(self, model: nn.Module) -> Dict[str, Any]:
        """
        分析网络健康状况（兼容原接口）
        
        参数说明：
            model (nn.Module): 神经网络模型
            
        返回值：
            Dict[str, Any]: 健康分析报告
        """
        print("🔧 通过适配器分析网络健康")
        return self._service.analyze_network_health(model)
    
    def get_surgery_recommendations(self, model: nn.Module, metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        获取手术建议（兼容原接口）
        
        参数说明：
            model (nn.Module): 神经网络模型
            metrics (Dict[str, Any]): 性能指标
            
        返回值：
            List[Dict[str, Any]]: 手术建议列表
        """
        print("🔧 通过适配器获取手术建议")
        return self._service.get_surgery_recommendations(model, metrics)
    
    # 兼容原来可能存在的具体函数名
    def compact_neurons(self, layer: nn.Module, indices: List[int]) -> nn.Module:
        """
        压缩神经元（兼容原接口名称）
        
        参数说明：
            layer (nn.Module): 网络层
            indices (List[int]): 要压缩的神经元索引
            
        返回值：
            nn.Module: 压缩后的层
        """
        print("🔧 通过适配器压缩神经元")
        return self._service.neuron_surgery.prune_neurons(layer, indices)
    
    def add_new_neurons(self, layer: nn.Module, count: int) -> nn.Module:
        """
        添加新神经元（兼容原接口名称）
        
        参数说明：
            layer (nn.Module): 网络层
            count (int): 要添加的神经元数量
            
        返回值：
            nn.Module: 添加神经元后的层
        """
        print("🔧 通过适配器添加新神经元")
        return self._service.neuron_surgery.add_neurons(layer, count)
    
    def insert_layer(self, model: nn.Module, position: int, layer: nn.Module) -> nn.Module:
        """
        插入层（兼容原接口名称）
        
        参数说明：
            model (nn.Module): 原始模型
            position (int): 插入位置
            layer (nn.Module): 要插入的层
            
        返回值：
            nn.Module: 插入层后的模型
        """
        print("🔧 通过适配器插入层")
        return self._service.layer_surgery.insert_layer(model, position, layer)
    
    def remove_layer(self, model: nn.Module, position: int) -> nn.Module:
        """
        移除层（兼容原接口名称）
        
        参数说明：
            model (nn.Module): 原始模型
            position (int): 要移除的层位置
            
        返回值：
            nn.Module: 移除层后的模型
        """
        print("🔧 通过适配器移除层")
        return self._service.layer_surgery.remove_layer(model, position)


class CoordinatorAdapter:
    """
    协调器适配器
    
    这个适配器提供与原来各种协调器相同的接口，
    但底层使用新的主协调器实现。
    """
    
    def __init__(self, coordinator_type: str = "master"):
        """
        初始化协调器适配器
        
        参数说明：
            coordinator_type (str): 协调器类型
        """
        # 创建底层的统一手术服务（包含主协调器）
        self._surgery_service = UnifiedSurgeryService()
        self._coordinator = self._surgery_service.master_coordinator
        self.coordinator_type = coordinator_type
        
        # 发出迁移提示
        warnings.warn(
            f"{coordinator_type}协调器已被重构，建议迁移到新的协调器架构。"
            "当前使用适配器提供兼容性支持。",
            DeprecationWarning,
            stacklevel=2
        )
        
        print(f"👑 {coordinator_type}协调器适配器初始化完成（兼容模式）")
    
    def coordinate(self, model: nn.Module, config: Dict[str, Any], 
                  metrics: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行协调操作（兼容原接口）
        
        参数说明：
            model (nn.Module): 神经网络模型
            config (Dict[str, Any]): 配置信息
            metrics (Dict[str, Any]): 性能指标
            
        返回值：
            Dict[str, Any]: 协调结果
        """
        print(f"👑 通过{self.coordinator_type}协调器适配器执行协调")
        
        # 创建协调上下文
        context = CoordinationContext(
            model=model,
            config=config,
            metrics=metrics,
            coordination_type=CoordinationType.EVOLUTION  # 默认类型
        )
        
        # 执行协调
        return self._coordinator.coordinate(context)
    
    def can_handle(self, context_info: Dict[str, Any]) -> bool:
        """
        判断是否能处理指定上下文（兼容原接口）
        
        参数说明：
            context_info (Dict[str, Any]): 上下文信息
            
        返回值：
            bool: 是否能处理
        """
        # 简化的判断逻辑，实际中可以更复杂
        return True
    
    def get_coordination_stats(self) -> Dict[str, Any]:
        """
        获取协调统计信息（兼容原接口）
        
        返回值：
            Dict[str, Any]: 统计信息
        """
        return self._coordinator.get_coordination_stats()


# 为了完全向后兼容，创建一些可能存在的具体协调器适配器
class EvolutionCoordinatorAdapter(CoordinatorAdapter):
    """进化协调器适配器"""
    def __init__(self):
        super().__init__("Evolution")


class DepthWidthCoordinatorAdapter(CoordinatorAdapter):
    """深度宽度协调器适配器"""
    def __init__(self):
        super().__init__("DepthWidth")


class LayerDynamicsCoordinatorAdapter(CoordinatorAdapter):
    """层级动态协调器适配器"""
    def __init__(self):
        super().__init__("LayerDynamics")


def create_surgery_adapter() -> SurgeryModuleAdapter:
    """
    创建手术模块适配器的便捷函数
    
    返回值：
        SurgeryModuleAdapter: 手术模块适配器实例
    """
    return SurgeryModuleAdapter()


def create_coordinator_adapter(coordinator_type: str) -> CoordinatorAdapter:
    """
    创建协调器适配器的便捷函数
    
    参数说明：
        coordinator_type (str): 协调器类型
        
    返回值：
        CoordinatorAdapter: 协调器适配器实例
    """
    coordinator_map = {
        'evolution': EvolutionCoordinatorAdapter,
        'depth_width': DepthWidthCoordinatorAdapter,
        'layer_dynamics': LayerDynamicsCoordinatorAdapter,
        'master': CoordinatorAdapter
    }
    
    adapter_class = coordinator_map.get(coordinator_type.lower(), CoordinatorAdapter)
    return adapter_class()


def migrate_surgery_code():
    """
    手术模块迁移指南函数
    
    这个函数提供从旧手术模块迁移到新统一服务的指南。
    """
    print("🔧 手术模块迁移指南：")
    print("=" * 60)
    print("旧代码：")
    print("  from life_NN.utils.surgery.neuron_surgery import compact_neurons")
    print("  from life_NN.utils.surgery.layer_coordinator import LayerCoordinator")
    print("  ")
    print("  # 执行神经元手术")
    print("  new_layer = compact_neurons(layer, dead_indices)")
    print("  ")
    print("  # 使用协调器")
    print("  coordinator = LayerCoordinator()")
    print("  result = coordinator.coordinate(model, config)")
    print()
    print("新代码：")
    print("  from life_NN.services.surgery_service import UnifiedSurgeryService")
    print("  ")
    print("  # 创建统一手术服务")
    print("  surgery_service = UnifiedSurgeryService()")
    print("  ")
    print("  # 执行神经元手术")
    print("  result = surgery_service.perform_neuron_surgery(model, config)")
    print("  ")
    print("  # 使用主协调器")
    print("  context = CoordinationContext(model, config, metrics, CoordinationType.EVOLUTION)")
    print("  result = surgery_service.master_coordinator.coordinate(context)")
    print()
    print("优势：")
    print("  ✅ 统一的接口，减少学习成本")
    print("  ✅ 更好的错误处理和日志记录")
    print("  ✅ 更强的扩展性和可测试性")
    print("  ✅ 解决了模块间复杂依赖问题")
    print("  ✅ 支持依赖注入，便于单元测试")
    print("=" * 60)

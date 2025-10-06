"""
配置管理器适配器

这个文件提供了向后兼容的配置管理器适配器，让现有代码可以继续使用
原来的EnhancedLNNConfigManager和SimplifiedConfigManager接口，
但底层实际使用新的UnifiedConfigService。

这样做的好处：
1. 现有代码无需修改即可使用新架构
2. 用户可以渐进式地迁移到新接口
3. 保持API的稳定性

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from typing import Dict, Any, List, Optional, Union
from pathlib import Path
import warnings

# 导入新的统一配置服务
from ..services.config_service import UnifiedConfigService
from ..core.di_container import get_service
from ..core.interfaces.config_interface import IConfigService


class EnhancedConfigManagerAdapter:
    """
    增强配置管理器适配器
    
    这个适配器提供与原来EnhancedLNNConfigManager完全相同的接口，
    但底层使用新的UnifiedConfigService实现。
    
    使用方法：
        # 原来的代码
        # 注意：enhanced_config_manager已被删除，使用统一配置服务
        # from life_NN.configs.enhanced_config_manager import EnhancedLNNConfigManager
        config_manager = EnhancedLNNConfigManager()
        
        # 现在可以改为（可选）
        from life_NN.adapters.config_adapter import EnhancedConfigManagerAdapter
        config_manager = EnhancedConfigManagerAdapter()
        
        # 接口完全一样，无需修改其他代码
        config = config_manager.build_unified_config("cifar100", "balanced")
    """
    
    def __init__(self, config_root: Union[str, Path] = None):
        """
        初始化增强配置管理器适配器
        
        参数说明：
            config_root (Union[str, Path]): 配置文件根目录
        """
        # 创建底层的统一配置服务
        self._service = UnifiedConfigService(config_root)
        
        # 保持与原接口的兼容性
        self.config_root = self._service.config_root
        
        # 发出迁移提示（但不影响使用）
        warnings.warn(
            "EnhancedLNNConfigManager已被弃用，建议迁移到UnifiedConfigService。"
            "当前使用适配器提供兼容性支持。",
            DeprecationWarning,
            stacklevel=2
        )
        
        print("🔄 增强配置管理器适配器初始化完成（兼容模式）")
    
    def build_unified_config(self, task_name: str, mode: str = "balanced", 
                           custom_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        构建统一配置（兼容原接口）
        
        参数说明：
            task_name (str): 任务名称
            mode (str): 配置模式
            custom_overrides (Optional[Dict[str, Any]]): 自定义覆盖配置
            
        返回值：
            Dict[str, Any]: 构建的配置字典
        """
        print(f"🔄 通过适配器加载配置: {task_name} (模式: {mode})")
        
        # 使用新服务加载配置
        config = self._service.load_config(task_name, "advanced")
        
        # 应用自定义覆盖（如果有）
        if custom_overrides:
            config = self._merge_configs(config, custom_overrides)
        
        return config
    
    def load_config(self, task_name: str) -> Dict[str, Any]:
        """
        加载配置（简化接口，兼容原方法）
        
        参数说明：
            task_name (str): 任务名称
            
        返回值：
            Dict[str, Any]: 配置字典
        """
        return self._service.load_config(task_name, "advanced")
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        验证配置（兼容原接口）
        
        参数说明：
            config (Dict[str, Any]): 要验证的配置
            
        返回值：
            bool: 验证结果
        """
        return self._service.validate_config(config)
    
    def get_supported_tasks(self) -> List[str]:
        """
        获取支持的任务列表（兼容原接口）
        
        返回值：
            List[str]: 支持的任务列表
        """
        return self._service.get_supported_tasks()
    
    def generate_config_summary(self, task_name: str) -> Dict[str, Any]:
        """
        生成配置摘要（兼容原接口）
        
        参数说明：
            task_name (str): 任务名称
            
        返回值：
            Dict[str, Any]: 配置摘要
        """
        return self._service.get_config_summary(task_name)
    
    def _merge_configs(self, base_config: Dict[str, Any], 
                      override_config: Dict[str, Any]) -> Dict[str, Any]:
        """
        合并配置（内部方法，兼容原逻辑）
        
        参数说明：
            base_config (Dict[str, Any]): 基础配置
            override_config (Dict[str, Any]): 覆盖配置
            
        返回值：
            Dict[str, Any]: 合并后的配置
        """
        import copy
        result = copy.deepcopy(base_config)
        
        for key, value in override_config.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._merge_configs(result[key], value)
            else:
                result[key] = copy.deepcopy(value)
        
        return result


class SimplifiedConfigManagerAdapter:
    """
    简化配置管理器适配器
    
    这个适配器提供与原来SimplifiedConfigManager完全相同的接口，
    但底层使用新的UnifiedConfigService实现。
    """
    
    def __init__(self, config_root: Union[str, Path] = None):
        """
        初始化简化配置管理器适配器
        
        参数说明：
            config_root (Union[str, Path]): 配置文件根目录
        """
        # 创建底层的统一配置服务
        self._service = UnifiedConfigService(config_root)
        
        # 保持与原接口的兼容性
        self.config_root = self._service.config_root
        
        # 发出迁移提示
        warnings.warn(
            "SimplifiedConfigManager已被弃用，建议迁移到UnifiedConfigService。"
            "当前使用适配器提供兼容性支持。",
            DeprecationWarning,
            stacklevel=2
        )
        
        print("🎯 简化配置管理器适配器初始化完成（兼容模式）")
    
    def load_config(self, task_name: str) -> Dict[str, Any]:
        """
        加载配置（兼容原接口）
        
        参数说明：
            task_name (str): 任务名称
            
        返回值：
            Dict[str, Any]: 配置字典
        """
        print(f"🎯 通过简化适配器加载配置: {task_name}")
        
        # 使用简单策略加载配置
        return self._service.load_config(task_name, "simple")
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        验证配置（兼容原接口）
        
        参数说明：
            config (Dict[str, Any]): 要验证的配置
            
        返回值：
            bool: 验证结果
        """
        return self._service.validate_config(config)
    
    def get_supported_tasks(self) -> List[str]:
        """
        获取支持的任务列表（兼容原接口）
        
        返回值：
            List[str]: 支持的任务列表
        """
        return self._service.get_supported_tasks()
    
    def get_config_info(self, task_name: str) -> Dict[str, Any]:
        """
        获取配置信息（兼容原接口）
        
        参数说明：
            task_name (str): 任务名称
            
        返回值：
            Dict[str, Any]: 配置信息
        """
        return self._service.get_config_summary(task_name)


# 为了完全向后兼容，我们还可以创建别名
EnhancedLNNConfigManager = EnhancedConfigManagerAdapter
SimplifiedConfigManager = SimplifiedConfigManagerAdapter


def create_legacy_config_manager(manager_type: str = "enhanced", 
                                config_root: Optional[Path] = None):
    """
    创建遗留配置管理器的便捷函数
    
    这个函数帮助用户轻松地创建兼容的配置管理器实例。
    
    参数说明：
        manager_type (str): 管理器类型 ("enhanced" 或 "simplified")
        config_root (Optional[Path]): 配置文件根目录
        
    返回值：
        配置管理器适配器实例
        
    使用示例：
        # 创建增强配置管理器
        config_manager = create_legacy_config_manager("enhanced")
        
        # 创建简化配置管理器
        config_manager = create_legacy_config_manager("simplified")
    """
    if manager_type.lower() == "enhanced":
        return EnhancedConfigManagerAdapter(config_root)
    elif manager_type.lower() == "simplified":
        return SimplifiedConfigManagerAdapter(config_root)
    else:
        raise ValueError(f"不支持的管理器类型: {manager_type}")


def migrate_to_unified_service():
    """
    迁移指南函数
    
    这个函数提供从旧配置管理器迁移到新统一服务的指南。
    """
    print("📋 配置管理器迁移指南：")
    print("=" * 50)
    print("旧代码：")
    print("  # 注意：enhanced_config_manager已被删除，请使用适配器")
    print("  config_manager = EnhancedLNNConfigManager()")
    print("  config = config_manager.build_unified_config('cifar100', 'balanced')")
    print()
    print("新代码：")
    print("  from life_NN.services.config_service import UnifiedConfigService")
    print("  config_service = UnifiedConfigService()")
    print("  config = config_service.load_config('cifar100', 'advanced')")
    print()
    print("优势：")
    print("  ✅ 更简洁的API")
    print("  ✅ 更好的性能")
    print("  ✅ 更强的扩展性")
    print("  ✅ 统一的错误处理")
    print("=" * 50)

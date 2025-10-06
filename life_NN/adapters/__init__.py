"""
生命神经网络适配器层

这一层提供向后兼容的适配器，确保现有代码可以无缝迁移到新架构。
适配器层实现了旧接口到新服务的映射，让用户可以渐进式地迁移代码。

适配器包括：
- 配置管理器适配器：兼容原有的配置管理器（已迁移到统一配置服务）
- 手术操作适配器：兼容原有的surgery模块接口
- 训练器适配器：兼容原有的训练器接口

作者: DengLinWarehouse
版本: 1.0 - 架构重构版
日期: 2025年9月22日
"""

# 导入适配器类
from .config_adapter import (
    EnhancedConfigManagerAdapter, 
    SimplifiedConfigManagerAdapter,
    create_legacy_config_manager,
    migrate_to_unified_service
)
from .surgery_adapter import (
    SurgeryModuleAdapter,
    CoordinatorAdapter,
    create_surgery_adapter,
    create_coordinator_adapter,
    migrate_surgery_code
)
from .legacy_compatibility import (
    LegacyCompatibilityLayer,
    enable_legacy_support,
    check_project_compatibility,
    show_migration_guide
)
from .coordinator_adapter import (
    LegacyCoordinatorAdapter, 
    CoordinatorAdapterFactory, 
    LegacyCoordinatorRegistry,
    register_all_legacy_coordinators
)

# 定义可以被外部导入的类列表
__all__ = [
    # 配置适配器
    'EnhancedConfigManagerAdapter',      # 增强配置管理器适配器
    'SimplifiedConfigManagerAdapter',    # 简化配置管理器适配器
    'create_legacy_config_manager',      # 创建遗留配置管理器
    'migrate_to_unified_service',        # 迁移到统一服务指南
    
    # 手术适配器
    'SurgeryModuleAdapter',              # 手术模块适配器
    'CoordinatorAdapter',                # 协调器适配器
    'create_surgery_adapter',            # 创建手术适配器
    'create_coordinator_adapter',        # 创建协调器适配器
    'migrate_surgery_code',              # 手术代码迁移指南
    
    # 兼容性层
    'LegacyCompatibilityLayer',          # 遗留兼容性层
    'enable_legacy_support',             # 启用遗留支持
    'check_project_compatibility',       # 检查项目兼容性
    'show_migration_guide',              # 显示迁移指南
    
    # 协调器适配器
    'LegacyCoordinatorAdapter',          # 遗留协调器适配器
    'CoordinatorAdapterFactory',         # 协调器适配器工厂
    'LegacyCoordinatorRegistry',         # 遗留协调器注册表
    'register_all_legacy_coordinators',  # 注册所有遗留协调器函数
]

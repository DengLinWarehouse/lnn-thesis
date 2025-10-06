"""
生命神经网络服务层

这一层包含了所有的业务服务，实现了具体的业务逻辑。
服务层通过依赖注入容器来管理依赖关系，实现松耦合设计。

服务包括：
- 配置服务：统一管理所有配置文件的加载和验证
- 手术服务：管理神经网络的结构调整操作
- 训练服务：管理模型训练的整个流程
- 模型服务：管理模型的创建和信息获取
- 数据服务：管理数据集的加载和预处理

作者: DengLinWarehouse
版本: 1.0 - 架构重构版
日期: 2025年9月22日
"""

# 导入已实现的服务类
from .config_service import UnifiedConfigService
from .surgery_service import UnifiedSurgeryService
from .training_service import UnifiedTrainingService
from .model_service import UnifiedModelService
from .data_service import UnifiedDataService
from .coordinator_service import UnifiedCoordinatorService
from .torch_import_manager import UnifiedTorchImportManager

# 定义可以被外部导入的类列表
__all__ = [
    'UnifiedConfigService',      # 统一配置服务（已实现）
    'UnifiedSurgeryService',     # 统一手术服务（已实现）
    'UnifiedTrainingService',    # 统一训练服务（已实现）
    'UnifiedModelService',       # 统一模型服务（已实现）
    'UnifiedDataService',        # 统一数据服务（已实现）
    'UnifiedCoordinatorService', # 统一协调器服务（已实现）
    'UnifiedTorchImportManager', # 统一PyTorch导入管理器（已实现）
]

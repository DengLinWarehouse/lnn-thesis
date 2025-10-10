"""
生命神经网络Surgery模块（重构版）

本模块实现了神经元级、层级、架构级的动态手术操作。

重构目标：
    - 目录深度：7层 → 3层
    - 文件数量：76个 → 36个
    - Import依赖：389个 → <90个
    - 代码组织：高内聚、低耦合

模块结构：
    - core/: 核心手术操作（神经元生死、维度同步）
    - depth_adjustment/: 深度调整功能（健康评估、插入策略）
    - lifecycle/: 层级生命周期管理
    - balanced_growth/: 平衡增长策略

作者: Aether Code
创建日期: 2025-10-10
重构阶段: Phase 1 - 目录结构创建
依据: 生命神经网络技术文档3.0 §5-7
"""

__version__ = "1.0.0-refactor"
__author__ = "Aether Code"

# 待文件迁移完成后，将添加统一导出接口
# from .core import SurgeryExecutor
# from .depth_adjustment import HealthEvaluator, InsertionStrategy
# from .lifecycle import LifecycleManager
# from .balanced_growth import GrowthCoordinator


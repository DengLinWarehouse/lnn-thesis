# -*- coding: utf-8 -*-
"""
LNN (Life Neural Network) - 生命神经网络
========================================

基于动态物理稀疏性的神经网络进化框架。

三种进化策略（按照 LNN 扩展任务规划书的演进阶段）：
=======================================================

阶段 1: 分离验证阶段 - 可独立验证
---------------------------------
1. 神经元级进化 (LifeResNet50): Filter级别的剪枝与生长
   - 基于 Fisher 信息评估神经元重要性
   - 物理删除/添加整个 Filter
   
2. 连接级进化 (SparseLifeResNet50): 连接级别的稀疏化
   - 基于 Taylor 一阶近似评估连接重要性
   - 物理删除/添加单个权重连接

阶段 3: 统一融合阶段 - 最终形态
---------------------------------
3. 统一融合进化 (UnifiedLifeResNet50): 双粒度同时进化
   - 同一层同时支持神经元级和连接级进化
   - 这是 LNN 技术的完整形态

核心组件：
---------
- core: 基础进化层 (LifeConv2d, SparseLifeConv2d, UnifiedLifeConv2d 等)
- blocks: ResNet构建块 (LifeBottleneck, SparseLifeBottleneck, UnifiedLifeBottleneck)
- networks: 完整网络 (LifeResNet50, SparseLifeResNet50, UnifiedLifeResNet50)
- schedulers: 进化调度器 (AdaptiveEvolutionScheduler)
- training: 训练工具 (LNNTrainer, EvolutionDataCollector)
- visualization: 可视化 (LNNVisualizer)

创建日期: 2025-12-25
版本: 2.0.0
"""

# ============================================================
# 核心层 - 三种进化策略
# ============================================================

from .core import (
    # 工具类
    OptimizerPatcher,
    FisherImportanceEvaluator,
    ConnectionImportanceEvaluator,
    
    # 神经元级进化层 (阶段1)
    LifeConv2d,
    LifeLinear,
    LifeBatchNorm2d,
    LifeAdapter,
    
    # 连接级进化层 (阶段1)
    SparseLifeConv2d,
    SparseLifeLinear,
    SparseLifeBatchNorm2d,
    SparseLifeAdapter,
    
    # 统一融合进化层 (阶段3 - 最终形态)
    UnifiedLifeConv2d,
    UnifiedLifeLinear,
    UnifiedLifeBatchNorm2d,
    UnifiedLifeAdapter,
)

# ============================================================
# 构建块 - 三种进化策略
# ============================================================

from .blocks import (
    LifeBottleneck,          # 神经元级
    SparseLifeBottleneck,    # 连接级
    UnifiedLifeBottleneck,   # 统一融合
)

# ============================================================
# 完整网络 - 三种进化策略
# ============================================================

from .networks import (
    # 神经元级进化 (阶段1)
    LifeResNet50,
    LifeResNet101,
    
    # 连接级进化 (阶段1)
    SparseLifeResNet50,
    SparseLifeResNet101,
    
    # 统一融合进化 (阶段3 - 最终形态)
    UnifiedLifeResNet50,
    UnifiedLifeResNet101,
)

# ============================================================
# 调度器
# ============================================================

from .schedulers import AdaptiveEvolutionScheduler
from .schedulers.evolution_scheduler import EvolutionManager, EvolutionRates

# ============================================================
# 训练工具
# ============================================================

from .training import LNNTrainer, EvolutionDataCollector
from .training.trainer import create_trainer

# ============================================================
# 可视化
# ============================================================

from .visualization import LNNVisualizer

# ============================================================
# 监控模块（从原型项目迁移）
# ============================================================

from .monitoring import (
    TopologyMetricsCalculator,
    GradientFlowMonitor,
    MitosisTracker,
    LayerCouplingAnalyzer,
)

# ============================================================
# 兼容性导入 - 保持向后兼容
# ============================================================

from .resnet import LifeResNetMedical, create_life_resnet


__version__ = '2.0.0'

__all__ = [
    # ============================================================
    # 核心层 - 工具
    # ============================================================
    'OptimizerPatcher',
    'FisherImportanceEvaluator',
    'ConnectionImportanceEvaluator',
    
    # ============================================================
    # 核心层 - 神经元级 (阶段1: 分离验证)
    # ============================================================
    'LifeConv2d',
    'LifeLinear',
    'LifeBatchNorm2d',
    'LifeAdapter',
    
    # ============================================================
    # 核心层 - 连接级 (阶段1: 分离验证)
    # ============================================================
    'SparseLifeConv2d',
    'SparseLifeLinear',
    'SparseLifeBatchNorm2d',
    'SparseLifeAdapter',
    
    # ============================================================
    # 核心层 - 统一融合 (阶段3: 最终形态)
    # ============================================================
    'UnifiedLifeConv2d',
    'UnifiedLifeLinear',
    'UnifiedLifeBatchNorm2d',
    'UnifiedLifeAdapter',
    
    # ============================================================
    # 构建块 - 三种进化策略
    # ============================================================
    'LifeBottleneck',
    'SparseLifeBottleneck',
    'UnifiedLifeBottleneck',
    
    # ============================================================
    # 完整网络 - 神经元级 (阶段1)
    # ============================================================
    'LifeResNet50',
    'LifeResNet101',
    
    # ============================================================
    # 完整网络 - 连接级 (阶段1)
    # ============================================================
    'SparseLifeResNet50',
    'SparseLifeResNet101',
    
    # ============================================================
    # 完整网络 - 统一融合 (阶段3)
    # ============================================================
    'UnifiedLifeResNet50',
    'UnifiedLifeResNet101',
    
    # ============================================================
    # 调度器
    # ============================================================
    'AdaptiveEvolutionScheduler',
    'EvolutionManager',
    'EvolutionRates',
    
    # ============================================================
    # 训练工具
    # ============================================================
    'LNNTrainer',
    'EvolutionDataCollector',
    'create_trainer',
    
    # ============================================================
    # 可视化
    # ============================================================
    'LNNVisualizer',

    # ============================================================
    # 监控模块
    # ============================================================
    'TopologyMetricsCalculator',
    'GradientFlowMonitor',
    'MitosisTracker',
    'LayerCouplingAnalyzer',
    
    # ============================================================
    # 兼容性别名
    # ============================================================
    'LifeResNetMedical',
    'create_life_resnet',
]


def get_evolution_strategy_summary():
    """打印三种进化策略的摘要"""
    print("""
╔═══════════════════════════════════════════════════════════════════════════╗
║                    LNN 三种进化策略对比                                    ║
╠═══════════════════════════════════════════════════════════════════════════╣
║                                                                           ║
║  策略 1: 神经元级进化 (LifeResNet50)                                       ║
║  ─────────────────────────────────────────────────                        ║
║  • 粒度: Filter / Neuron 级别                                             ║
║  • 方法: 基于 Fisher 信息评估重要性                                        ║
║  • 效果: 高效压缩，一次删除大量参数                                         ║
║  • 适用: 希望大幅减少模型参数量                                             ║
║                                                                           ║
║  策略 2: 连接级进化 (SparseLifeResNet50)                                   ║
║  ─────────────────────────────────────────────────                        ║
║  • 粒度: 单个权重/连接 级别                                                ║
║  • 方法: 基于 Taylor 一阶近似评估重要性                                     ║
║  • 效果: 精确剪枝，保留重要连接                                             ║
║  • 适用: 希望精细控制稀疏模式                                               ║
║                                                                           ║
║  策略 3: 统一融合进化 (UnifiedLifeResNet50) ★ 推荐                          ║
║  ─────────────────────────────────────────────────                        ║
║  • 粒度: 同时支持神经元级 + 连接级                                          ║
║  • 方法: 双粒度同时进化，自适应选择最优粒度                                   ║
║  • 效果: 结合两种策略的优势                                                 ║
║  • 适用: 追求最佳压缩-精度平衡                                              ║
║                                                                           ║
╚═══════════════════════════════════════════════════════════════════════════╝
    """)

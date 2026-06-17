# -*- coding: utf-8 -*-
"""
Dynamic Physical Pruning - 动态物理剪枝
========================================

基于动态物理稀疏性的神经网络进化框架。

三种进化策略（按照 DPP 扩展任务规划书的演进阶段）：
=======================================================

阶段 1: 分离验证阶段 - 可独立验证
---------------------------------
1. 神经元级进化 (DPPUnitResNet50): Filter级别的剪枝与生长
   - 基于 Fisher 信息评估神经元重要性
   - 物理删除/添加整个 Filter
   
2. 连接级进化 (DPPConnectionResNet50): 连接级别的稀疏化
   - 基于 Taylor 一阶近似评估连接重要性
   - 物理删除/添加单个权重连接

阶段 3: 混合双粒度阶段
---------------------------------
3. DPPHybrid 双粒度进化 (DPPHybridResNet50): 双粒度同时进化
   - 同一层同时支持神经元级和连接级进化
   - 这是 DPP 技术的完整形态

核心组件：
---------
- core: 基础进化层 (DPPUnitConv2d, DPPConnectionConv2d, DPPHybridConv2d 等)
- blocks: ResNet构建块 (DPPUnitBottleneck, DPPConnectionBottleneck, DPPHybridBottleneck)
- networks: 完整网络 (DPPUnitResNet50, DPPConnectionResNet50, DPPHybridResNet50)
- schedulers: 进化调度器 (AdaptiveEvolutionScheduler)
- training: 训练工具 (DynamicPruningTrainer, EvolutionDataCollector)
- visualization: 可视化 (DynamicPruningVisualizer)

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
    DPPUnitConv2d,
    DPPUnitLinear,
    DPPUnitBatchNorm2d,
    DPPUnitAdapter,
    
    # 连接级进化层 (阶段1)
    DPPConnectionConv2d,
    DPPConnectionLinear,
    DPPConnectionBatchNorm2d,
    DPPConnectionAdapter,
    
    # DPPHybrid 双粒度进化层 (混合双粒度)
    DPPHybridConv2d,
    DPPHybridLinear,
    DPPHybridBatchNorm2d,
    DPPHybridAdapter,
)

# ============================================================
# 构建块 - 三种进化策略
# ============================================================

from .blocks import (
    DPPUnitBottleneck,          # 神经元级
    DPPConnectionBottleneck,    # 连接级
    DPPHybridBottleneck,   # 统一融合
)

# ============================================================
# 完整网络 - 三种进化策略
# ============================================================

from .networks import (
    # 神经元级进化 (阶段1)
    DPPUnitResNet50,
    DPPUnitResNet101,
    
    # 连接级进化 (阶段1)
    DPPConnectionResNet50,
    DPPConnectionResNet101,
    
    # DPPHybrid 双粒度进化 (混合双粒度)
    DPPHybridResNet50,
    DPPHybridResNet101,
)

# ============================================================
# 调度器
# ============================================================

from .schedulers import AdaptiveEvolutionScheduler
from .schedulers.evolution_scheduler import EvolutionManager, EvolutionRates

# ============================================================
# 训练工具
# ============================================================

from .training import DynamicPruningTrainer, EvolutionDataCollector
from .training.trainer import create_trainer

# ============================================================
# 可视化
# ============================================================

from .visualization import DynamicPruningVisualizer

# ============================================================
# 监控模块（从原型项目迁移）
# ============================================================

from .monitoring import (
    TopologyMetricsCalculator,
    GradientFlowMonitor,
    MitosisTracker,
    LayerCouplingAnalyzer,
)

from .config_loader import ConfigLoader, parse_overrides, get_default_config
from .config_validator import ConfigValidator, ValidationResult, ValidationLevel
from .hpo import (
    HPOTrialContext,
    HPOSchemaIssue,
    load_search_space,
    validate_search_space,
    suggest_parameters,
    run_hpo,
    write_hpo_report,
)

__version__ = '0.1.0'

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
    'DPPUnitConv2d',
    'DPPUnitLinear',
    'DPPUnitBatchNorm2d',
    'DPPUnitAdapter',
    
    # ============================================================
    # 核心层 - 连接级 (阶段1: 分离验证)
    # ============================================================
    'DPPConnectionConv2d',
    'DPPConnectionLinear',
    'DPPConnectionBatchNorm2d',
    'DPPConnectionAdapter',
    
    # ============================================================
    # 核心层 - 统一融合 (混合双粒度)
    # ============================================================
    'DPPHybridConv2d',
    'DPPHybridLinear',
    'DPPHybridBatchNorm2d',
    'DPPHybridAdapter',
    
    # ============================================================
    # 构建块 - 三种进化策略
    # ============================================================
    'DPPUnitBottleneck',
    'DPPConnectionBottleneck',
    'DPPHybridBottleneck',
    
    # ============================================================
    # 完整网络 - 神经元级 (阶段1)
    # ============================================================
    'DPPUnitResNet50',
    'DPPUnitResNet101',
    
    # ============================================================
    # 完整网络 - 连接级 (阶段1)
    # ============================================================
    'DPPConnectionResNet50',
    'DPPConnectionResNet101',
    
    # ============================================================
    # 完整网络 - 统一融合 (阶段3)
    # ============================================================
    'DPPHybridResNet50',
    'DPPHybridResNet101',
    
    # ============================================================
    # 调度器
    # ============================================================
    'AdaptiveEvolutionScheduler',
    'EvolutionManager',
    'EvolutionRates',
    
    # ============================================================
    # 训练工具
    # ============================================================
    'DynamicPruningTrainer',
    'EvolutionDataCollector',
    'create_trainer',
    
    # ============================================================
    # 可视化
    # ============================================================
    'DynamicPruningVisualizer',

    # ============================================================
    # 监控模块
    # ============================================================
    'TopologyMetricsCalculator',
    'GradientFlowMonitor',
    'MitosisTracker',
    'LayerCouplingAnalyzer',

    # 配置与 HPO
    'ConfigLoader',
    'ConfigValidator',
    'ValidationResult',
    'ValidationLevel',
    'parse_overrides',
    'get_default_config',
    'HPOTrialContext',
    'HPOSchemaIssue',
    'load_search_space',
    'validate_search_space',
    'suggest_parameters',
    'run_hpo',
    'write_hpo_report',
]


def get_evolution_strategy_summary():
    """打印三种进化策略的摘要"""
    print("""
╔═══════════════════════════════════════════════════════════════════════════╗
║                    DPP 三种进化策略对比                                    ║
╠═══════════════════════════════════════════════════════════════════════════╣
║                                                                           ║
║  策略 1: 神经元级进化 (DPPUnitResNet50)                   ║
║  ─────────────────────────────────────────────────                        ║
║  • 粒度: Filter / Neuron 级别                                             ║
║  • 方法: 基于 Fisher 信息评估重要性                                        ║
║  • 效果: 高效压缩，一次删除大量参数                                         ║
║  • 适用: 希望大幅减少模型参数量                                             ║
║                                                                           ║
║  策略 2: 连接级进化 (DPPConnectionResNet50)                                   ║
║  ─────────────────────────────────────────────────                        ║
║  • 粒度: 单个权重/连接 级别                                                ║
║  • 方法: 基于 Taylor 一阶近似评估重要性                                     ║
║  • 效果: 精确剪枝，保留重要连接                                             ║
║  • 适用: 希望精细控制稀疏模式                                               ║
║                                                                           ║
║  策略 3: DPPHybrid 双粒度进化 (DPPHybridResNet50)                           ║
║  ─────────────────────────────────────────────────                        ║
║  • 粒度: 同时支持神经元级 + 连接级                                          ║
║  • 方法: 双粒度同时进化，自适应选择最优粒度                                   ║
║  • 效果: 结合两种策略的优势                                                 ║
║  • 适用: 追求最佳压缩-精度平衡                                              ║
║                                                                           ║
╚═══════════════════════════════════════════════════════════════════════════╝
    """)

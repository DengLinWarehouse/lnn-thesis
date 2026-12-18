"""
LNN Monitoring Module
=====================

将 DynamicPhysicalSparsity 原型项目中的监控能力迁移到 CT 工程中，用于：
- 拓扑健康度评估（Fisher 熵 / THS 等）
- 梯度流强度监控（检测消失/爆炸）
- 有丝分裂分化追踪（DHI/CKA/梯度分化度）
- 层间耦合分析（RCC：Forward Gain / Backward Transfer / IO Corr）

注意：
- 本项目默认单机单卡；这些工具不包含 DDP 同步逻辑。
- 监控工具以“可选集成”为原则：不影响主训练流程，可按需启用。
"""

from .topology_metrics import TopologyMetricsCalculator
from .gradient_flow import GradientFlowMonitor
from .mitosis_tracker import MitosisTracker
from .rcc_analyzer import LayerCouplingAnalyzer

__all__ = [
    "TopologyMetricsCalculator",
    "GradientFlowMonitor",
    "MitosisTracker",
    "LayerCouplingAnalyzer",
]


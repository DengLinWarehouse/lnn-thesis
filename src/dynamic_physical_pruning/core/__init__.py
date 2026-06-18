# -*- coding: utf-8 -*-
"""
Dynamic Physical Pruning Core - 核心层实现
================================

三种进化策略的核心层：
1. 神经元级进化 (DPPUnit*)：Filter/Neuron 级别的剪枝与生长
2. 连接级进化 (DPPConnection*)：权重/连接 级别的稀疏化
3. DPPHybrid 双粒度进化 (DPPHybrid*)：同时支持神经元级和连接级

创建日期: 2025-12-25
"""

# 工具类
from .optimizer_utils import OptimizerPatcher
from .importance_evaluator import FisherImportanceEvaluator, ConnectionImportanceEvaluator

# 神经元级进化层
from .dpp_unit_conv import DPPUnitConv2d
from .dpp_unit_linear import DPPUnitLinear
from .dpp_unit_batchnorm import DPPUnitBatchNorm2d
from .dpp_unit_adapter import DPPUnitAdapter

# 连接级进化层
from .dpp_connection_conv import DPPConnectionConv2d
from .dpp_connection_linear import DPPConnectionLinear
from .dpp_connection_batchnorm import DPPConnectionBatchNorm2d
from .dpp_connection_adapter import DPPConnectionAdapter

# DPPHybrid 双粒度进化层
from .dpp_hybrid_conv import DPPHybridConv2d
from .dpp_hybrid_linear import DPPHybridLinear
from .dpp_hybrid_batchnorm import DPPHybridBatchNorm2d
from .dpp_hybrid_adapter import DPPHybridAdapter


__all__ = [
    # 工具类
    'OptimizerPatcher',
    'FisherImportanceEvaluator',
    'ConnectionImportanceEvaluator',
    
    # 神经元级
    'DPPUnitConv2d',
    'DPPUnitLinear',
    'DPPUnitBatchNorm2d',
    'DPPUnitAdapter',
    
    # 连接级
    'DPPConnectionConv2d',
    'DPPConnectionLinear',
    'DPPConnectionBatchNorm2d',
    'DPPConnectionAdapter',
    
    # DPPHybrid 双粒度
    'DPPHybridConv2d',
    'DPPHybridLinear',
    'DPPHybridBatchNorm2d',
    'DPPHybridAdapter',
]

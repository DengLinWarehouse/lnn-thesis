# -*- coding: utf-8 -*-
"""
LNN Core Components - 核心层实现
================================

三种进化策略的核心层：
1. 神经元级进化 (Life*)：Filter/Neuron 级别的剪枝与生长
2. 连接级进化 (SparseLife*)：权重/连接 级别的稀疏化
3. 统一融合进化 (UnifiedLife*)：同时支持神经元级和连接级

创建日期: 2025-12-25
"""

# 工具类
from .optimizer_utils import OptimizerPatcher
from .importance_evaluator import FisherImportanceEvaluator, ConnectionImportanceEvaluator

# 神经元级进化层
from .life_conv import LifeConv2d
from .life_linear import LifeLinear
from .life_batchnorm import LifeBatchNorm2d
from .life_adapter import LifeAdapter

# 连接级进化层
from .sparse_life_conv import SparseLifeConv2d
from .sparse_life_linear import SparseLifeLinear
from .sparse_life_batchnorm import SparseLifeBatchNorm2d
from .sparse_life_adapter import SparseLifeAdapter

# 统一融合进化层
from .unified_life_conv import UnifiedLifeConv2d
from .unified_life_linear import UnifiedLifeLinear
from .unified_life_batchnorm import UnifiedLifeBatchNorm2d
from .unified_life_adapter import UnifiedLifeAdapter


__all__ = [
    # 工具类
    'OptimizerPatcher',
    'FisherImportanceEvaluator',
    'ConnectionImportanceEvaluator',
    
    # 神经元级
    'LifeConv2d',
    'LifeLinear',
    'LifeBatchNorm2d',
    'LifeAdapter',
    
    # 连接级
    'SparseLifeConv2d',
    'SparseLifeLinear',
    'SparseLifeBatchNorm2d',
    'SparseLifeAdapter',
    
    # 统一融合
    'UnifiedLifeConv2d',
    'UnifiedLifeLinear',
    'UnifiedLifeBatchNorm2d',
    'UnifiedLifeAdapter',
]

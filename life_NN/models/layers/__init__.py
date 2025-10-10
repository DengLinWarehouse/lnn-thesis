"""
生命神经网络层模块

本模块包含了LNN的核心组件，按功能进行了模块化拆分：
- life_conv: 生命卷积层（LifeConv2d）
- life_linear: 生命线性层（LifeLinear）  
- life_sequential: 生命层序列容器（LifeSequential）
- accuracy_guided_life_linear: 基于准确率敏感性的生命线性层（AccuracyGuidedLifeLinear）
- accuracy_guided_life_sequential: 准确率指导的生命层顺序容器（AccuracyGuidedLifeSequential）
- branch_aware_life_sequential: 支持分支进化的生命层顺序容器（BranchAwareLifeSequential，v3.0新增）

使用方式：
    from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
    from life_NN.models.layers import AccuracyGuidedLifeLinear, AccuracyGuidedLifeSequential
    from life_NN.models.layers import BranchAwareLifeSequential  # v3.0
"""

from .life_conv import LifeConv2d
from .life_linear import LifeLinear
from .life_sequential import LifeSequential
from .accuracy_guided_life_linear import AccuracyGuidedLifeLinear
from .accuracy_guided_life_sequential import AccuracyGuidedLifeSequential
from .branch_aware_life_sequential import BranchAwareLifeSequential

__all__ = [
    'LifeConv2d', 
    'LifeLinear', 
    'LifeSequential',
    'AccuracyGuidedLifeLinear',
    'AccuracyGuidedLifeSequential',
    'BranchAwareLifeSequential',  # v3.0
]

"""
生命神经网络模型定义

这个模块包含了LNN的核心组件：
- life_layers.py: LifeLinear和LifeSequential等核心层定义
- backbones.py: 各种骨干网络架构（CNN、LSTM、MLP等）
- branch_module.py: 分支进化模块（v3.0新增）

作者：DengLinWarehouse
版本：3.0
"""

# 导入分支进化相关类
try:
    from life_NN.models.branch_module import BranchConfig
    _has_branch = True
except ImportError as e:
    print(f"警告: 无法导入分支进化模块 - {e}")
    BranchConfig = None
    _has_branch = False

__all__ = [
    'BranchConfig',
]


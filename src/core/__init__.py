"""
LNN Core Components - 生命神经网络核心组件
==========================================

本模块提供 LNN (Life Neural Network) 的核心组件，包括：

1. **神经元级物理剪枝层** (LNN 核心)
   - LifeLinear: 支持神经元物理删除/生长的全连接层
   - LifeConv2d: 支持滤波器物理删除/生长的卷积层
   - LifeBatchNorm2d: 自适应批归一化层

2. **连接级物理剪枝层** (LNN 扩展)
   - SparseLifeLinear: 支持连接级物理删除/生长的稀疏全连接层
   - SparseLifeConv2d: 支持连接级物理删除/生长的稀疏卷积层

3. **重要性评估器**
   - FisherImportanceEvaluator: 神经元级 Fisher 信息评估 (在 utils 中)
   - ConnectionImportanceEvaluator: 连接级 Taylor 一阶近似评估
   - ConvConnectionImportanceEvaluator: 卷积层连接评估

4. **进化控制器**
   - EvolutionaryOptimizerWrapper: 统一进化接口
   - SparseEvolutionaryWrapper: 稀疏层级联管理
   - SparseEvolutionController: 单层进化控制

使用示例:
---------
```python
from src.core import (
    # 神经元级剪枝
    LifeLinear, LifeConv2d, LifeBatchNorm2d,
    
    # 连接级剪枝
    SparseLifeLinear, SparseLifeConv2d,
    ConnectionImportanceEvaluator,
    
    # 进化控制
    EvolutionaryOptimizerWrapper,
)

# 创建混合模型
class HybridModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = LifeConv2d(3, 32, 3)           # 神经元级剪枝
        self.fc1 = SparseLifeLinear(32*7*7, 256)    # 连接级剪枝
        self.fc2 = LifeLinear(256, 10)              # 神经元级剪枝

# 创建优化器包装
optimizer = torch.optim.Adam(model.parameters())
wrapper = EvolutionaryOptimizerWrapper(optimizer, model)
wrapper.chain_layers(model.fc1, model.fc2)
wrapper.attach_hooks()

# 训练中进化
stats = wrapper.evolve_all(
    neuron_prune_ratio=0.1,
    connection_prune_ratio=0.1,
)
```

创建日期: 2025-12-16
版本: v2.5 (连接级扩展)
"""

# ============================================================
# 神经元级物理剪枝层 (LNN 核心)
# ============================================================
from .life_linear import LifeLinear
from .life_conv import LifeConv2d
from .life_batchnorm import LifeBatchNorm2d
from .layers import LifeAdapter, LifeResidualBlock

# ============================================================
# 连接级物理剪枝层 (LNN 扩展)
# ============================================================
from .sparse_life_linear import SparseLifeLinear
from .sparse_life_conv import SparseLifeConv2d, ConvConnectionImportanceEvaluator
from .connection_importance import (
    ConnectionImportanceEvaluator,
    SparseEvolutionController,
)

# ============================================================
# 进化控制器
# ============================================================
from .optimizer_wrapper import EvolutionaryOptimizerWrapper
from .sparse_evolutionary_wrapper import SparseEvolutionaryWrapper

# ============================================================
# 优化器工具
# ============================================================
from .optimizer_patch import OptimizerPatcher

# ============================================================
# 扩展组件 (v2.6+)
# ============================================================
# 推理导出
from .sparse_export import (
    SparseModelExporter,
    CSRSparseLinear,
    export_sparse_model,
    load_csr_model,
)

# 高级生长策略
from .growth_strategies import (
    GrowthStrategy,
    RandomGrowthStrategy,
    GradientProjectionStrategy,
    ActivationCorrelationStrategy,
    HybridGrowthStrategy,
    get_growth_strategy,
)

# 连接级 EDHI
from .connection_edhi import (
    ConnectionEDHI,
    ConnectionEDHITracker,
)

# Checkpoint 管理
from .sparse_checkpoint import (
    SparseCheckpointManager,
    save_sparse_checkpoint,
    load_sparse_checkpoint,
)

# Conv-FC 级联
from .flatten_cascade import (
    ConvFCCascadeManager,
    AutoCascadeWrapper,
    setup_conv_fc_cascade,
)

# ============================================================
# 统一进化层 (v2.7+) - 神经元级 + 连接级融合
# ============================================================
from .unified_life_linear import UnifiedLifeLinear
from .unified_life_conv import UnifiedLifeConv2d
from .unified_life_batchnorm import UnifiedLifeBatchNorm2d, UnifiedLifeBatchNorm1d
from .unified_life_adapter import UnifiedLifeAdapter, UnifiedLifeIdentity

# ============================================================
# 公开接口
# ============================================================
__all__ = [
    # 神经元级层
    'LifeLinear',
    'LifeConv2d',
    'LifeBatchNorm2d',
    'LifeAdapter',
    'LifeResidualBlock',
    
    # 连接级层
    'SparseLifeLinear',
    'SparseLifeConv2d',
    
    # 重要性评估器
    'ConnectionImportanceEvaluator',
    'ConvConnectionImportanceEvaluator',
    'SparseEvolutionController',
    
    # 进化控制器
    'EvolutionaryOptimizerWrapper',
    'SparseEvolutionaryWrapper',
    
    # 工具
    'OptimizerPatcher',
    
    # 推理导出 (v2.6+)
    'SparseModelExporter',
    'CSRSparseLinear',
    'export_sparse_model',
    'load_csr_model',
    
    # 生长策略 (v2.6+)
    'GrowthStrategy',
    'RandomGrowthStrategy',
    'GradientProjectionStrategy',
    'ActivationCorrelationStrategy',
    'HybridGrowthStrategy',
    'get_growth_strategy',
    
    # 连接级 EDHI (v2.6+)
    'ConnectionEDHI',
    'ConnectionEDHITracker',
    
    # Checkpoint 管理 (v2.6+)
    'SparseCheckpointManager',
    'save_sparse_checkpoint',
    'load_sparse_checkpoint',
    
    # Conv-FC 级联 (v2.6+)
    'ConvFCCascadeManager',
    'AutoCascadeWrapper',
    'setup_conv_fc_cascade',
    
    # 统一进化层 (v2.7+) - 神经元级 + 连接级融合
    'UnifiedLifeLinear',
    'UnifiedLifeConv2d',
    'UnifiedLifeBatchNorm2d',
    'UnifiedLifeBatchNorm1d',
    'UnifiedLifeAdapter',
    'UnifiedLifeIdentity',
]

# ============================================================
# 版本信息
# ============================================================
__version__ = '2.9.0'
__author__ = 'LNN Research Team'


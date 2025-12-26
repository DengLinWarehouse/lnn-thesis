"""
LNN (Life Neural Network) - 生命神经网络
=========================================

自主研发的动态物理稀疏神经网络框架。

核心创新：
---------
1. **神经元级物理剪枝**：在训练过程中真实删除整个神经元，而非掩码置零
2. **连接级物理剪枝**：进一步细化到单个连接的物理删除
3. **动态生长**：支持训练中添加新神经元和连接
4. **级联同步**：多层结构变化自动传播

模块结构：
---------
- core: 核心层和进化控制器
- models: 预定义的 LNN 模型
- schedulers: 进化调度器
- monitoring: 训练监控工具
- utils: 工具函数
- analysis: 可视化和分析

快速开始：
---------
```python
from src.core import (
    LifeLinear, LifeConv2d,           # 神经元级剪枝
    SparseLifeLinear, SparseLifeConv2d,  # 连接级剪枝
    EvolutionaryOptimizerWrapper,      # 进化控制
)

# 创建模型
model = nn.Sequential(
    SparseLifeLinear(784, 256),
    nn.ReLU(),
    SparseLifeLinear(256, 10),
)

# 创建进化包装器
optimizer = torch.optim.Adam(model.parameters())
wrapper = EvolutionaryOptimizerWrapper(optimizer, model)
wrapper.attach_hooks()

# 训练循环
for epoch in range(epochs):
    train_one_epoch(model, train_loader, optimizer)
    
    if epoch >= 3:
        # 执行进化
        stats = wrapper.evolve_all(
            connection_prune_ratio=0.1,
            connection_grow_ratio=0.05,
        )
        print(f"Pruned: {stats['connection_pruned']}, Grown: {stats['connection_grown']}")
```

版本: 2.5.0
日期: 2025-12-16
"""

__version__ = '2.5.0'
__author__ = 'LNN Research Team'

# 便捷导入
from src.core import (
    # 神经元级层
    LifeLinear,
    LifeConv2d,
    LifeBatchNorm2d,
    
    # 连接级层
    SparseLifeLinear,
    SparseLifeConv2d,
    
    # 评估器
    ConnectionImportanceEvaluator,
    ConvConnectionImportanceEvaluator,
    
    # 控制器
    EvolutionaryOptimizerWrapper,
    SparseEvolutionaryWrapper,
    SparseEvolutionController,
)

__all__ = [
    'LifeLinear',
    'LifeConv2d',
    'LifeBatchNorm2d',
    'SparseLifeLinear',
    'SparseLifeConv2d',
    'ConnectionImportanceEvaluator',
    'ConvConnectionImportanceEvaluator',
    'EvolutionaryOptimizerWrapper',
    'SparseEvolutionaryWrapper',
    'SparseEvolutionController',
]


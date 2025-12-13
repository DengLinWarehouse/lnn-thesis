# 快速入门指南

5分钟上手 LNN！

## 安装

```bash
pip install torch  # 如果尚未安装
pip install -e .   # 从源码安装 LNN
```

## 你的第一个稀疏模型

### 步骤 1: 导入 LNN

```python
import torch
import torch.nn as nn
from lnn import LifeLinear, EvolutionaryOptimizer
```

### 步骤 2: 创建模型

将 `nn.Linear` 替换为 `LifeLinear`:

```python
class SparseMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer1 = LifeLinear(784, 256)
        self.relu = nn.ReLU()
        self.layer2 = LifeLinear(256, 10)
    
    def forward(self, x):
        x = x.flatten(1)
        x = self.relu(self.layer1(x))
        return self.layer2(x)

model = SparseMLP()
```

### 步骤 3: 设置优化器

使用 `EvolutionaryOptimizer` 包装你的优化器:

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
evo = EvolutionaryOptimizer(optimizer, model)

# 重要: 定义层依赖关系
evo.chain_layers(model.layer1, model.layer2)
```

### 步骤 4: 带剪枝训练

```python
for epoch in range(100):
    # 正常训练循环
    for x, y in dataloader:
        evo.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        evo.step()
    
    # 每 10 个 epoch 剪枝一次
    if epoch % 10 == 0 and epoch > 20:
        evo.attach_hooks()
        # 再运行一个 epoch 以收集 Fisher 分数
        # ...
        stats = evo.prune_global(prune_ratio=0.1)
        print(f"剪枝了 {stats['total_pruned']} 个神经元")
        evo.detach_hooks()
```

## 下一步

- [核心概念](../concepts/overview-zh.md) - 了解 LNN 的工作原理
- [API 参考](../api_reference/modules-zh.md) - 详细的 API 文档
- [示例](../../examples/) - 更多完整示例


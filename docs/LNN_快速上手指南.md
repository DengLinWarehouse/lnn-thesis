# LNN 快速上手指南 (Quick Start Guide)

**版本:** 2.3 (Stable)
**日期:** 2025-11-29

---

## 1. 环境准备

```bash
# 1. 创建环境
conda create -n life_nn python=3.9
conda activate life_nn

# 2. 安装依赖
pip install torch torchvision tqdm numpy
```

## 2. 项目结构

```
src/
  core/             # 核心算子 (LifeLinear, LifeConv2d, LifeBatchNorm) & 优化器包装器
  models/           # 模型定义 (LifeVGG, LifeResNet)
  utils/            # 工具函数 (Fisher Evaluator)
experiments/        # 训练脚本 (CIFAR-10)
docs/               # 技术文档
```

## 3. 运行实验

### 3.1 验证 VGG (简单模式)
用于测试基础算子和优化器迁移的稳定性。

```bash
# 在项目根目录下运行
python experiments/phase2_cifar/train_vgg_evolution.py
```
*   **预期:** 训练速度较快，无报错，精度稳步上升。

### 3.2 验证 ResNet (进阶模式)
用于测试复杂的拓扑同步机制 (Branching & Merging)。

```bash
# 在项目根目录下运行
python experiments/phase2_cifar/train_resnet_evolution.py
```
*   **预期:**
    *   启动参数量 ~11M。
    *   训练初期参数量可能会大幅下降 (由于激进剪枝)，随后在震荡中寻找平衡点。
    *   测试精度在初期可能波动，随后稳步上升 (>65% after 5 epochs)。

## 4. 核心代码片段示例

### 定义一个可进化的层
```python
from src.core.life_conv import LifeConv2d

# 像使用 nn.Conv2d 一样使用它
conv = LifeConv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
```

### 包装优化器以支持进化
```python
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

model = LifeResNet(...)
optimizer = torch.optim.SGD(model.parameters(), ...)

# 1. 包装
evo_wrapper = EvolutionaryOptimizerWrapper(optimizer, model)

# 2. 建立依赖链 (至关重要!)
model.build_chain(evo_wrapper)

# 3. 训练循环中调用
# ... loss.backward() ...
# ... optimizer.step() ...

# 4. 执行手术 (Surgery)
evo_wrapper.prune_global(prune_ratio=0.1)
evo_wrapper.grow_global(grow_ratio=0.1)
```

## 5. 常见问题 (FAQ)

*   **Q: 参数量为什么突然减少了很多？**
    *   A: 这是正常的。LNN 会自动剪除不重要的神经元。如果剪枝过快导致精度下降太多，请在配置文件中降低 `prune_rate` (推荐 0.05 - 0.1)。
*   **Q: 为什么训练初期 Loss 会有尖峰？**
    *   A: 网络结构的剧烈变化（手术）打破了原本的平衡。通常在几个 Batch 后会快速恢复（愈合）。
*   **Q: 为什么报错 `ModuleNotFoundError`？**
    *   A: 请确保在项目根目录下运行脚本，或者将项目根目录添加到 `PYTHONPATH`。

---
**Happy Evolving!**

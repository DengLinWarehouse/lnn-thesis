# Dynamic Physical Pruning Core

Dynamic Physical Pruning Core 是面向神经网络动态物理剪枝的通用核心仓库。它保留已经验证有价值的方法论与最新实现，去除了数据集、前端演示、论文过程材料、历史旧入口和项目特定脚本；原研究工程来源与取舍见迁移说明文档。

## 核心能力

- **Filter / Neuron 级动态物理剪枝**：以 Fisher 重要性为依据，物理删除和 Mitosis 生长输出通道。
- **Connection 级动态物理稀疏**：以 Taylor 一阶近似 `|w * grad|` 评估连接重要性，物理删除和生长权重连接。
- **DPPHybrid 双粒度进化**：在同一网络中结合连接级剪枝、预算化定向灭活、严格被动死亡和 Filter 生长。
- **三阶段调度策略**：Warmup / Exploration / Convergence / Finetuning，避免结构搜索过早或过激。
- **自动超参数优化**：基于 Optuna 的搜索空间、配置合并、ConfigValidator 预检、断点续跑和 trial 级审计报告。
- **实验记录与监控**：拓扑指标、梯度流、Mitosis 跟踪、进化事件记录与可视化工具。

## 目录结构

```text
DynamicPhysicalPruningCore/
├── src/dynamic_physical_pruning/   # 可安装 Python 包
│   ├── core/                       # 可进化层与优化器状态迁移
│   ├── blocks/                     # ResNet Bottleneck 示例块
│   ├── networks/                   # 三类 ResNet 参考实现
│   ├── schedulers/                 # 三阶段进化调度
│   ├── monitoring/                 # 梯度/拓扑/有丝分裂监控
│   ├── training/                   # 通用训练辅助与数据收集
│   └── visualization/              # 结果可视化
├── configs/                        # 通用配置模板与 HPO 搜索空间
├── docs/                           # 重新整理后的核心文档
├── examples/                       # 最小使用示例
└── tests/                          # 核心 smoke tests
```

## 快速安装

```bash
cd <CORE_ROOT>
pip install -e .
```

## 最小使用示例

```python
import torch
from dynamic_physical_pruning import DPPHybridResNet50

model = DPPHybridResNet50(num_classes=3, in_channels=3)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
model.attach_importance_hooks()

x = torch.randn(2, 3, 224, 224)
y = model(x)
loss = y.mean()
loss.backward()

stats = model.evolve(
    optimizer,
    connection_prune_ratio=0.05,
    connection_grow_ratio=0.02,
    filter_grow_ratio=0.05,
    target_filter_ratio=0.03,
    target_prune_intensity=0.9,
)
print(stats)
```

## 重要边界

动态物理剪枝不是 ResNet 专属技术。只要网络满足以下条件，就可以应用：

1. 层之间的维度变更可以被级联同步；
2. 结构变化后优化器状态可以迁移；
3. 训练过程能提供可靠的重要性信号；
4. 有 warmup、保护阈值和 cooldown，避免结构雪崩；
5. 对部署收益有清晰口径：Filter 级缩小更容易带来真实加速，Connection 级稀疏若仍构造 dense tensor，则主要体现参数/连接压缩。

## 文档入口

- `docs/concepts/dynamic_physical_pruning.md`：动态物理剪枝方法论
- `docs/concepts/three_strategies.md`：三类模型策略
- `docs/concepts/three_phase_scheduler.md`：三阶段调度策略
- `docs/concepts/auto_hpo.md`：自动超参数优化
- `docs/guides/migration_from_research_repo.md`：从研究工程到核心库的整理说明
- `docs/guides/apply_to_new_model.md`：如何迁移到新的神经网络

## 下游 ImageFolder 训练示例

```bash
python examples/image_folder_dpp_hybrid_training.py --data-root /path/to/image_folder --epochs 1 --batch-size 4
```

该示例演示下游应用如何通过 `DPPHybridResNet50`、`ConfigLoader`、`AdaptiveEvolutionScheduler` 和 `DynamicPruningTrainer` 接入 Core；数据目录需符合 `torchvision.datasets.ImageFolder` 约定。

## AutoHPO 最小运行

```bash
python examples/hpo_with_custom_objective.py
```

示例使用 fake objective，不依赖真实数据集；运行后会在 `experiments/hpo_demo/` 下写出 `hpo_summary.json`、`hpo_report.md`、`trials.jsonl` 和每个 trial 的配置/校验/结果审计文件。

## 验证

```bash
pytest
```

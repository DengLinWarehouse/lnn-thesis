# LNN 实验操作指南 (Experiment User Guide)

本文档旨在帮助用户快速复现 LNN 项目的核心实验，包括监控模块验证、有丝分裂验证、RCC 分析以及与基线的对比实验。

## 环境准备

确保已安装项目依赖（建议使用 Conda 环境）：

```bash
conda activate life_nn
pip install -r requirements.txt
```

---

## 实验一：Phase 1 基础监控模块验证

**目标**：验证 Fisher 信息计算、梯度流监控、拓扑指标计算是否正常工作。
**数据集**：MNIST (自动下载)
**模型**：LifeMLP (简单多层感知机)

```bash
python experiments/phase1_monitoring_example.py
```

**预期结果**：
- 控制台输出每一层的 Fisher 熵、梯度流均值。
- `experiments/phase1_test/` 目录下生成训练日志和可视化图表。

---

## 实验二：Phase 2 有丝分裂与分化验证

**目标**：验证 "Fisher-guided Mitosis" 机制，观察新分裂的神经元是否能成功分化。
**数据集**：MNIST
**模型**：LifeMLP

```bash
python experiments/phase2_mitosis_example.py
```

**关键机制**：
- 启用 `MitosisTracker`。
- 观察控制台输出的 "Differentiation Health Index (DHI)"。
- **正交噪声注入**：确保子神经元在几何空间上分离。

**预期结果**：
- 随着 Epoch 增加，Cosine Similarity 应该下降（分化成功）。
- 生成 `differentiation_metrics.png` 展示分化趋势。

---

## 实验三：Phase 3 RCC 层间耦合分析 (核心)

**目标**：在深层网络 (ResNet-18) 上验证 LNN 的稳定性，使用 RCC 分析层间信息流。
**数据集**：CIFAR-10 (自动下载)
**模型**：LifeResNet-18

```bash
python experiments/phase3_rcc_example.py
```

**关键机制**：
- **LifeResNet**：支持动态物理剪枝/生长的 ResNet 变体。
- **LayerCouplingAnalyzer (RCC)**：实时监控 Forward Gain, Backward Transfer, IO Correlation。
- **AdaptiveEvolutionScheduler**：三阶段自适应调度（探索 -> 收敛 -> 微调）。

**预期结果**：
- 控制台定期打印 RCC 报告，显示各层状态 (Healthy/Redundant/Low Flow)。
- 训练结束后生成 `triple_metrics.png` (Loss/Entropy/THS) 和 `param_evolution.png` (参数量变化)。
- 最终参数量应显著低于初始值 (~50% 压缩)。

---

## 实验四：基线对比实验 (Baseline Comparison)

**目标**：生成论文所需的对比数据，比较 LNN 与静态网络、传统剪枝的性能。
**数据集**：CIFAR-10

```bash
python experiments/baseline_comparison.py
```

**包含内容**：
1.  **Static Baseline**: 标准 ResNet-18 训练 (30 Epochs)。
2.  **Pruning Baseline**: 迭代 L1 非结构化剪枝。
3.  **Plotting**: 读取 Phase 3 的 LNN 日志，与上述两个基线对比。

**预期结果**：
- `experiments/baseline/comparison_result.png`：包含三张子图（准确率对比、参数量对比、Pareto 前沿）。
- 证明 LNN 在大幅减少物理参数的同时，保持了合理的精度。

---

## 常见问题 (FAQ)

**Q: 为什么 Phase 3 训练初期参数量波动很大？**
A: 这是 "Exploration Phase" 的预期行为。调度器设置了较高的生长率和剪枝率，让网络探索不同的拓扑结构。

**Q: 为什么 LNN 的精度比 Static Baseline 低？**
A: 动态物理手术会破坏优化器的动量状态，导致训练不稳定性。这是一个权衡（Trade-off）：我们牺牲了一定的精度以换取显著的物理参数压缩和自适应能力。可以通过微调（Fine-tuning）来缓解。

**Q: Windows 下出现多进程错误？**
A: 已在代码中设置 `num_workers=0` 以兼容 Windows。如果在 Linux 上运行，可手动修改 `get_cifar_loaders` 中的 `num_workers` 以提高速度。


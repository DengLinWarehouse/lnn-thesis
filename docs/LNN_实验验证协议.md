# LNN 实验验证协议
**—— 验证物理稀疏化有效性的标准流程**

**适用版本：** LNN Academic v2.3
**文档状态：** Released

---

## 1. 实验目标

本协议旨在规范化 LNN (Life Neural Network) 的实验流程，确保实验结果的可复现性和科学性。核心验证目标包括：
1.  **拓扑适应性 (Topology Adaptation):** 验证网络能否根据数据分布自动调整层宽。
2.  **参数效率 (Parameter Efficiency):** 验证在相同参数量下，动态稀疏网络的性能是否优于静态网络。
3.  **优化稳定性 (Optimization Stability):** 验证在物理“手术”过程中，Loss 是否发生剧烈震荡。

---

## 2. 基准环境 (Benchmark Environment)

### 2.1 数据集
*   **MNIST:** 用于快速调试和单元测试 (Quick Sanity Check)。
*   **CIFAR-10:** 主要验证平台。
    *   Input: 32x32x3 RGB
    *   Train: 50k, Test: 10k
    *   Augmentation: RandomCrop(32, 4), RandomHorizontalFlip, Normalize.

### 2.2 基线模型 (Baselines)
1.  **Static VGG-Small:** 静态结构的 VGG，参数量与 LNN 初始/最终参数量对齐。
2.  **Static ResNet-18:** 标准 ResNet-18。

---

## 3. 实验分组与配置

### 3.1 实验组 A: 机制验证 (Sanity Check)
*   **目标:** 验证剪枝和生长逻辑是否工作，Optimizer State 是否正确迁移。
*   **模型:** `LifeVGG` (Small)
*   **配置:**
    *   `epochs`: 5
    *   `surgery_interval`: 50 steps
    *   `prune_rate`: 0.1
    *   `grow_rate`: 0.1 (Balanced)
*   **预期结果:**
    *   无 Crash。
    *   Loss 曲线无尖峰 (Spike)。
    *   Test Acc 稳步上升。

### 3.2 实验组 B: ResNet 拓扑演化 (Topology Evolution)
*   **目标:** 验证复杂 DAG 结构下的同步机制 (One-to-Many Sync, Adapter Sync)。
*   **模型:** `LifeResNet` (ResNet-18 based)
*   **配置:**
    *   `epochs`: 5-10
    *   `surgery_interval`: 100 steps
    *   `prune_rate`: 0.1
    *   `grow_rate`: 0.1
*   **预期结果 (Updated v2.3):**
    *   **高压缩率:** 初始参数量 ~11M 可能在训练初期迅速下降至 ~1M-4M (取决于数据复杂度)。
    *   **自愈合:** 在经历了大幅剪枝导致的精度下降后，模型应能通过生长和重训练逐步恢复精度 (Acc > 65% @ Epoch 5)。
    *   **参数动态平衡:** 参数量不再单调增加，而是呈现波动或稳定状态。

---

## 4. 数据记录规范 (Metrics & Logging)

实验脚本必须记录以下 CSV 格式日志：

| 字段名 | 描述 |
| :--- | :--- |
| `Epoch` | 当前 Epoch |
| `Step` | 当前 Global Step |
| `Loss` | 当前 Batch Loss |
| `Params` | 当前网络总参数量 (Total Trainable Parameters) |
| `Pruned` | 本次手术剪除的神经元总数 |
| `Grown` | 本次手术新生的神经元总数 |

**可视化要求:**
1.  **Accuracy vs Epoch:** 绘制训练和测试精度曲线。
2.  **Parameters vs Step:** 绘制参数量随时间的演化曲线 (检测参数爆炸或坍缩)。
3.  **Prune/Grow Count:** 绘制每次手术的变动数量。

---

## 5. 成功标准 (Success Criteria)

1.  **功能性:** 代码在 ResNet-18 上连续运行 10 Epoch 无报错。
2.  **收敛性:** 最终 Test Acc > 80% (CIFAR-10)。
3.  **稀疏性:** 模型能在训练过程中自动发现并维持一个低参数量的有效子网络 (e.g. < 5M Params for ResNet-18 on CIFAR-10)。

---

## 6. 故障排查指南 (Troubleshooting)

*   **Error: `running_mean size mismatch`**: 检查 `EvolutionaryOptimizerWrapper` 是否正确注册了 BN 层 (`register_bn`)。
*   **Error: `expected input ... to have X channels, but got Y`**: 检查 One-to-Many 依赖链。是否一个 Master 对应了多个 Successors (如 ResNet 的 Conv 和 Adapter)，且所有 Successors 都同步生长了？
*   **现象: 参数只增不减 (Pruned=0)**: 这是 Fisher Score 数值下溢导致的死锁。请确认 `optimizer_wrapper.py` 中是否已启用噪声扰动 (`noise = torch.rand_like...`)。
*   **Error: `mat1 and mat2 shapes cannot be multiplied`**: 通常发生在全连接层。请检查 `optimizer_wrapper.py` 是否正确导入了 `LifeLinear` 类 (应为 `src.core.life_linear`)，否则 `isinstance` 检查会失败，导致全连接层未同步。

## 实验配置清单（`src/configs/experiments/`）

本页用于把“每个实验配置文件的用途”固定下来，方便复现实验、写论文与后续扩展。

> 说明：所有实验配置都应继承 `src/configs/_base_/default.yaml`，并通过 `_base_` 组合模型模板与进化策略模板。

---

## 对照组与主实验

- **`filter_evolution.yaml`**
  - **策略**：Life（神经元/Filter 级进化）
  - **用途**：作为神经元级进化基线对照

- **`connection_evolution.yaml`**
  - **策略**：Sparse（连接级进化）
  - **用途**：作为连接级进化基线对照

- **`unified_baseline.yaml`**
  - **策略**：Unified baseline（不启用 Filter-aware）
  - **用途**：作为 Unified 的基线对照，用于与方案A比较

- **`unified_filter_aware.yaml`**
  - **策略**：Unified + Filter-aware（方案A）
  - **用途**：提升被动死亡触发概率，改善 Unified 的压缩-精度权衡
  - **关键参数**：`evolution.filter_aware.importance_weight`（α）

---

## 消融实验（α）

- **`alpha_ablation_03.yaml`**
  - **用途**：α=0.3（偏向连接重要性）

- **`alpha_ablation_07.yaml`**
  - **用途**：α=0.7（偏向 Filter 重要性）

消融执行剧本见：
- `../tutorials/ablation_guide.md`


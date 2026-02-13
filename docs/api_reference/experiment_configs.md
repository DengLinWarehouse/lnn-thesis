## 实验配置清单（`src/configs/experiments/`）

本页用于把"每个实验配置文件的用途"固定下来，方便复现实验、写论文与后续扩展。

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
  - **策略**：Unified baseline（不启用定向灭活）
  - **用途**：作为 Unified 的基线对照

- **`unified_budget_targeted.yaml`**
  - **策略**：Unified + 预算化定向灭活
  - **用途**：通过预算约束下的定向灭活改善 Unified 的压缩-精度权衡
  - **关键参数**：`evolution.budget_targeted.budget_ratio`

---

## 消融实验（budget_ratio）

- **`budget_targeted_ablation_r02.yaml`**
  - **用途**：budget_ratio=0.02（更保守的灭活预算）

- **`budget_targeted_ablation_r10.yaml`**
  - **用途**：budget_ratio=0.10（更激进的灭活预算）

消融执行剧本见：
- `../tutorials/ablation_guide.md`

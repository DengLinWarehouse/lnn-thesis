## 三阶段进化调度：阶段定义、配置字段与实践要点

本页对齐原型项目的明确要求：**避免固定剪枝率**，使用“阶段调度”把结构变化从激进探索过渡到稳定精调。

---

## 1. 三阶段的目标（建议论文表述）

- **Warmup（预热期）**
  - 目的：让网络先收敛到“可用的梯度统计”，避免早期误剪
  - 约束：禁止结构手术（剪枝/生长）

- **Exploration（探索期）**
  - 目的：高频/相对激进的手术，进行拓扑搜索
  - 风险：不稳定，但应可恢复

- **Convergence（收敛期）**
  - 目的：逐步降低手术强度，让结构稳定下来
  - 常用：余弦退火式衰减（或熵门控等）

- **Finetuning/Cooldown（精调期/冷却期）**
  - 目的：停止结构变化，只优化权重以恢复/提升精度

> 说明：本工程配置里通常把 Warmup 与 Cooldown 单独配置，而探索/收敛由 evolution.scheduler 的比例控制。

---

## 2. 配置字段对照（以 `src/configs/_base_/default.yaml` 为准）

### 2.1 预热与冷却

- `training.warmup.enabled`
- `training.warmup.epochs`
- `training.cooldown.enabled`
- `training.cooldown.epochs`

### 2.2 调度器阶段比例

- `evolution.scheduler.type`：建议使用 `adaptive`
- `evolution.scheduler.exploration_ratio`
- `evolution.scheduler.convergence_ratio`

解释：
- 探索期长度 = `epochs * exploration_ratio`
- 收敛期长度 = `epochs * convergence_ratio`
- 精调期长度 = `epochs - warmup - exploration - convergence`（具体取决于实现与 cooldown 设定）

### 2.3 手术强度（剪枝/生长率）

连接级：
- `evolution.pruning.connection_ratio`
- `evolution.growth.connection_ratio`

Filter/神经元级：
- `evolution.pruning.filter_ratio`
- `evolution.growth.filter_ratio`

被动死亡：
- `evolution.passive_death.enabled`
- `evolution.passive_death.threshold`

预算化定向灭活（Budget-targeted）：
- `evolution.budget_targeted.target_filter_ratio`（>0启用，=0禁用）
- `evolution.budget_targeted.budget_ratio`

---

## 3. 实践建议（来自原型经验）

### 3.1 为什么不建议固定剪枝率

固定剪枝率会造成：
- 早期误剪（重要性统计不足）
- 中期过度剪枝（结构持续破坏优化轨迹）
- 后期无法精调（结构仍在变化，精度难恢复）

### 3.2 如何调“探索/收敛/精调”比例

医学影像任务通常建议：
- **更长的精调期**（让模型恢复泛化/稳定性）
- 探索期相对保守（避免雪崩）

### 3.3 手术频率（如果你实现里有 interval/freq 概念）

如果训练代码中支持“每 N 个 epoch/step 手术一次”，建议：
- 探索期可稍高频
- 收敛期逐步降低频率
- 精调期关闭手术

---

## 4. 常见失败模式（阶段相关）

- **Warmup 太短**：重要性不稳定 → 误剪
- **探索期过长 + 强度过高**：结构持续破坏 → 精度难恢复
- **精调期过短**：压缩是完成了，但精度未回升

建议：先把“稳定收敛 + 可复现”跑通，再追求更高压缩比。


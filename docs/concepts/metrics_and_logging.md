## 指标口径与记录规范（Metrics & Logging）

本页的目标是：让你的实验输出**可对比、可复现、可直接写论文**。核心原则是：先统一“指标口径与字段名”，再跑批量实验。

---

## 1. 必须统一的三种“口径”

### 1.1 准确率口径

你需要在论文中明确使用哪一种：

- **验证集准确率（val acc）**：训练过程选择最佳模型最常用
- **测试集准确率（test acc）**：最终对外报告更常用（如果你划分了 test）

建议：本工程若只有 train/val，则以 **best val acc** 作为对比标准；如另有 test，则同时报告 best val 与 test。

### 1.2 压缩口径（必须固定）

至少从以下两种中选一个作为论文主口径（全篇一致）：

- **参数量（Params）**：适用于 Life/Unified 这类“物理改变形状”的策略
- **有效连接数/连接稀疏度（Connections/Sparsity）**：适用于 Sparse/Unified 的连接级稀疏

建议写法：
- 主表使用 “压缩比（×）+ 稀疏度（%）”
- 在附录说明压缩比的定义（如：初始 params / 最终 params）

### 1.3 类别映射口径

基于 `ImageFolder` 的数据集，类名到 id 的映射由目录名排序决定。必须记录：

- `class_to_idx`
- （可选）每类样本数量

否则在不同机器/不同目录命名下可能出现“同一 id 对应不同类别”的隐性错误。

---

## 2. 建议的指标字段（最小集合）

建议每个 epoch 至少记录：

- **训练指标**
  - `train_loss`
  - `train_acc`
- **验证指标**
  - `val_loss`
  - `val_acc`
- **优化相关**
  - `lr`
  - `epoch_time`
  - `memory_used`（如可用）

与默认配置对齐位置：`src/configs/_base_/default.yaml` → `recording.metrics.include`

---

## 3. 进化相关指标（LNN 特有）

建议每个 epoch（或每次手术）记录：

- `connection_sparsity`：连接稀疏度（Sparse/Unified）
- `filter_sparsity`：Filter 稀疏度（Life/Unified）
- `pruned_connections` / `grown_connections`
- `passive_deaths`：被动死亡数量（Unified）

与默认配置对齐位置：`recording.evolution.include`

---

## 4. 图表产出清单（论文友好）

建议至少产出：

- `loss_curve`：train/val loss
- `accuracy_curve`：train/val acc
- `sparsity_curve`：连接/Filter 稀疏度随 epoch
- （可选）Pareto：acc vs compression

见：`tutorials/report_generation.md`

---

## 5. 记录“实验事实”的最小归档包

每个实验目录建议包含：

- 配置快照（最终合并后的 YAML/json）
- 指标记录（逐 epoch）
- 进化事件记录（逐 epoch/逐手术）
- 最佳模型权重（best）
- 关键图表（至少 loss/acc/sparsity）
- `class_to_idx`（写入 summary 或单独 json）

见：`tutorials/report_generation.md`

---

## 6. 常见坑与规避

- **坑：只记录了 acc，没有记录配置快照**  
  - 后果：无法复现、无法解释差异
  - 规避：强制开启 `recording.save_config=true`

- **坑：压缩比口径混用（params vs sparsity）**  
  - 后果：表格不可对比
  - 规避：主口径固定一个，另一个放附录

- **坑：class_to_idx 未记录**  
  - 后果：对比结论不可信
  - 规避：每次实验都把 class_to_idx 写入实验输出


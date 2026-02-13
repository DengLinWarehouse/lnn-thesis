## 配置字段参考（以 `src/configs/_base_/default.yaml` 为准）

本页用于把“论文里写的实验设置”与“YAML 配置字段”一一对齐，避免口径不一致或后期无法复现。

---

## 1. 实验元信息：`experiment.*`

- `experiment.name`：实验名（空值时通常自动生成）
- `experiment.description`：实验描述（建议写一句话说明变更点）
- `experiment.tags`：标签（如 `unified`、`budget_targeted`、`ablation`）
- `experiment.seed`：随机种子（**必须固定并记录**）

---

## 2. 设备与性能：`device.*`

- `device.type`：`auto|cuda|cpu`
- `device.gpu_id`：GPU 编号
- `device.amp`：混合精度（建议作为独立实验因素）
- `device.num_workers`：数据加载线程（Windows 通常建议 0）

---

## 3. 数据：`data.*`

- `data.data_root`：数据根目录（ImageFolder）
- `data.num_classes`：类别数（建议与实际数据集一致）
- `data.batch_size`：批大小
- `data.train_ratio`：训练/验证划分比例（需配合 seed 固定）
- `data.input_size`：输入尺寸（默认 224）
- `data.augmentation.*`：增强开关与幅度（建议固定后再做消融）

**论文建议**：把 `data_root`、类别名与 `class_to_idx` 写入“数据集与预处理”小节。

---

## 4. 模型：`model.*`

- `model.type`：策略与网络类型
  - `FilterLifeResNet50/101`：Life（神经元级）
  - `ConnectionLifeResNet50/101`：Sparse（连接级）
  - `UnifiedLifeResNet50/101`：Unified（统一融合）
- `model.in_channels`：输入通道（RGB=3）
- `model.pretrained`：是否预训练（若启用，需写清楚权重来源与协议）

---

## 5. 训练：`training.*`

- `training.epochs`：训练轮数
- `training.optimizer.*`：优化器类型与参数（lr、weight_decay、betas/momentum）
- `training.scheduler.*`：学习率调度器（cosine/step/plateau/none）
- `training.warmup.*`：预热期（**结构不变**）
- `training.cooldown.*`：冷却/精调期（**结构不变**）
- `training.early_stopping.*`：早停（建议在最终论文实验中保持一致）

---

## 6. 进化：`evolution.*`（论文重点）

### 6.1 是否启用

- `evolution.enabled`

### 6.2 阶段比例（调度器）

- `evolution.scheduler.type`
- `evolution.scheduler.exploration_ratio`
- `evolution.scheduler.convergence_ratio`

配套概念说明见：`../concepts/scheduler_and_phases.md`

### 6.3 剪枝/生长强度

连接级：
- `evolution.pruning.connection_ratio`
- `evolution.growth.connection_ratio`

Filter 级：
- `evolution.pruning.filter_ratio`
- `evolution.growth.filter_ratio`

### 6.4 被动死亡

- `evolution.passive_death.enabled`
- `evolution.passive_death.threshold`

相关分析见：
- `../concepts/unified_evolution_failure_analysis.md`

### 6.5 预算化定向灭活（Budget-targeted）

- `evolution.budget_targeted.target_filter_ratio`（>0启用定向灭活，=0禁用，默认0.05）
- `evolution.budget_targeted.budget_ratio`
- `evolution.budget_targeted.importance_type`

消融执行剧本见：
- `../tutorials/ablation_guide.md`

### 6.6 保护机制（建议固定后再做消融）

- `evolution.protection.acc_drop_threshold`
- `evolution.protection.min_filters`
- `evolution.protection.evolve_stem`
- `evolution.protection.evolve_fc`

---

## 7. 输出与记录：`output.*` 与 `recording.*`

输出：
- `output.save_dir`
- `output.save_best / output.save_last / output.save_interval`
- `output.logging.*`
- `output.visualization.*`

记录：
- `recording.enabled`
- `recording.save_config/save_environment/save_git_info`
- `recording.metrics.*`（建议固定指标名与单位）
- `recording.evolution.*`
- `recording.plots.*`

论文产出建议见：
- `../tutorials/report_generation.md`


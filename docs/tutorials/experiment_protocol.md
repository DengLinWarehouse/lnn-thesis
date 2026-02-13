## 实验复现协议（对齐原型 `LNN_实验操作指南`）

本协议用于保证：你在肺炎影像任务上的实验 **可复现、可对比、可审计**。

---

## 1. 实验分组（建议最少集）

建议至少包含四组：

- **Base（对照组）**：标准 ResNet（不进化）
- **Life（神经元级）**：Filter/通道级物理剪枝/生长
- **Sparse（连接级）**：连接级稀疏化（COO 等）
- **Unified（统一融合）**：连接级 +（被动死亡/保守主动）+ 神经元生长

如要验证统一级改进，额外添加：

- **Unified + 预算化定向灭活（Budget-targeted）**

---

## 2. 统一的复现约束（必须记录）

- **随机种子**：`experiment.seed`
- **数据划分**：训练/验证比例与划分策略（固定 seed）
- **类别映射**：`ImageFolder.class_to_idx`（必须写入实验输出或报告）
- **训练轮数**：`training.epochs`
- **学习率与调度器**：optimizer/scheduler 的全部关键参数
- **进化调度**：探索/收敛/精调比例、warmup/cooldown
- **剪枝/生长率**：连接/Filter 的 prune/grow ratio
- **被动死亡阈值**：严格/宽松/渐进策略

> 原型经验：固定剪枝率容易导致过度剪枝与不稳定，建议使用调度器策略并明确阶段边界。

---

## 3. YAML 复现实验命令模板（推荐）

进入 `src/`，选择一个实验配置：

```bash
python train.py --config configs/experiments/unified_budget_targeted.yaml
```

用命令行覆盖做消融（示例）：

```bash
python train.py --config configs/experiments/unified_budget_targeted.yaml \
  evolution.budget_targeted.budget_ratio=0.02 \
  training.epochs=50
```

---

## 4. 指标与产出清单（建议）

每个实验建议至少产出：

- **最终/最佳准确率**：val/test（以你的评估策略为准）
- **压缩相关指标**
  - 连接稀疏度（Sparse/Unified）
  - Filter 稀疏度（Life/Unified）
  - 参数量变化曲线（如果你记录）
- **训练稳定性**
  - loss/acc 曲线
  - “手术事件”日志（每次剪枝/生长/死亡数量）

论文常用图表建议：

- Base vs Life vs Sparse vs Unified 的准确率曲线对比
- 稀疏度（连接/Filter）随 epoch 演化曲线
- Pareto：精度 vs 压缩比（或参数量）

---

## 5. 常见失败与排查顺序（对齐原型经验）

1. **维度不匹配（ResNet 残差相加失败 / BN shape mismatch）**
2. **优化器状态未正确迁移（step 时崩溃或精度突然塌陷）**
3. **进化过于激进（剪枝率过高、手术过频）**
4. **被动死亡阈值不当导致雪崩**
5. **重要性 EMA 更新太慢导致误剪**

建议把每次失败的“日志片段 + 配置快照 + 修复结论”同步记录到：

- `docs/问题记录与解决方案.md`


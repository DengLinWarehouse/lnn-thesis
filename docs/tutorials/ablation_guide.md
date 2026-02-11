## 消融实验指南（Ablation Guide）

本指南把“你真正需要写进论文的消融实验”整理为可执行的配置维度与运行方式，目标是：

- 每个消融点都有 **明确的配置字段** 与 **对照组**
- 每次运行都能产出可写论文的表格/图

> 建议所有消融都通过 `src/train.py --config ... key=value` 完成，并把覆盖参数写入实验记录。

---

## 1. 最小消融矩阵（建议从这里开始）

### 1.1 统一进化（Unified）相关

- **A1：Filter-aware（方案A）是否启用**
  - 对照：`enabled=false`
  - 实验：`enabled=true`

- **A2：α（Filter-aware 的权重）**
  - 典型：0.3 / 0.5 / 0.7

- **A3：被动死亡阈值**
  - 严格：0.0
  - 宽松：0.05（风险：雪崩）
  - 可选：渐进阈值（如果你实现了）

### 1.2 调度与阶段相关

- **B1：warmup 长度**
  - 典型：3 / 5 / 8

- **B2：探索/收敛比例**
  - 典型：探索 0.2~0.4、收敛 0.4~0.6
  - 医学影像通常建议更长精调期（收敛后留足 epochs）

### 1.3 强度相关

- **C1：连接剪枝率**
  - 典型：0.05 / 0.10 / 0.15

- **C2：连接生长率**
  - 典型：0.02 / 0.05 / 0.08
  - 经验：生长率通常不要超过剪枝率的 0.7（否则网络容易膨胀）

---

## 2. 推荐消融执行顺序（避免指数爆炸）

建议按下面顺序逐层增加自由度：

1. Base（不进化）跑通
2. Life（神经元级）跑通
3. Sparse（连接级）跑通
4. Unified baseline（严格被动死亡，filter-aware 关闭）
5. Unified + Filter-aware（方案A）
6. 只在 Unified + Filter-aware 稳定后，才尝试“阈值放宽/渐进阈值”

---

## 3. 命令模板（示例）

在 `src/` 目录执行：

### 3.1 α 消融

```bash
python train.py --config configs/experiments/unified_filter_aware.yaml \
  evolution.filter_aware.importance_weight=0.3

python train.py --config configs/experiments/unified_filter_aware.yaml \
  evolution.filter_aware.importance_weight=0.7
```

### 3.2 被动死亡阈值消融

```bash
python train.py --config configs/experiments/unified_baseline.yaml \
  evolution.passive_death.threshold=0.0

python train.py --config configs/experiments/unified_baseline.yaml \
  evolution.passive_death.threshold=0.05
```

### 3.3 剪枝率/生长率消融

```bash
python train.py --config configs/experiments/unified_filter_aware.yaml \
  evolution.pruning.connection_ratio=0.05 \
  evolution.growth.connection_ratio=0.02
```

---

## 4. 每个消融必须记录的指标（建议）

至少记录：

- 最佳验证准确率（或测试准确率）
- 最终连接稀疏度（Sparse/Unified）
- 最终 Filter 稀疏度（Life/Unified）
- 压缩比（参数量或有效连接数口径需统一）
- 训练耗时（可选，但对工程化价值有帮助）

建议配套图：

- acc 曲线对比
- sparsity 曲线对比
- Pareto（acc vs 压缩比）


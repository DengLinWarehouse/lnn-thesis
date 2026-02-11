## 策略定义与术语口径（Base / Life / Sparse / Unified / Filter-aware）

本页用于统一“策略名称 → 进化粒度 → 论文表述 → 配置与运行方式”，避免同一术语在不同章节出现含义漂移。

---

## 1. Base（对照组：不进化）

- **定义**：标准 ResNet 训练，不进行任何结构进化
- **论文表述建议**：Baseline / Dense ResNet
- **用途**：提供精度上界与收敛曲线对照

---

## 2. Life（神经元级 / Filter 级物理进化）

- **定义**：以 Filter/通道（或神经元）为粒度进行物理剪枝/生长
- **特点**：
  - 会真实改变卷积层 `out_channels`（结构化变化明显）
  - 对硬件部署更友好（结构化）
- **论文表述建议**：Neuron/Filter-level Physical Evolution

**配置入口（推荐）**：
- `src/configs/experiments/filter_evolution.yaml`

---

## 3. Sparse（连接级 / Weight 级物理稀疏）

- **定义**：以单个连接/权重为粒度做剪枝与生长（COO 等稀疏存储）
- **特点**：
  - 通常不改变 Filter 数量（或改变很小），主要改变有效连接数
  - 压缩比往往更高，但稀疏算子效率与实现复杂度更高
- **论文表述建议**：Connection-level Physical Pruning/Growth

**配置入口（推荐）**：
- `src/configs/experiments/connection_evolution.yaml`

---

## 4. Unified（统一融合：双粒度协同进化）

- **定义**：连接级为主的进化 +（可选）被动死亡/保守主动 Filter 剪枝 + Filter 生长（恢复容量）
- **关键挑战**：
  - “严格被动死亡（0连接才死）”在大卷积上存在概率陷阱
  - 阈值放宽又可能引发雪崩效应
- **论文表述建议**：Unified Dual-granularity Evolution

**配置入口（推荐）**：
- `src/configs/experiments/unified_baseline.yaml`

对应分析：
- `concepts/unified_evolution_failure_analysis.md`

---

## 5. Filter-aware（方案A：Filter 感知的连接剪枝）

- **定义**：对 Unified 的连接剪枝做“Filter 感知”调整，让弱 Filter 的连接更易被剪，从而更可能触发被动死亡
- **论文表述建议**：Filter-aware Connection Pruning (Solution A)

**配置入口（推荐）**：
- `src/configs/experiments/unified_filter_aware.yaml`
- α 消融：
  - `src/configs/experiments/alpha_ablation_03.yaml`
  - `src/configs/experiments/alpha_ablation_07.yaml`

---

## 6. 论文中建议固定的命名与缩写

建议在论文首次出现处写清楚缩写：

- Base
- Life
- Sparse
- Unified
- Unified+FA（Filter-aware）

并在实验表格的 Strategy 列中沿用相同名称，避免读者混淆。


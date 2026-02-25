# LNN 统一进化问题诊断与解决方案（v2 权威版）

> **本文档合并自：**
> - `审计报告_统一进化与物理稀疏实现审计.md`（口径纠偏 + 改进路线）
> - `LNN_统一进化效果不佳根因分析与改进方案.md`（根因分析 + 方案设计）
>
> 旧版文档已归档至 `docs/archive/`，不再维护。**本文档为唯一权威参考。**

**版本:** v2.0
**创建日期:** 2026-02-13
**基于版本:** 根因分析 v1.0 (2026-01-18) + 审计报告 (2026-02-13)
**状态:** 权威技术分析文档

---

## 目录

- [第一部分：问题陈述与实验现象](#第一部分问题陈述与实验现象)
- [第二部分：根因分析](#第二部分根因分析)
- [第三部分：文档口径勘误](#第三部分文档口径勘误)
- [第四部分：改进方案演化路线](#第四部分改进方案演化路线)
- [第五部分：方案A' 设计规格（最终采纳）](#第五部分方案a-设计规格最终采纳)
- [第六部分：代码实现审计](#第六部分代码实现审计)
- [第七部分：消融实验计划](#第七部分消融实验计划)
- [附录](#附录)

---

## 第一部分：问题陈述与实验现象

### 1.1 实验结果对比

| 策略 | 最佳准确率 | 压缩比 | 连接稀疏度 | Filter稀疏度 | 综合评价 |
|:-----|:----------|:-------|:----------|:------------|:---------|
| **神经元级 (Life)** | 96.9% | ~10x | 0% | ~90% | ⭐⭐⭐⭐ |
| **连接级 (Sparse)** | **98.2%** | **~12x** | ~92% | 0% | ⭐⭐⭐⭐⭐ |
| **统一级 (Unified)** | 94.6% | ~7.6x | ~87% | ~0% | ⭐⭐⭐ |

### 1.2 核心矛盾

**理论预期**：统一级进化应该是最优的，因为它结合了两种策略的优势——连接级的细粒度压缩 + 神经元级的结构缩减。

**实际结果**：统一级进化效果最差，甚至不如单独的神经元级进化。

### 1.3 矛盾的本质（一句话概括）

> LNN 协同原则要求"只有当 Filter 的**全部**连接死亡才能删除该 Filter"，但在大卷积层中，这一事件的概率在数学上**无限趋近于零**，导致神经元级进化形同虚设，统一进化退化为"更复杂、更低效的纯连接级进化"。

---

## 第二部分：根因分析

### 2.1 原因一：被动死亡机制的概率陷阱

#### 数学模型

设一个卷积层有 $C_{out}$ 个 Filter，每个 Filter 有 $K = C_{in} \times k_h \times k_w$ 个连接。

LNN 协同原则要求：只有当 Filter 的**所有**连接都被剪除时，才能删除该 Filter（被动死亡）。

假设连接剪枝在所有连接上近似独立均匀分布，单连接被剪概率为 $q$：

$$P(\text{Filter 被动死亡}) = q^K$$

> ⚠️ **口径提醒**：这里的 $q$ 指"**单条连接被剪掉的概率**"（剪枝率），不是"被保留概率"。若误用保留概率 $(1-q)$ 代入，会得到完全相反的结论——这是 v1.0 文档中曾出现的口径错误，已修正。

#### 数值分析

以 ResNet-50 Stage3 的 3×3 卷积为例：
- $C_{in} = 256$, $k_h = k_w = 3$
- $K = 256 \times 3 \times 3 = 2304$

| 剪枝率 $q$ | $P(\text{Filter死亡})$ | 预期死亡Filter数（共256个） |
|:-----------|:-----------------------|:---------------------------|
| 5% | $0.05^{2304} \approx 10^{-3000}$ | 0 |
| 10% | $0.10^{2304} \approx 10^{-2304}$ | 0 |
| 15% | $0.15^{2304} \approx 10^{-1896}$ | 0 |
| 50% | $0.50^{2304} \approx 10^{-693}$ | 0 |

**结论**：在严格模式（`death_threshold=0`）下，被动死亡的概率在数学上**无限趋近于零**。

#### 两难困境

| 模式 | 设置 | 结果 |
|:-----|:-----|:-----|
| **严格模式** | `death_threshold=0` | 被动死亡**永不触发**，Filter数量不减少 |
| **宽松模式** | `death_threshold=0.05` | **雪崩效应**，大量Filter同时死亡导致训练崩溃 |

### 2.2 原因二：全局重要性剪枝的涌现均匀分布

#### 当前实现分析

```python
# unified_life_conv.py prune_connections()
def prune_connections(self, optimizer, prune_ratio=0.1):
    importance = self.get_connection_importance()
    # 完全基于全局重要性剪枝：删除重要性最低的连接
    threshold = torch.topk(importance, n_prune, largest=False).values.max()
    keep_mask = importance > threshold
```

**澄清**：当前实现**已经是在针对低价值连接做剪枝**（按全局重要性排序，删除最不重要的连接），并非随机或均匀剪枝。

**真正的问题**：由于卷积核权重在 Filter 之间的分布通常是**近似同质的**（同分布初始化 + 同分布梯度更新），全局重要性最低的连接天然地**分散在所有 Filter 上**——这是一个涌现现象，而非算法设计缺陷。类比来说：拔掉全校最白的 10% 头发，由于每个人都有一些白头发，拔完后每个人都少了大约 10%，但没有任何一个人变秃。

#### 期望 vs 涌现的实际分布

```
期望的剪枝分布（有利于被动死亡）:
┌─────────────────────────────────────────────────────────┐
│ Filter 1: ■■■■■■■■■■■■■■■■■■■■ (20个连接，全部保留)    │
│ Filter 2: □□□□□□□□□□□□□□□□□□□□ (20个连接，全部剪除) ← 死亡 │
│ Filter 3: ■■■■■■■■■■■■■■■■■■■■ (20个连接，全部保留)    │
└─────────────────────────────────────────────────────────┘

涌现的实际分布（全局重要性剪枝的自然结果）:
┌─────────────────────────────────────────────────────────┐
│ Filter 1: ■■■■■■■■■■■■■■■□□□□□ (保留15，剪除5)        │
│ Filter 2: ■■■■■■■■■■■■■■□□□□□□ (保留14，剪除6)        │
│ Filter 3: ■■■■■■■■■■■■■■■■■□□□ (保留17，剪除3)        │
└─────────────────────────────────────────────────────────┘
↑ 低重要性连接均匀分布在所有Filter上，没有Filter触发被动死亡
```

**关键洞见**：这不是算法没有"瞄准"低价值连接——它确实在删除最不重要的连接。问题在于"最不重要的连接"这个集合本身就均匀分布在所有 Filter 上，因此全局重要性剪枝无法产生"集中清零某个 Filter"的效果。这正是方案A'（Budget Targeted）引入"按 Filter 分组、差异化剪枝率"的根本动机。

### 2.3 原因三：主动 Filter 剪枝被完全禁用

为遵循 LNN 协同原则，`unified_life_conv.py` 的 `evolve()` 中主动 Filter 剪枝代码被注释：

```python
# 3. 主动Filter剪枝 - 已禁用（违反LNN协同原则）
stats['pruned_filters_active'] = 0  # 始终为0
```

**连锁效应**：
1. Filter 数量几乎不减少
2. Filter 生长机制从不触发（依赖被动死亡数量）
3. 整个神经元级进化机制**形同虚设**

### 2.4 原因四：参数空间的不对称性

```
ResNet-50 参数分布：
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
总参数量: ~23.5M

连接级可优化参数:
  • 所有卷积权重: ~23.4M
  • 可稀疏化比例: 理论上可达 95%+

神经元级可优化维度:
  • 所有可进化Filter数: ~960 (Bottleneck中间通道)
  • 每个Filter约等价于: 23.4M / 960 ≈ 24375 个连接

优化自由度比:
  连接级 : 神经元级 ≈ 24500 : 1
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
```

连接级进化拥有 **24500 倍**于神经元级的优化自由度，这解释了为什么纯连接级进化效果最好——它有足够的自由度找到好的稀疏子网络。

### 2.5 因果链总结

```
┌─────────────────────────────────────────────────────────────────────┐
│                      统一进化失效的因果链                            │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  LNN协同原则要求         被动死亡概率                                │
│  "只有所有连接都    →    在数学上为零    →    Filter数量不减少       │
│   死亡才能删除"          (q^K → 0)                                  │
│                                                                     │
│        ↓                                                            │
│                                                                     │
│  主动Filter剪枝          神经元级进化         统一进化退化为         │
│  被完全禁用        →     形同虚设       →     纯连接级进化          │
│                                               (但更复杂、更低效)     │
│                                                                     │
│        ↓                                                            │
│                                                                     │
│  额外的代码复杂度        更多的超参数          最终效果              │
│  和计算开销        →     调优难度       →     不如纯连接级进化       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘
```

---

## 第三部分：文档口径勘误

以下口径错误已在 v1.0 文档中被识别并纠正，此处记录以便追溯。

### 3.1 被动死亡概率公式写错

**原始错误**：把"保留概率 0.89"当作"全部被剪概率"的幂，写成 `0.89^2304`。

**修正口径**：若单连接被剪概率为 $q$（例如 0.11），则：
$$P(\text{Filter 全部连接被剪}) = q^K, \quad K = C_{in} \times k^2$$

**影响范围**：`论文任务计划表.md`、`docs/问题记录与解决方案.md` 中的同类段落。

### 3.2 "物理剪枝必然降低内存/加速训练"的口径过度承诺

**你必须在论文/README 里说清楚的三句话：**

1. **连接级稀疏（Sparse/Unified）不等于训练加速**：当前实现在 `forward()` 中重建稠密权重（`_build_dense_weight()`）并调用 `F.conv2d()`，因此训练阶段不必然带来显存/速度下降；其价值主要在"结构演化可追踪 + 最终可压缩/可导出结构"。
2. **可兑现的算力收益主要来自通道维度变小**：当 Filter/通道级物理删除导致 `out_channels`/`in_channels` 真实下降，参数量与稠密卷积 FLOPs 才会同步下降；导出为更小的稠密模型后，推理端更可能获得速度/显存收益。
3. **严格被动死亡存在概率陷阱**：在大卷积层中 $q^K \to 0$，导致 Unified 的 Filter 稀疏度长期为 0。

### 3.3 方案A公式口径（已废弃）

> **注意**：方案A（Filter感知剪枝）已在 2026-02-13 从代码中完全移除。以下仅作为决策演化历史记录保留。

原公式：$s = (1-\alpha)\,\hat{s}_{conn} + \alpha\,\hat{s}_{filter}$，通过全局 topk 竞争让弱 Filter 的连接更可能被挤出。

---

## 第四部分：改进方案演化路线

> 本节记录方案的**决策演化过程**。最终采纳方案为 **A'（Budget Targeted）**，其他方案保留分析供参考。

### 4.1 方案C：保守双主动剪枝（最初的短期方案）

**核心思想**：在无被动死亡时，允许极少量的主动 Filter 剪枝（如 1%），并限制单步最大死亡数。

```python
# 伪代码示意
def evolve_conservative(self, optimizer, filter_prune_ratio=0.01, max_deaths=3):
    # 1. 连接级剪枝
    self.prune_connections(optimizer, connection_prune_ratio)
    # 2. 被动死亡检测
    dead_count, _ = self.prune_dead_filters(optimizer, death_threshold=0)
    # 3. 保守的主动Filter剪枝（仅在无被动死亡时触发）
    if dead_count == 0 and filter_prune_ratio > 0:
        n_active = min(max_deaths, int(self.out_channels * filter_prune_ratio))
        self.prune_filters(optimizer, n_prune=n_active)
```

**优点**：实现简单，能快速打破"Filter 永不减少"的僵局。

**为什么没有采纳**：
- 违反 LNN 协同原则的"被动死亡"核心理念；
- 主动剪枝基于 Fisher 信息，在 Filter 数量大且差异不明显时，选择不稳定；
- 无法为论文提供"被动死亡机制真正生效"的证据。

### 4.2 方案A：Filter 感知的连接剪枝（已废弃 ❌）

> **2026-02-13 更新**：方案A已从代码中完全移除，理由见下文。以下仅作决策历史保留。

**核心思想**：在连接剪枝时混合 Filter 重要性信息（软偏置），使弱 Filter 的连接更容易被剪。

**为什么废弃**：
- 仍是概率层面的改善，**不能保证**目标 Filter 被剪到 0 连接；
- 可能出现"每个 Filter 都残留少量连接"的局面——连接稀疏度上升，但 Filter 不死；
- α 的调参空间大，不同 α 对不同层的效果差异大；
- 方案A'（预算化定向灭活）严格优于方案A，且方案A'可独立完成消融实验。

### 4.3 方案A'：预算化定向灭活（最终采纳 ✅）

**核心思想**：把 Filter 被动死亡从"概率事件"变为"可控事件"。

每次进化手术：
1. 选出最弱的 $r\%$ Filter 作为目标集合 $\mathcal{F}_{target}$
2. 对目标 Filter 施加高剪枝预算（如 90%），接近清零
3. 非目标 Filter 保持常规剪枝率
4. 通过 `max_deaths` 限制每次死亡数量，防止雪崩

**核心优势**：
- 保持"严格被动死亡 = 0 连接才死"的 LNN 协同原则；
- 触发率由预算控制，稳定性由 death cap 控制；
- 超参数物理意义清晰（r = 目标比例，intensity = 剪枝强度），便于消融实验分析。

**已实现**：`unified_life_conv.py` → `budget_targeted_connection_pruning()`

### 4.4 方案B：渐进式死亡阈值（未采纳，备选）

训练早期使用宽松阈值促进压缩，后期逐渐收紧，配合每步死亡上限降低雪崩风险。

**未采纳理由**：放松 `death_threshold` 本质上是放弃严格被动死亡原则，且阈值调度引入额外复杂度。可作为 A' 效果不佳时的备选。

### 4.5 方案D：异步进化策略（未采纳，备选）

连接级和 Filter 级进化交替进行（如 5 epoch 连接进化 + 5 epoch Filter 进化），避免互相干扰。

**未采纳理由**：实现复杂度高，且不解决被动死亡概率陷阱的本质问题。

### 4.6 方案E：组稀疏门控（未采纳，长期研究方向）

引入每个 Filter 的连续门控变量 $g_f \in [0,1]$ 并加正则推动部分 $g_f \to 0$，再物理删除。本质是把离散死亡变成连续优化问题。

**未采纳理由**：工程量最大，改变了 LNN 的核心范式。可作为论文未来工作。

---

## 第五部分：方案A' 设计规格（最终采纳）

### 5.1 算法流程

```
方案A'：预算化定向灭活（Budget-based Targeted Deactivation）
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

输入：
  - filter_importance: [out_channels] Filter重要性分数（Fisher信息）
  - connection_importance: [num_connections] 连接重要性分数（Taylor一阶）
  - target_filter_ratio (r): 目标Filter比例（如0.05 = 5%）
  - target_prune_intensity: 目标Filter的连接剪枝强度（如0.9 = 90%）
  - base_prune_ratio: 非目标Filter的常规连接剪枝率（如0.1 = 10%）
  - max_deaths: 每步最大Filter死亡数（防雪崩）

流程：
  1. 选择目标 Filter：
     n_target = max(1, int(out_channels × r))
     target_indices = topk(filter_importance, n_target, largest=False)

  2. 分组剪枝：
     目标组：剪掉 target_prune_intensity × 组内连接数 条连接
     非目标组：剪掉 base_prune_ratio × 组内连接数 条连接
     （两组内部都按连接重要性升序选择被剪连接）

  3. 物理执行连接剪枝

  4. 严格被动死亡检查：
     dead_filters = {f | connections(f) == 0}
     实际死亡数 = min(len(dead_filters), max_deaths)

  5. 级联同步（在Bottleneck块级执行）：
     conv2被动死亡 → 同步 conv1输出 → bn1 → conv2输入 → bn2 → conv3输入

  6. 连接生长 + Filter生长（Mitosis）
```

### 5.2 多轮收敛分析

**关键认知**：`target_prune_intensity=0.9` 意味着单次手术只剪掉目标 Filter 90% 的连接，**不是一次手术就能杀死 Filter**。

设目标 Filter 初始有 $K$ 条连接，每轮被剪掉 90%：

| 轮次 | 剩余连接数 | 占初始比例 |
|:-----|:----------|:----------|
| 第1轮 | $0.1K$ | 10% |
| 第2轮 | $0.01K$ | 1% |
| 第3轮 | $0.001K$ | 0.1% |

以 Stage3 3×3 卷积为例（$K=2304$）：
- 第1轮后：~230 条
- 第2轮后：~23 条
- 第3轮后：~2 条
- 第4轮后：~0 条 → **触发被动死亡**

**前提条件**：同一个弱 Filter 需要**连续多轮被选为目标**。这要求：
1. `filter_importance` 必须正确反映 Filter 的真实重要性（依赖梯度钩子）
2. 弱 Filter 在连续多轮中保持"最弱"的排名（重要性排序稳定）
3. 连接生长不能过快补回被剪的连接

### 5.3 Bottleneck 内的分工

在 ResNet Bottleneck 块中：

```
conv1 (1×1, in→mid)  →  conv2 (3×3, mid→mid)  →  conv3 (1×1, mid→out)
```

- **conv2**：唯一应用 Budget Targeted 的层（负责被动死亡 + 级联更新）
- **conv1 / conv3**：只做普通连接剪枝（不触发被动死亡）
- **conv3 输出通道**：与残差分支绑定，不可变

被动死亡发生在 conv2 后，级联同步：
```
conv2 Filter死亡 → conv1 输出通道裁剪 → bn1 同步
                 → conv2 输入通道裁剪 → bn2 同步
                 → conv3 输入通道裁剪
```

### 5.4 配置参数

```yaml
# src/configs/_base_/evolution/budget_targeted.yaml
evolution:
  enabled: true
  budget_targeted:
    enabled: true
    target_filter_ratio: 0.05      # 每次选出最弱的5% Filter
    target_prune_intensity: 0.9    # 对目标Filter剪掉90%连接
    max_deaths: -1                 # -1 = 默认每层最多5%死亡
  pruning:
    connection_ratio: 0.10         # 非目标Filter的常规剪枝率
  growth:
    connection_ratio: 0.05         # 连接生长率
    filter_ratio: 0.05             # Filter生长率
```

### 5.5 实验配置入口

| 配置文件 | 用途 |
|:---------|:-----|
| `configs/experiments/unified_budget_targeted.yaml` | A' 主实验 |
| `configs/experiments/budget_targeted_ablation_r02.yaml` | 消融：r=0.02 |
| `configs/experiments/budget_targeted_ablation_r10.yaml` | 消融：r=0.10 |
| `configs/experiments/budget_targeted_ablation_i10.yaml` | 消融：intensity 变体 |

---

## 第六部分：代码实现审计

> ⚠️ **重要声明**：以下 Bug 已于 2026-02-13 全部修复。修复前的所有实验数据不能作为方案有效性的证据，需重新运行。

### 6.1 致命 Bug 清单

#### Bug #1：`train.py` 从未挂载重要性梯度钩子 ✅ 已修复

**严重度**：🔴 致命 → ✅ 已修复

**原问题**：`src/train.py` 全文无任何 `model.attach_importance_hooks()` 调用。

**后果链**：
1. `UnifiedLifeConv2d._grad_hook` 永远为 `None`
2. `connection_importance` 停留在初始值 `|w|`（权重绝对值），不随训练更新
3. `fisher_accumulator` 永远为零，`fisher_count` 永远为 0
4. `update_filter_importance()` 在 `fisher_count == 0` 时直接 return
5. **`filter_importance` 永远为全 1**
6. Budget Targeted 的 `topk(filter_importance, n_target, largest=False)` 在全 1 向量上选 topk → **退化为随机选择目标 Filter**

**修复内容**：在 `train.py` 的 `main()` 中，`build_model()` 之后、`build_optimizer()` 之前，新增：

```python
if hasattr(model, 'attach_importance_hooks'):
    model.attach_importance_hooks()
    print("[OK] Importance hooks attached")
```

---

#### Bug #2：Bottleneck 连接生长传参错误 ✅ 已修复

**严重度**：🔴 致命 → ✅ 已修复

**原问题**：
- `unified_life_bottleneck.py` 的 `evolve()` 中，`grow_connections(optimizer, connection_grow_ratio)` 传入比例值（如 `0.05`）而非整数数量。
- `grow_connections(optimizer, n_new: int)` 期望接收整数。

**修复内容**：两处均改为先计算绝对数量再传入：

```python
if connection_grow_ratio > 0:
    n_grow_1 = max(1, int(self.conv1.num_connections * connection_grow_ratio))
    n_grow_2 = max(1, int(self.conv2.num_connections * connection_grow_ratio))
    n_grow_3 = max(1, int(self.conv3.num_connections * connection_grow_ratio))
    self.conv1.grow_connections(optimizer, n_grow_1)
    self.conv2.grow_connections(optimizer, n_grow_2)
    self.conv3.grow_connections(optimizer, n_grow_3)
```

---

### 6.2 严重 Bug 清单

#### Bug #3：Default 路径被动死亡统计键名不一致 ✅ 已修复

**严重度**：🟠 严重 → ✅ 已修复

**原问题**：
- `unified_life_bottleneck.py` `evolve()` 方法使用键 `passive_filter_deaths`
- `unified_life_resnet.py` 使用 `block_stats.get('passive_deaths', 0)` 取值

**修复内容**：统一键名为 `passive_deaths`。

---

### 6.3 中等问题

#### 问题 #4：`grow_connections` 使用 Python 循环逐连接采样

**严重度**：🟡 中等

**定位**：`unified_life_conv.py` 第 790-801 行

```python
while len(new_connections) < n_new and attempts < max_attempts:
    oc = random.randint(0, self.out_channels - 1)
    ic = random.randint(0, self.in_channels - 1)
    # ...逐个随机采样
```

**风险**：当连接数百万、需要生长数千条连接时，Python 循环 + set 查重效率极低。

**建议**：使用矢量化随机采样替代。

#### 问题 #5：`evolution_scheduler.py` 和 `evolution.py` 与 `train.py` 脱节

**严重度**：🟡 中等

**描述**：代码库中存在两套未打通的进化调度系统：
- `evolution_scheduler.py` 的 `AdaptiveEvolutionScheduler`（三阶段调度、熵门控）
- `train.py` 的简单 warmup/cooldown + 固定参数

**建议**：当前 `train.py` 的简单逻辑对实验已足够。`evolution_scheduler.py` 可标记为遗留代码或未来集成目标。

#### 问题 #6：`LNNTrainer` 与 `evolution.py` 接口不匹配

**严重度**：🟡 中等

**描述**：`lnn_trainer.py` 使用 `fisher_beta`、`min_neurons` 等参数，与 `evolution.py` 的 `EvolutionaryOptimizerWrapper` 接口不一致。

**建议**：当前实验使用 `train.py`，`lnn_trainer.py` 暂不影响。

---

### 6.4 Bug 修复状态总览

| 优先级 | Bug | 影响 | 状态 |
|:-------|:----|:-----|:-----|
| **P0** | #1 重要性钩子未挂载 | 定向灭活完全失效 | ✅ 已修复 (2026-02-13) |
| **P0** | #2 连接生长传参错误 | 连接生长失效 | ✅ 已修复 (2026-02-13) |
| **P1** | #3 Stats键名不一致 | 统计信息丢失 | ✅ 已修复 (2026-02-13) |
| **P2** | #4-6 性能/遗留代码 | 不影响正确性 | 📋 待定 |

---

## 第七部分：消融实验计划

> Bug #1~#3 已修复。可开始重新运行实验。

### 7.1 修复验证实验（Sanity Check）

在修复 Bug 后，首先验证重要性评估是否正常工作：

| 检查项 | 预期行为 | 验证方法 |
|:-------|:---------|:---------|
| `connection_importance` 分布 | 训练过程中持续变化，非固定值 | 每5个epoch打印 min/max/std |
| `filter_importance` 分布 | 非全1，有明显差异 | 每5个epoch打印分布 |
| `passive_deaths` 统计 | 定向灭活模式下应 > 0 | 检查evolve返回的stats |

### 7.2 必做消融实验组

| 实验ID | 配置 | 控制变量 | 验证目标 |
|:-------|:-----|:---------|:---------|
| **Base** | 标准ResNet-50 | — | 准确率基线 |
| **Life** | 神经元级进化 | — | Filter级进化基线 |
| **Sparse** | 连接级进化 | — | 连接级进化基线 |
| **U-Default** | Unified (death_threshold=0) | — | 统一进化基线（修复后） |
| **U-BT** | Unified + 定向灭活, r=0.05, i=0.9 | — | **定向灭活主实验** |
| **U-BT-r02** | Unified + 定向灭活, r=0.02 | r | 目标比例敏感性（保守） |
| **U-BT-r10** | Unified + 定向灭活, r=0.10 | r | 目标比例敏感性（激进） |
| **U-BT-i07** | Unified + 定向灭活, r=0.05, i=0.7 | intensity | 剪枝强度敏感性 |
| **U-BT-i10** | Unified + 定向灭活, r=0.05, i=1.0 | intensity | 剪枝强度敏感性（极端） |

### 7.3 每轮/每次手术必须记录的指标

| 指标 | 意义 | 文件/字段 |
|:-----|:-----|:---------|
| `passive_deaths`（每层/每block分布） | 被动死亡是否真的触发 | evolve stats |
| 每层 `out_channels` / `in_channels` | 通道维度是否真的缩小 | model.get_layer_stats() |
| `connection_sparsity` 曲线 | 连接稀疏化进度 | model.connection_sparsity |
| `filter_sparsity` 曲线 | **关键**：是否 > 0 | model.filter_sparsity |
| 最大单步精度跌落 | 雪崩指示器 | val_acc 逐epoch记录 |
| `filter_importance` 分布（每10 epoch） | 重要性评估是否正常 | conv2.filter_importance |
| 配置快照、seed、class_to_idx | 可复现性 | 实验目录 |

### 7.4 成功标准

方案A'可宣告成功的判据：

| 指标 | 目标值 | 说明 |
|:-----|:-------|:-----|
| Filter 稀疏度 | > 20% | 证明被动死亡确实被触发 |
| 连接稀疏度 | > 85% | 不低于原始 Unified |
| 最佳准确率 | > 96% | 超过原始 Unified (94.6%) |
| 最大单步精度跌落 | < 5% | 无雪崩 |
| passive_deaths 总数 | > 50 (全网络) | 被动死亡非偶发 |

### 7.5 超参数经验建议

| 超参数 | 建议值 | 数学直觉 |
|:-------|:-------|:---------|
| `target_filter_ratio (r)` | 0.05 起步 | $r \times \text{out\_channels}$ 应不超过 5，避免残差分支维度急剧变化 |
| `target_prune_intensity` | 0.9 | 需要连续 3-4 轮瞄准同一 Filter 才能剪到 0（$0.1^3 \approx 0.001$） |
| `max_deaths` | -1（默认5%） | 防雪崩；如观测到单步死亡过多则改为固定值如 2-3 |
| `connection_grow_ratio` | 0.05 | 生长不应过快，否则会补回被剪连接，阻碍被动死亡 |
| 连接重要性 EMA | 0.7 | 当前值合理（0.5-0.9 范围内） |
| Filter重要性 EMA | 0.9 | 稍保守，保证排序稳定，有利于多轮持续瞄准同一 Filter |

---

## 附录

### A. 代码位置索引

| 模块 | 文件 | 核心功能 |
|:-----|:-----|:---------|
| 统一卷积层 | `src/models/lnn/core/unified_life_conv.py` | Filter-aware / Budget Targeted / 被动死亡 |
| 统一Bottleneck | `src/models/lnn/blocks/unified_life_bottleneck.py` | 块级进化、级联同步 |
| 统一ResNet | `src/models/lnn/networks/unified_life_resnet.py` | 网络级进化分发、钩子管理 |
| 训练入口 | `src/train.py` | YAML 配置驱动的训练循环 |
| Budget Targeted 配置 | `src/configs/_base_/evolution/budget_targeted.yaml` | A'的进化参数 |
| 实验配置 | `src/configs/experiments/unified_budget_targeted.yaml` | A'的完整实验配置 |

### B. 文档版本历史

| 版本 | 日期 | 变更内容 |
|:-----|:-----|:---------|
| v1.0 (根因分析) | 2026-01-18 | 首次发布，推荐方案C(短期)+A(长期) |
| v1.0 (审计报告) | 2026-02-13 | 口径纠偏，推荐方案A' |
| v2.0 | 2026-02-13 | 合并两份文档，新增代码审计、多轮收敛分析、修复方案 |
| **v2.1 (本文档)** | **2026-02-25** | **新增第9节：长训练崩溃根因分析与修复（6项安全保护机制）** |

### C. 旧文档归档位置

- `docs/archive/审计报告_统一进化与物理稀疏实现审计_archived.md`
- `docs/archive/LNN_统一进化效果不佳根因分析与改进方案_archived.md`

---

## 9. 2026-02-25 补充：长训练崩溃根因与修复

### 9.1 崩溃现象（来自服务器实验数据 202602251636）

在 100 epoch 的长训练中发现：

- **所有涉及 Filter 进化（统一进化 + 神经元级进化）的 Trial 全部崩溃**
  - `final_val_acc = 34.19%`（退化至 3 分类的随机猜测水平）
  - `final_val_loss = NaN`（数值爆炸）
  - 最佳准确率出现在极早期 epoch 5~14，之后持续恶化
- **连接级进化不崩溃**（作为对照）
  - `best_val_acc = 97.17%`，`final_val_acc = 96.92%` — 始终健康
  - 连接稀疏度保持在 14.8%~36.8%

### 9.2 崩溃根因

**"剪枝-生长"正反馈陷阱**：

1. 定向灭活杀死大量 Filter 连接 → 触发被动死亡
2. Mitosis 补偿性大量生长新 Filter → 新 Filter 连接稀疏、脆弱
3. 下一轮进化又杀死这些脆弱连接 → 更多被动死亡
4. 循环加速 → 连接稀疏度逼近 100% → 模型坍塌 → loss = NaN

具体数据证据：
- 统一进化 Trial 7：被动死亡 7816 个，连接稀疏度 99.5%，Filter 稀疏度 81.6%
- 神经元进化 Trial 17：被动死亡 **49443** 个，连接稀疏度 99.997%，Filter 稀疏度 -4.30（净增长）

### 9.3 实施的修复措施

| 级别 | 修复 | 位置 | 说明 |
|------|------|------|------|
| P0 | 稀疏度上限硬停 | `train.py:evolve_model()` | conn_sparsity > 80% 自动停止所有进化 |
| P0 | NaN 检测早停 | `train.py:run_training()` | loss 出现 NaN/Inf 时立即终止训练，保留最佳模型 |
| P0 | 准确率骤降保护 | `train.py:evolve_model()` | val_acc 相比 best_acc 下降超 10% 时暂停进化 5 个 epoch |
| P1 | 被动死亡上限 | `unified_life_bottleneck.py` | max_deaths 默认从 5% 降至 2%（每轮最多删除 2% 的 Filter） |
| P1 | Mitosis 冻结 | `unified_life_bottleneck.py` | 块级 conn_sparsity > 70% 时冻结 Filter 生长 |
| P1 | 连接生长冻结 | `unified_life_bottleneck.py` | 块级 conn_sparsity > 85% 时冻结连接生长 |
| P1 | 稀疏度感知衰减 | `train.py:evolve_model()` | 接近稀疏度上限时自动按比例降低进化力度 |

### 9.4 配置新增参数

`evolution.protection` 下新增：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `max_connection_sparsity` | 0.80 | 连接稀疏度硬上限 |
| `max_filter_sparsity` | 0.50 | Filter 稀疏度硬上限 |
| `sparsity_cooldown_factor` | true | 自动力度衰减 |
| `acc_drop_pause_epochs` | 5 | 准确率骤降后暂停进化的 epoch 数 |
| `nan_early_stop` | true | NaN 时早停 |

### D. 参考文献

1. LNN 协同进化原则说明.md - 第8节"深度思考"
2. Frankle & Carlin (2019) - "The Lottery Ticket Hypothesis"
3. Evci et al. (2020) - "Rigging the Lottery: Making All Tickets Winners"
4. Mocanu et al. (2018) - "Scalable Training of Artificial Neural Networks with Adaptive Sparse Connectivity"

---

**文档维护者:** 首席神经网络研究科学家
**最后更新:** 2026-02-25
**下次评审:** 崩溃修复后重新运行 100 epoch 实验验证

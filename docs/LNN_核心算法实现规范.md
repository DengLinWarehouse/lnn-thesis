# LNN 核心算法实现规范 (Academic v2.5)

**文档状态：** 已修订 (Revised)
**修订内容：** 修复了 Adam 方差初始化陷阱、DDP 同步协议、EDHI 监控指标。

> **声明：** 本项目目前主要聚焦于单机单卡（Single GPU）环境下的动态物理稀疏化功能验证。**暂时不考虑支持分布式训练（DDP/Multi-GPU）**。相关的 DDP 同步协议仅作为理论设计保留，代码实现中暂不包含相关通信逻辑。

---

## 1. 核心数据结构与类定义

### 1.1 `EvolutionaryOptimizerWrapper` (The Brain)
负责协调全局的剪枝与生长，管理层级依赖关系。

**关键职责：**
*   **全局剪枝 (Global Pruning)：** 基于 Fisher 信息量进行全局排序，移除贡献最低的神经元。
*   **全局生长 (Global Growth)：** 基于 Fisher 信息量选择“活跃”神经元进行有丝分裂。
*   **依赖管理 (Dependency Management)：** 维护 `chain_map` (前后层)、`bn_map` (BN同步)、`adapter_map` (残差适配)。
*   **DDP 同步 (New)：** 确保多卡训练时的结构一致性。

### 1.2 `LifeLinear` / `LifeConv2d` (The Atom)
具备物理伸缩能力的原子算子。

**关键特性：**
*   **物理切片 (Physical Slicing)：** 真实改变 Parameter 的 shape。
*   **状态迁移 (State Migration)：** 调用 `OptimizerPatcher` 同步优化器状态。
*   **Fisher 评估 (Fisher Evaluation)：** 累积梯度平方，计算神经元重要性。

### 1.3 `OptimizerPatcher` (The Surgeon)
**关键修正 (v2.5)：**
*   **动量对齐 (Momentum Alignment)：** 新生神经元的动量 (`exp_avg`) 初始化为 0。
*   **方差继承 (Variance Inheritance)：** 新生神经元的方差 (`exp_avg_sq`) 初始化为**当前层的平均方差**，防止梯度爆炸。

---

## 2. 关键算法流程

### 2.1 物理剪枝流程 (Pruning Flow)

1.  **Stop Gradients:** 暂停反向传播。
2.  **Gather Scores (DDP Aware):**
    *   单机：直接收集所有层的 Fisher Score。
    *   分布式：Rank 0 收集所有 Ranks 的 Score 并求和 (ReduceOp.SUM)，计算全局统一的 Score。
3.  **Global Decision:**
    *   Rank 0 计算需要剪除的全局索引 (Global Indices)。
    *   Rank 0 将决策广播 (Broadcast) 给所有 Ranks。
4.  **Execute Surgery:**
    *   对每一层执行 `prune_out_dim` (Master)。
    *   级联触发 `prune_in_dim` (Successor)。
    *   同步触发 `prune_channels` (BatchNorm)。
    *   同步触发 `sync_prune_output` (Adapter)。
5.  **Heal:** 强制进行 $N$ 步的 Healing Phase (低 LR，不结构变动)。

### 2.2 物理生长流程 (Growth Flow) (Mitosis)

1.  **Stop Gradients.**
2.  **Parent Selection (DDP Aware):**
    *   基于 Fisher Score 选择 Top-K 活跃神经元作为“母体”。
    *   同样需要 Rank 0 决策 + 广播，保证所有卡选择相同的母体。
3.  **Clone & Mutate:**
    *   **Net2Net Init:** $W_{child} = W_{parent}$。
    *   **Symmetry Breaking:** $W_{child} += \epsilon \cdot \text{OrthogonalNoise}$。
    *   **Momentum Reset:** $m_{child} = 0$。
    *   **Variance Inheritance:** $v_{child} = \text{Mean}(v_{layer})$。
4.  **Execute Surgery:** 类似剪枝的级联更新。

---

## 3. 分布式同步协议 (DDP Protocol)

为了支持分布式训练，必须遵循 **"Rank-0 Dictatorship"** 模式。

```python
# 伪代码逻辑
def get_global_decision(local_scores):
    if not is_distributed:
        return calculate_decision(local_scores)
        
    # 1. Gather all scores to Rank 0 (or AllReduce SUM)
    dist.all_reduce(local_scores, op=dist.ReduceOp.SUM)
    
    # 2. Rank 0 makes decision
    decision = None
    if rank == 0:
        decision = calculate_decision(local_scores)
        
    # 3. Broadcast decision to all ranks
    dist.broadcast(decision, src=0)
    
    return decision
```

---

## 4. 监控指标修正 (EDHI)

原有的 DHI (Differentiation Health Index) 容易被随机噪声欺骗，现升级为 **EDHI (Effective Differentiation Health Index)**。

$$ \text{EDHI} = \text{DHI} \times \text{UtilityGate} $$

其中：
*   $\text{DHI} = \alpha(1 - |CosSim|) + \beta(1 - CKA)$
*   $\text{UtilityGate} = \text{Sigmoid}(\frac{\text{Fisher}_{child} - \text{Baseline}}{\tau})$
*   **Time Window:** 在生长后的前 $T_{warmup}$ 步，强制 `UtilityGate = 1`，给子神经元成长的机会。

---

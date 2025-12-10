# LNN 核心架构重构白皮书 (Academic)
**—— 基于动态物理稀疏化（Dynamic Physical Sparsity）的在线进化网络**

**项目代号：** Life Neural Network (LNN) - Academic Core
**核心目标：** 在训练过程中实现神经元的**物理级增减（Physical Resizing）**，并保证优化器状态（动量/方差）的数学一致性，验证其相比静态网络在参数效率上的优越性。

> **声明：** 本项目目前主要聚焦于单机单卡（Single GPU）环境下的动态物理稀疏化功能验证。**暂时不考虑支持分布式训练（DDP/Multi-GPU）**。所有架构设计均基于单进程执行环境。

---

## 1. 理论依据 (Theoretical Foundation)

### 1.1 核心假设：动态彩票假说 (Dynamic Lottery Ticket Hypothesis)
*   **传统理论：** Frankle & Carbin 的“彩票假说”认为，大模型中包含一个稀疏子网络（中奖彩票），如果单独训练该子网络，可以达到与原模型相当的精度。
*   **LNN 进阶假设：** 我们不需要在训练前预设一个巨大的“奖池”（大模型），而是可以通过训练过程中的**“动态拓扑搜索”**，让一个小规模网络自动“生长”并“迁移”到那张中奖彩票的形态。
*   **关键区别：** 现有的 Dynamic Sparse Training (DST) 大多使用掩码（Masking，显存不减），而 LNN 追求**物理切除（Physical Removal）**，即 $\text{Memory}_{\text{train}} \propto O(N_{\text{active}})$。

### 1.2 评估指标的数学修正：从一阶到二阶
*   **旧方法（已废弃）：** 贪婪一阶近似 $S_i = |z_i| \cdot |\frac{\partial L}{\partial z_i}|$。
    *   *缺陷：* 忽略了参数间的协方差（Co-adaptation）。两个互相抵消的神经元会被误判为重要。
*   **新方法：Fisher 信息量近似 (Fisher Information Approximation)**
    *   依据 Hessian 矩阵的对角线近似，第 $i$ 个神经元的重要性 $I_i$ 定义为移除该神经元导致的 Loss 变化量 $\Delta \mathcal{L}$：
      $$ \Delta \mathcal{L} \approx \frac{1}{2} \cdot H_{ii} \cdot z_i^2 $$
    *   由于 Hessian 计算极其昂贵，我们利用 Fisher 信息矩阵近似：
      $$ I_i \approx (g_i \cdot z_i)^2 $$
      其中 $g_i = \frac{\partial \mathcal{L}}{\partial z_i}$ 是激活值的梯度，$z_i$ 是激活值。这在计算量上等同于旧方法，但在理论上更接近 Loss 曲率的真实影响。

### 1.3 优化轨迹的连续性 (Optimization Trajectory Continuity)
*   **挑战：** 改变网络结构 = 改变 Loss 地形（Landscape）。频繁变动会导致优化器跌出当前的局部最优点（Local Minima）。
*   **解决方案：** 引入 **“手术恢复期（Recovery Phase）”**。
    *   进化周期 $T_{evolution} = T_{accumulate} + T_{surgery} + T_{heal}$。
    *   在手术后，必须冻结结构变化，仅更新权重，让优化器重新适应新的参数空间。

---

## 2. 技术路线 (Technical Roadmap)

我们将项目划分为三个严格的阶段，禁止跨越。

### 第一阶段：单层算子原子化 (The Atomic Operator)
**目标：** 构建一个数学完备的 `LifeLinear`，彻底解决“优化器崩溃”问题。

*   **输入：** 标准 Tensor $X [B, N_{in}]$
*   **参数：** $W [N_{out}, N_{in}], b [N_{out}]$
*   **关键特性：**
    1.  **物理重组（Physical Resizing）：** 使用 `torch.nn.Parameter` 的重新赋值，而非 Mask。
    2.  **状态补丁（State Patching）：** 在重组参数的同时，必须对优化器（Adam）的 `exp_avg` (动量) 和 `exp_avg_sq` (方差) 进行完全相同的切片（Slicing）或拼接（Concatenation）操作。
    3.  **梯度流保护：** 确保在参数重组的那一帧，计算图（Computation Graph）被正确截断或重建，避免 `Backward` 报错。

### 第二阶段：动态稀疏循环 (The Sparse-Dense Cycle)
**目标：** 实现 SET (Sparse Evolutionary Training) 风格的循环机制。

*   **剪枝 (Pruning)：** 基于 Fisher 信息移除底部的 $k\%$ 神经元。
*   **再生 (Regrowth)：**
    *   *位置选择：* 在梯度最大的位置（Gradient-based）或随机位置分裂/生成新神经元。
    *   *初始化策略：* **Net2Net / $\epsilon$-Noise 初始化**。
        *   放弃纯零初始化或平均权重初始化（防止特征坍塌）。
        *   采用 $W_{new} \sim \mathcal{N}(0, \epsilon^2)$ 或 Identity Mapping。
        *   **目标：** 打破对称性，同时保证新生神经元对输出的初始干扰极小（Pre-activation output $\approx 0$），允许梯度流立即生效。

### 第三阶段：拓扑适应与残差连接 (Topology Adaptation)
**目标：** 解决层间维度不匹配及 ResNet 结构的对齐问题。

*   **基础级联：** `LifeSequential` 负责管理相邻层（$L_i \to L_{i+1}$）的“握手协议”，$L_i$ 输出缩减强制触发 $L_{i+1}$ 输入缩减。
*   **残差适配（New）：** 引入 **`LifeAdapter`** 机制解决 $y = x + F(x)$ 维度不一致问题。
    *   在 Skip Connection 路径上动态插入 $1 \times 1$ 投影层。
    *   当 $F(x)$ 维度变化时，`LifeAdapter` 自动调整输出维度以匹配 $F(x)$，避免强制裁剪 $x$（上一层的特征）。

---

## 3. 实现步骤与核心逻辑 (Implementation Spec)

### 3.1 核心数据结构：`EvolutionaryOptimizerWrapper`
您不能直接修改 PyTorch 的优化器，而是需要一个包装器。

```python
class EvolutionaryOptimizerWrapper:
    def __init__(self, optimizer):
        self.opt = optimizer

    def prune_neuron(self, layer, keep_indices):
        """
        核心原子操作：安全的物理剪枝
        1. 获取层当前的 Weight 和 Bias
        2. 从 Optimizer 的 param_groups 中找到对应的 param 引用
        3. 从 Optimizer 的 state 字典中提取对应的 momentums
        4. 对 Weight, Bias, Momentums 进行统一的切片操作 (Slicing)
        5. 将新创建的 Parameter 替换回 Layer 和 Optimizer
        6. 强制垃圾回收，释放显存
        """
        # (详细逻辑将在后续代码实现阶段展开)
```

### 3.2 进化生命周期控制 (Life Cycle Control)

在 `Trainer` 中，不再是每一步都判断生死，而是遵循严格的时间表：

1.  **Warmup Phase (前 5 Epochs):**
    *   禁止任何结构变化。让权重充分收敛，积累准确的梯度统计信息（Fisher 信息）。
2.  **Evolution Phase (循环):**
    *   **Step 1: Evaluation (10 steps):** 累积梯度，计算每个神经元的 Fisher Score 平滑平均值。
    *   **Step 2: Surgery (1 step):**
        *   暂停反向传播。
        *   执行 Pruning (切除低分神经元) 和 Regrowth (在活跃区生成新神经元)。
        *   执行 `Optimizer State Migration` (最关键一步)。
    *   **Step 3: Healing (100 steps):**
        *   禁止结构变化。
        *   使用较小的学习率让新结构重新稳定。
3.  **Cooldown Phase (最后 10 Epochs):**
    *   停止所有进化。固定最终结构，进行精细微调（Fine-tuning）。

---

## 4. 关键放弃清单 (The "Not-To-Do" List)

为了保证本路线的成功，在版本 v5.0 中**严禁**实现以下功能：

1.  **禁止** 自定义的 CUDA Kernel（纯 PyTorch 实现，保证可读性）。
2.  **禁止** 复杂的层操作（如 Conv2d），先从 `Linear` 做起（MNIST/CIFAR MLP）。
3.  **禁止** 自动生成全新层级（Layer Generation），但在现有残差块内允许通过 `Adapter` 进行维度适配。
4.  **禁止** 包装任意第三方模型（User-Defined Models）。用户必须使用 `LNN.LifeLinear` 搭建模型。

---

## 5. 预期成果与验证标准

1.  **显存曲线验证：** 绘制训练过程中的显存占用图。必须看到显存随着神经元删除而**真实下降**，而非维持不变（Masking）。
2.  **Loss 曲线平滑性：** 在执行“手术”的那一步，Loss 不应出现超过 10% 的剧烈跳变。
3.  **稀疏优势：** 在相同参数量下，LNN 最终收敛的 Loss 应低于（或等于）一开始就设定为该大小的小网络。

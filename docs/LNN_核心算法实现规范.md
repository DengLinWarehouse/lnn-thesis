# LNN 核心算法实现规范
**—— 物理级动态稀疏训练的工程蓝图**

**适用版本：** LNN Academic v2.3 (Stable)
**文档状态：** Released
**前置文档：** 《LNN 架构重构白皮书》

---

## 1. 核心类定义：`LifeLinear` 

为了彻底解决旧版中的掩码混淆问题，将**废弃所有 Mask 相关的逻辑**，转为纯粹的物理 Tensor 操作。

### 1.1 类属性 (Attributes)
| 属性名 | 类型 | 形状 | 描述 | 存储位置 |
| :--- | :--- | :--- | :--- | :--- |
| `weight` | `nn.Parameter` | `[N_out, N_in]` | 权重矩阵 | GPU/Parameter |
| `bias` | `nn.Parameter` | `[N_out]` | 偏置向量 | GPU/Parameter |
| `fisher_score` | `Buffer` | `[N_out]` | 累积的 Fisher 信息分数 | GPU/Buffer |
| `activation_cache`| `Tensor` | `[B, N_out]` | 临时缓存的前向激活值 | GPU/Temp |
| `step_counter` | `int` | Scalar | 当前训练步数（用于控制进化周期） | CPU |

### 1.2 状态机 (State Machine)
`LifeLinear` 不再是无状态的，它遵循严格的状态转换：
1.  **Accumulate (积累态):** 正常前向/反向传播，累积 `fisher_score`。禁止结构变更。
2.  **Surgery (手术态):** 暂停梯度计算。执行 `prune()` 或 `grow()`。**必须同步触发优化器迁移。**
3.  **Heal (愈合态):** 结构变更后的短暂冻结期，重置动量或使用低学习率。

---

## 2. 关键算法逻辑

### 2.1 算法一：Fisher 重要性评估 (Fisher Importance)
**数学原理：**
$$ I_i = \mathbb{E} \left[ (z_i \cdot \frac{\partial \mathcal{L}}{\partial z_i})^2 \right] $$

**数值稳定性增强 (Numerical Stability - v2.3 Update):**
在计算 Fisher Score 时，如果大量神经元（特别是刚初始化的 Adapter 层）梯度极小且相等，会导致 `topk` 阈值计算失效（Threshold Collision）。
**解决方案：** 在归一化后的分数上叠加极微小的随机噪声 ($\epsilon \sim 10^{-7}$)。
$$ I_{final} = \frac{I_{raw}}{||I_{raw}||} + \mathcal{N}(0, 10^{-7}) $$
这确保了即使所有分数相等，也能通过随机打破平局 (Tie-Breaking) 来强制执行剪枝率。

### 2.2 算法二：物理剪枝 (Physical Pruning)
**目标：** 从 Tensor 中物理删除指定的行（Row），并保持梯度流不崩溃。

**输入：** `keep_indices` (要保留的神经元索引列表，LongTensor)

**操作步骤：**
1.  **数据备份：**
    ```python
    old_weight = self.weight.data
    old_bias = self.bias.data
    ```
2.  **物理切片：**
    ```python
    new_weight = old_weight[keep_indices, :].clone()
    new_bias = old_bias[keep_indices].clone()
    ```
3.  **参数重置 (Parameter Reset)：**
    *   **关键点：** 直接赋值 `.data` 是不安全的，必须重新包装为 `nn.Parameter` 才能被优化器识别为新对象（或者保持对象 ID 不变但修改 data，这取决于优化器迁移策略。**本规范推荐策略 B：替换 Parameter 对象**）。
    ```python
    self.out_features = len(keep_indices)
    self.weight = nn.Parameter(new_weight)
    self.bias = nn.Parameter(new_bias)
    ```
4.  **元数据重置：**
    *   `fisher_score` 也必须同步切片。

---

### 2.3 算法三：优化器状态迁移 (Optimizer State Migration)
**这是本架构的心脏。** 必须在 `Layer.prune()` 被调用后，立即在 `Optimizer` 外部执行此操作。

**函数签名：**
`patch_optimizer_for_layer(optimizer, layer, old_param_refs, keep_indices)`

**详细逻辑：**
1.  **定位参数组：**
    遍历 `optimizer.param_groups`，找到包含 `old_param_refs['weight']` 的 group。
2.  **状态提取：**
    ```python
    state = optimizer.state[old_param_refs['weight']]
    # Adam 的 state 通常包含: 'step', 'exp_avg', 'exp_avg_sq'
    ```
3.  **状态切片 (Slicing)：**
    对于 `exp_avg` (Shape: `[N_out, N_in]`)：
    ```python
    new_exp_avg = state['exp_avg'][keep_indices, :].clone()
    ```
    对于 `exp_avg_sq`：同上。
4.  **状态注入 (Injection)：**
    *   **能够复用旧 Key 吗？** 不能，因为 `self.weight` 已经是新的 Parameter 对象了。
    *   **操作：**
        ```python
        # 删除旧 Key
        del optimizer.state[old_param_refs['weight']]
        
        # 建立新 Key
        new_param = layer.weight
        optimizer.state[new_param] = {
            'step': state['step'],
            'exp_avg': new_exp_avg,
            'exp_avg_sq': new_exp_avg_sq
        }
        
        # 更新 param_groups 列表
        group['params'][index_of_old] = new_param
        ```

---

### 2.4 算法四：物理再生 (Physical Regrowth)
**目标：** 在网络中开辟新的“空”容量，供后续训练填充。

**策略：** **零初始化 (Zero Initialization)**
*   不同于随机初始化（会破坏当前 Loss），零初始化意味着新神经元在诞生的第一帧，输出为 0，对 Loss 的贡献为 0，梯度为 0。
*   **如何打破对称性？** 依靠后续训练中的随机梯度噪声，或者在零附近添加极小的 $\epsilon$ 扰动。

**操作步骤：**
1.  **计算增长量：** `n_new = int(current_neurons * growth_rate)`
2.  **创建新权重：**
    ```python
    # Weight: [N_new, N_in]
    # 使用 Kaiming Init 的极小缩放版，避免一开始就影响输出
    extension_weight = torch.randn(n_new, self.in_features) * 1e-6 
    extension_bias = torch.zeros(n_new)
    ```
3.  **物理拼接 (Concatenation)：**
    ```python
    new_weight = torch.cat([self.weight.data, extension_weight], dim=0)
    new_bias = torch.cat([self.bias.data, extension_bias], dim=0)
    ```
4.  **优化器同步：**
    *   旧参数部分：保留原动量。
    *   新参数部分：**动量置零** (`torch.zeros_like(extension_weight)`)。
    *   将两者拼接后注入优化器。

---

## 3. 级联同步协议 (Cascade Protocol) - v2.2 Update

本章节已更新，以支持 ResNet 和 BN 同步。

### 3.1 协议概览

网络拓扑变动涉及三种角色：
1.  **Master (主导者):** 决定生死的层（通常是 `LifeConv2d` 或 `LifeLinear`）。
2.  **Slave (从属者):** 必须无条件跟随 Master 变动的层（通常是 `LifeBatchNorm` 或 `LifeAdapter`）。
3.  **Successor (继承者):** 必须调整输入维度以匹配 Master 输出的层（下一层 Conv/Linear）。

### 3.2 握手流程 (Updated)

当 `Master` 执行 Prune/Grow 时，必须通过 `EvolutionaryOptimizerWrapper` 触发以下联动：

1.  **Sync 1: BN 同步 (Master -> BN)**
    *   如果 Master 后紧跟 BN，BN 必须执行相同的 `prune_channels` 或 `grow_channels`。
    *   **关键修复：** 必须同时修改 BN 的 `running_mean` 和 `running_var`。

2.  **Sync 2: Adapter 同步 (Master -> Adapter)** (ResNet 专用)
    *   在强制适配器模式下，Residual Block 的 Adapter 必须作为 Slave，执行相同的 Output Channel 变动。
    *   这确保了 $y = F(x) + Adapter(x)$ 的维度一致性。

3.  **Sync 3: Input 同步 (Master -> Successors)**
    *   **关键更新 (v2.2):** 支持 **One-to-Many** 依赖。一个 Master 可以有多个 Successors（例如 ResNet 中 Initial Conv 输出到 Layer1.Conv1 和 Layer1.Adapter）。
    *   所有 Successors 必须执行 `prune_in_channels` 或 `grow_in_channels`。

### 3.3 依赖图管理
`EvolutionaryOptimizerWrapper` 现在维护一个更复杂的依赖图：
*   `chain_map`: `Dict[Master, List[Successor]]` (Input Sync)
*   `bn_map`: `Dict[Master, BN]` (BN Sync)
*   `adapter_map`: `Dict[Master, Adapter]` (Adapter Sync)

---

## 4. 异常处理规范

| 异常情况 | 现象 | 解决方案 |
| :--- | :--- | :--- |
| **Shape Mismatch** | `RuntimeError: size mismatch` | 检查 `param_groups` 中的 Parameter 对象是否已更新为最新的 Tensor。 |
| **BN Mismatch** | `running_mean should contain X elements` | 检查 BN 是否注册到了 `bn_map` 中并正确触发了同步。 |
| **Conv Dim Mismatch** | `expected input[...] to have X channels, but got Y` | 检查 One-to-Many 依赖是否正确建立，确保所有分支的输入层都同步生长。 |
| **Linear Sync Fail** | `RuntimeError: mat1 and mat2 shapes...` | 检查 `OptimizerWrapper` 中是否正确导入了 `LifeLinear` 类，导致 `isinstance` 检查失败。 |
| **Pruned=0** | 参数只增不减，参数量爆炸 | Fisher Score 下溢死锁。确保在计算 Score 时加入了随机噪声 (`1e-7`) 以打破平局。 |

---

## 5. 超参数规范 (Hyperparameters)

所有魔术数字（Magic Numbers）必须在 `config` 字典中定义，严禁硬编码。

| 参数名 | 推荐值 | 描述 |
| :--- | :--- | :--- |
| `pruning_rate` | 0.1 (10%) | 每次手术切除 Fisher 分数最低的比例 |
| `growth_rate` | 0.1 (10%) | 每次手术再生的比例 |
| `T_interval` | 100 steps | 手术间隔（过短会导致优化不稳定） |
| `T_warmup` | 1000 steps | 初始预热期，不进行任何进化 |
| `init_noise_scale` | 1e-5 | 新生神经元的初始化噪声标准差 |
| `fisher_beta` | 0.99 | Fisher 分数的 EMA 衰减因子 |
| `tie_break_noise` | 1e-7 | 用于打破 Fisher Score 平局的微小噪声 |

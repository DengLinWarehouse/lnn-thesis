# LNN 技术规格说明书 v1.0 (Technical Specification)

**版本：** 1.0
**日期：** 2025-11-28
**状态：** Approved for Coding
**核心模块：** `LifeLinear`, `LifeAdapter`, `EvolutionaryOptimizer`

> **声明：** 本项目目前主要聚焦于单机单卡（Single GPU）环境下的动态物理稀疏化功能验证。**暂时不考虑支持分布式训练（DDP/Multi-GPU）**。所有规范仅适用于单设备执行环境。

---

## 1. 核心原子类：`LifeLinear`

**定位：** 能够动态改变自身 `weight` 和 `bias` 形状的原子层，且不丢失梯度历史信息。

### 1.1 类定义与属性

```python
class LifeLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        # 必须使用 Parameter，但后续会动态替换这个对象
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
        
        # 状态追踪
        self.active = True  # 该层是否参与进化
        self.imp_history = [] # 存储最近 N 步的 Fisher Score
```

### 1.2 关键接口方法

#### `compute_fisher_score(self, activation_grad, activation_value) -> Tensor`
*   **功能：** 计算并累积神经元的重要性分数。
*   **公式：** $Score = (g_i \cdot z_i)^2$ (Batch维度平均)。
*   **时机：** 在 `backward()` 钩子或 Trainer 的专门步骤中调用。

#### `prune_neurons(self, optimizer, indices_to_remove: List[int])`
*   **功能：** 物理删除指定的输出神经元（Rows of Weight）。
*   **参数：**
    *   `optimizer`: 必须传入，用于同步删除动量状态。
    *   `indices_to_remove`: 待删除的神经元索引列表。
*   **流程：**
    1.  从 `optimizer.state[self.weight]` 中提取 `exp_avg` 和 `exp_avg_sq`。
    2.  创建新的 `new_weight` (Shape: $N_{new} \times N_{in}$)，保留未删除的行。
    3.  对 optimizer state 执行同样的切片操作。
    4.  **关键原子操作：**
        ```python
        self.weight = nn.Parameter(new_weight)  # 替换层参数
        optimizer.state[self.weight] = patched_state # 替换优化器状态 (需处理 id 映射)
        ```
    5.  调用 `torch.cuda.empty_cache()` 处理碎片。

#### `grow_neurons(self, optimizer, n_new: int, strategy='noise')`
*   **功能：** 增加新神经元。
*   **策略：**
    *   `'noise'`: $W_{new} \sim \mathcal{N}(0, \epsilon)$
    *   `'identity'`: 用于 Adapter，尝试模拟恒等映射。
*   **优化器处理：** 新参数的动量状态初始化为 0。

---

## 2. 维度适配器：`LifeAdapter`

**定位：** 解决 ResNet 结构中 $F(x)$ 与 $x$ 维度不匹配的问题。

### 2.1 逻辑流程
*   在 `LifeResidualBlock` 中：
    ```python
    y = self.adapter(x) + self.layer(x)
    ```
*   `adapter` 默认为 `Identity` (当维度匹配时)。
*   当 `layer` 发生剪枝/生长，导致 `layer.out_features != x.shape[1]` 时：
    1.  `adapter` 自动升级为 $1 \times 1$ `LifeLinear`。
    2.  `adapter` 的目标输出维度强制同步为 `layer.out_features`。

---

## 3. 优化器包装器：`EvolutionaryOptimizer`

**定位：** 许多底层操作需要直接 hack `torch.optim.Optimizer` 的内部字典。

### 3.1 核心职责
*   **ID 映射管理：** PyTorch 优化器使用 `Parameter` 对象的内存地址 (id) 作为 Key。当 `LifeLinear` 替换了 `self.weight` (新对象)，旧的 Key 在优化器中就失效了。
*   **Patching 接口：** 提供 `update_parameter_state(old_param, new_param, new_state)` 方法，负责清理旧 Key，注册新 Key。

---

## 4. 显存管理策略

1.  **Surgery Phase:**
    *   执行 `model.cpu()` (可选，如果显存极其紧张)。
    *   执行物理切片。
    *   执行 `gc.collect()` 和 `torch.cuda.empty_cache()`。
    *   执行 `model.cuda()`。
2.  **Rationale:** 虽然慢，但保证了显存曲线的真实下降，通过消除碎片化来验证理论。

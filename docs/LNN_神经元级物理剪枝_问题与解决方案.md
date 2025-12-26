# LNN 神经元级物理剪枝 - 问题与解决方案

**Neuron-level Physical Pruning for Life Neural Network - Problems & Solutions**

**文档状态：** ✅ 实现完成 (Implementation Complete)  
**创建日期：** 2025-12-17  
**版本：** v1.3  
**基于代码版本：** LNN v2.7

---

## 目录

1. [概述](#1-概述)
2. [问题分类总览](#2-问题分类总览)
3. [致命级问题 (Fatal)](#3-致命级问题-fatal)
4. [严重级问题 (Critical)](#4-严重级问题-critical)
5. [中等级问题 (Moderate)](#5-中等级问题-moderate)
6. [已知限制 (Known Limitations)](#6-已知限制-known-limitations)
7. [调试技巧与排查流程](#7-调试技巧与排查流程)
8. [网络层支持矩阵 (Layer Support Matrix)](#8-网络层支持矩阵-layer-support-matrix)
9. [实战排错日志 (Implementation Fix Log)](#9-实战排错日志-implementation-fix-log)
10. [版本更新日志](#10-版本更新日志)

---

## 1. 概述

本文档记录了 LNN（Life Neural Network）神经元级物理剪枝功能在实现过程中遇到的所有问题、解决方案及其理论背景。旨在为后续开发者提供完整的问题排查参考和设计决策依据。

### 1.1 核心技术概述

**神经元级物理剪枝** 是 LNN 的核心创新，与传统的 Mask 置零方法不同：

| 特性 | 传统剪枝 | LNN 物理剪枝 |
|------|----------|--------------|
| 内存节省 | ❌ 无（Mask 占用内存） | ✅ 真实释放 |
| 计算节省 | ❌ 无（仍需乘 0） | ✅ 真实跳过 |
| 参数张量 | 固定形状 | **动态形状变化** |
| 优化器兼容 | 无需处理 | **必须状态迁移** |

### 1.2 涉及的核心模块

```
src/core/
├── life_linear.py        # LifeLinear 原子操作层
├── life_conv.py          # LifeConv2d 原子操作层
├── life_batchnorm.py     # LifeBatchNorm2d（同步层）
├── optimizer_patch.py    # OptimizerPatcher（状态迁移工具）
├── optimizer_wrapper.py  # EvolutionaryOptimizerWrapper（全局控制器）

src/monitoring/
├── mitosis_tracker.py    # MitosisTracker（分裂追踪器）

src/utils/
├── fisher.py             # FisherImportanceEvaluator（重要性评估）
```

---

## 2. 问题分类总览

| ID | 问题名称 | 严重级别 | 状态 | 影响 |
|----|----------|----------|------|------|
| P001 | Adam 方差陷阱 (Variance Trap) | 🔴 Fatal | ✅ 已修复 | Loss = NaN |
| P002 | 幽灵梯度与动量对齐 (Ghost Gradients) | 🔴 Fatal | ✅ 已修复 | 训练发散 |
| P003 | ResNet 维度爆炸 (Dimension Explosion) | 🟠 Critical | ✅ 已修复 | RuntimeError |
| P004 | 依赖链断裂 (Chain Breakage) | 🟠 Critical | ✅ 已修复 | RuntimeError |
| P005 | DHI 高但无用 (High-DHI Uselessness) | 🟡 Moderate | ✅ 已修复 | 无效生长 |
| P006 | 手术后不稳定 (Post-Surgery Instability) | 🟡 Moderate | ✅ 已修复 | 精度波动 |
| P007 | Fisher Score 归零 | 🟡 Moderate | 📖 已文档化 | 剪枝失效 |
| P008 | DDP 同步墙 (Synchronization Wall) | 🔴 Fatal | ⏸️ 暂缓 | 多卡崩溃 |

---

## 3. 致命级问题 (Fatal)

### 3.1 P001: Adam 方差陷阱 (Variance Trap)

#### 问题描述

当使用 Adam 优化器并执行神经元生长（Regrowth）操作时，新神经元的 `exp_avg_sq`（方差估计）被初始化为 **0**，导致 Adam 更新公式中的分母趋近于 0，引发**梯度爆炸**。

```
Adam 更新公式：
Δw = η / √(exp_avg_sq + ε) × exp_avg

当 exp_avg_sq ≈ 0 时：
Δw ≈ η / √ε × exp_avg → 巨大更新
```

#### 复现条件

1. 使用 Adam/AdamW 优化器
2. 执行 `grow_out_dim()` 或 `grow_in_dim()`
3. 新神经元参与训练的第一步

#### 症状表现

```
Epoch 1: Loss = 2.3026
Epoch 2: Loss = 1.8432  (执行 Regrowth)
Epoch 3: Loss = nan     ← 方差陷阱触发
```

#### 根因分析

在 `optimizer_patch.py` 的原始实现中：

```python
# ❌ 错误实现
for key, value in old_state.items():
    if isinstance(value, torch.Tensor):
        # 所有状态（包括 exp_avg_sq）都用零填充
        padding = torch.zeros(pad_shape, device=value.device, dtype=value.dtype)
        new_state[key] = torch.cat([value, padding], dim=dim)
```

对于 `exp_avg`（动量），零初始化是正确的——新神经元没有历史梯度方向。但对于 `exp_avg_sq`（方差），零初始化是**灾难性**的。

#### 解决方案

**策略：** 使用当前层现有神经元的**平均方差**初始化新神经元的 `exp_avg_sq`。

```python
# ✅ 修复后实现 (optimizer_patch.py v2.5)
for key, value in old_state.items():
    if isinstance(value, torch.Tensor):
        pad_shape = list(value.shape)
        pad_shape[dim] = n_new
        
        # 关键修复：区分 exp_avg 和 exp_avg_sq
        if 'exp_avg_sq' in key:
            # 使用层平均方差初始化
            current_mean = value.mean(dim=dim, keepdim=True)
            repeat_shape = [1] * len(pad_shape)
            repeat_shape[dim] = n_new
            padding = current_mean.repeat(repeat_shape)
        else:
            # exp_avg（动量）保持为 0
            padding = torch.zeros(pad_shape, device=value.device, dtype=value.dtype)
        
        new_state[key] = torch.cat([value, padding], dim=dim)
```

#### 理论依据

$$V_{new} = \mathbb{E}[V_{existing}] = \frac{1}{N} \sum_{i=1}^{N} V_i$$

- 新神经元继承"合理"的学习率：$\eta_{eff} \approx \eta / \sqrt{V_{avg}}$
- 避免梯度爆炸：$\Delta w$ 与现有神经元在同一数量级
- 随着训练进行，$V_{new}$ 会自然调整到该神经元的真实方差

#### 验证测试

```python
# test/test_adam_variance_stability.py
def test_growth_no_nan():
    """验证生长后 Loss 不会变成 NaN"""
    model = SimpleModel()
    optimizer = torch.optim.Adam(model.parameters())
    
    # 训练几步，积累 Adam 状态
    for _ in range(10):
        loss = model(x).sum()
        loss.backward()
        optimizer.step()
    
    # 执行生长
    model.fc.grow_out_dim(optimizer, n_new=5)
    
    # 继续训练 —— 关键点：Loss 不应变成 NaN
    for _ in range(10):
        loss = model(x).sum()
        assert not torch.isnan(loss), "Loss became NaN after growth!"
```

---

### 3.2 P002: 幽灵梯度与动量对齐 (Ghost Gradients & Momentum Alignment)

#### 问题描述

在 Mitosis（神经元分裂）策略中，如果子神经元继承了父神经元的**动量**（`exp_avg`），会产生"幽灵梯度"效应——子神经元被推向父神经元过去的优化方向，而非自身应该探索的新方向。

#### 症状表现

1. **分化失败：** 子神经元与父神经元权重高度相似（CosSim > 0.95）
2. **DHI 低：** 即使经过数百步训练，DHI 仍低于阈值
3. **有效参数浪费：** 新增的神经元实际上是父神经元的"影子"

#### 根因分析

```
初始状态：
Parent: w_p, momentum = m_p (指向某个方向)

分裂后（错误实现）：
Parent: w_p - δ,  momentum = m_p
Child:  w_p + δ,  momentum = m_p  ← 错误！Child 继承了 Parent 的动量

问题：
- Parent 的下一步更新：w_p - δ - lr * m_p → 向原方向移动
- Child 的下一步更新：w_p + δ - lr * m_p → 也向原方向移动
- 两者移动方向相同！无法分化！
```

#### 解决方案

**策略 1：** 子神经元动量重置为 0。

```python
# optimizer_patch.py
if 'exp_avg' in key or 'momentum_buffer' in key:
    # 新神经元动量为 0，从零开始积累
    padding = torch.zeros(pad_shape, device=value.device, dtype=value.dtype)
```

**策略 2（理论优化）：** 对称扰动动量（未实现）。

```
Parent momentum: m_p - δ_m (减去扰动)
Child momentum:  -m_p + δ_m (反向 + 扰动)
```

这样两者会被"推开"。但实现复杂，当前采用策略 1。

#### 理论依据

- **新神经元无历史：** 子神经元虽然权重继承自父神经元，但其"存在"是新的，不应继承过去的"惯性"
- **打破对称性：** 通过正交噪声初始化权重 + 零动量，确保初始梯度方向不同
- **自然分化：** 随着训练进行，子神经元会积累自己的动量方向

#### 相关代码

```python
# life_linear.py - grow_out_dim() - Mitosis Strategy
# 正交噪声初始化
noise = torch.randn_like(parent_weights)
# 正交化: noise = noise - proj(noise, w)
w_flat = parent_weights.flatten(1)
n_flat = noise.flatten(1)
dot_nw = (n_flat * w_flat).sum(dim=1, keepdim=True)
dot_ww = (w_flat * w_flat).sum(dim=1, keepdim=True) + 1e-8
proj = (dot_nw / dot_ww) * w_flat
noise_ortho = (n_flat - proj).view_as(parent_weights)

# 对称扰动
extension_weight = parent_weights + final_noise
parent_new_weights = parent_weights - final_noise
```

---

### 3.3 P008: DDP 同步墙 (Synchronization Wall)

#### 问题描述

在分布式数据并行（DDP）训练中，每个 GPU 维护模型的一个副本。当执行物理剪枝/生长时，各 GPU 上的模型结构可能不一致，导致：

1. **AllReduce 崩溃：** 梯度张量形状不匹配
2. **BN 统计失效：** `running_mean` 维度不一致
3. **非确定性：** 各 Rank 的 Fisher Score 不同，剪枝决策不同

#### 当前状态：⏸️ 暂缓实现

**原因：** 单机单卡功能验证优先。DDP 支持需要大量额外代码和测试。

#### 理论解决方案：Rank-0 独裁制

```
1. All Ranks 计算 Fisher Score
2. Rank-0 收集所有 Scores，做出全局剪枝决策
3. Rank-0 广播决策（keep_indices）到所有 Ranks
4. 所有 Ranks 执行相同的物理操作
5. 同步 BN 统计
```

#### 相关代码位置（预留）

```python
# optimizer_wrapper.py - prune_global() 中预留的 DDP 占位符
# [DDP] TODO: Gather scores from all ranks
# [DDP] TODO: Broadcast keep_indices
# [DDP] TODO: Sync BN running stats
```

---

## 4. 严重级问题 (Critical)

### 4.1 P003: ResNet 维度爆炸 (Dimension Explosion)

#### 问题描述

ResNet 的残差连接要求 `x + F(x)` 两侧维度匹配。当内部层（如 `conv1` 或 `conv2`）发生剪枝/生长时，跳跃连接维度不变，导致 `RuntimeError: size mismatch`。

```python
# ResNet Block 结构
def forward(self, x):
    identity = x
    out = self.conv1(x)   # 假设 out_channels 从 64 变成 48
    out = self.bn1(out)
    out = self.relu(out)
    out = self.conv2(out)  # out_channels 从 64 变成 48
    out = self.bn2(out)
    
    # BUG: identity 是 64 通道，out 是 48 通道
    out += identity        # RuntimeError!
    return out
```

#### 解决方案：LifeAdapter

引入动态投影层 `LifeAdapter`，在维度不匹配时自动插入 1×1 卷积进行投影。

```python
class LifeAdapter(nn.Module):
    """
    动态维度适配器 - 处理残差连接维度不匹配
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        
        if in_channels != out_channels or stride != 1:
            self.projection = LifeConv2d(in_channels, out_channels, 
                                         kernel_size=1, stride=stride, bias=False)
            self.bn = LifeBatchNorm2d(out_channels)
        else:
            self.projection = None
            self.bn = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.projection is not None:
            return self.bn(self.projection(x))
        return x
    
    def sync_channels(self, new_out_channels: int, optimizer: Optimizer):
        """同步输出通道数 - 当主干网络剪枝时调用"""
        if new_out_channels == self.out_channels:
            return
        # ... 动态调整 projection 层
```

#### 注册方式

```python
# 构建依赖关系
wrapper.register_adapter(block.conv2, block.adapter)
wrapper.chain_layers(block.conv2, block.adapter.projection)
```

---

### 4.2 P004: 依赖链断裂 (Chain Breakage)

#### 问题描述

神经元级剪枝涉及**级联同步**：当 Layer A 的输出维度变化时，所有以 A 为输入的层都必须同步调整输入维度。如果依赖关系未正确注册，会导致 `RuntimeError: mat1 and mat2 shapes cannot be multiplied`。

#### 依赖关系类型

| 类型 | API | 作用 |
|------|-----|------|
| **Output-Input Chain** | `chain_layers(A, B)` | A 输出变化 → B 输入同步 |
| **Output-BN Sync** | `register_bn(A, bn)` | A 输出变化 → BN 参数同步 |
| **Output-Adapter Sync** | `register_adapter(A, adapter)` | A 输出变化 → Adapter 投影层同步 |

#### 典型错误示例

```python
# ❌ 错误：未注册依赖
class SimpleModel(nn.Module):
    def __init__(self):
        self.fc1 = LifeLinear(784, 256)
        self.fc2 = LifeLinear(256, 128)  # 依赖 fc1 的输出

wrapper = EvolutionaryOptimizerWrapper(optimizer, model)
# 忘记 chain_layers！
wrapper.prune_global(0.2)  # RuntimeError: fc2.in_features != fc1.out_features
```

```python
# ✅ 正确：注册依赖
wrapper.chain_layers(model.fc1, model.fc2)
wrapper.prune_global(0.2)  # OK
```

#### ResNet 完整依赖链示例

```python
for block in model.blocks:
    # 1. Conv-BN 同步
    wrapper.register_bn(block.conv1, block.bn1)
    wrapper.register_bn(block.conv2, block.bn2)
    
    # 2. Conv 级联（内部）
    wrapper.chain_layers(block.conv1, block.conv2)
    
    # 3. Adapter 同步（残差连接）
    wrapper.register_adapter(block.conv2, block.downsample)
    
    # 4. 跨 Block 级联
    if prev_block:
        wrapper.chain_layers(prev_block.conv2, block.conv1)
    prev_block = block
```

---

## 5. 中等级问题 (Moderate)

### 5.1 P005: DHI 高但无用 (High-DHI Uselessness)

#### 问题描述

原始的 DHI（Differentiation Health Index）仅衡量**几何差异性**（权重余弦相似度、激活 CKA 等），但未考虑**功能贡献**。一个新神经元可能与父神经元权重不同（DHI 高），但对 Loss 没有任何贡献——它可能只是学到了噪声。

#### 症状表现

```
[MitosisTracker] Pair (0, 15, 256) SUCCESS (DHI=0.82)
但实际检查：
- 该神经元 Fisher Score ≈ 0
- 激活值均值 ≈ 0
- 对输出无影响
```

#### 解决方案：EDHI (Effective DHI)

引入 **Utility Gate**，将 Fisher Score（功能贡献）纳入评估：

$$\text{EDHI} = \text{DHI} \times \text{UtilityGate}$$

**Utility Gate 定义：**

$$\text{UtilityGate} = \sigma\left( \frac{F_{child} - 0.5 \cdot \bar{F}}{ 0.5 \cdot \bar{F}} \right)$$

其中：
- $F_{child}$：子神经元的 Fisher Score
- $\bar{F}$：层平均 Fisher Score
- $\sigma$：Sigmoid 函数（斜率 k=2）

**解读：**
- 当 $F_{child} = \bar{F}$ 时，UtilityGate ≈ 0.73（中等）
- 当 $F_{child} \ll \bar{F}$ 时，UtilityGate → 0（惩罚无用神经元）
- 当 $F_{child} \gg \bar{F}$ 时，UtilityGate → 1（奖励有用神经元）

#### Warmup 保护期

新神经元刚诞生时，Fisher Score 尚未积累，直接应用 UtilityGate 会误杀。因此设置 **Warmup 期**（默认 100 步），在此期间 UtilityGate 强制为 1.0。

```python
# mitosis_tracker.py
is_warmup = age < 100
dhi, utility, edhi = self.compute_edhi(
    layer, idx1, idx2,
    fisher_score=fisher_score if not is_warmup else None  # Warmup 期不计算 Utility
)
```

---

### 5.2 P006: 手术后不稳定 (Post-Surgery Instability)

#### 问题描述

每次结构变化（剪枝/生长）后，模型的特征表示和优化器状态都发生了突变。如果立即继续高强度训练或进行下一次手术，可能导致：

1. **Loss 震荡**
2. **精度骤降后难以恢复**
3. **连续手术累积不稳定性**

#### 解决方案：Healing Phase（愈合期）

每次手术后，强制进入"愈合期"，期间：

1. **禁止手术：** 暂停所有 Pruning/Regrowth
2. **学习率预热（可选）：** 全局 LR 暂时降低 50%，然后线性回升
3. **EDHI 保护：** 不计算或不惩罚新神经元的 EDHI

**推荐愈合期时长：** 100 - 500 Steps

```python
# 训练循环示例
HEALING_STEPS = 200
steps_since_last_surgery = float('inf')

for epoch in range(epochs):
    for batch in dataloader:
        # 训练步骤...
        
        # 检查是否可以手术
        if steps_since_last_surgery >= HEALING_STEPS:
            if should_prune(epoch):
                wrapper.prune_global(prune_ratio)
                steps_since_last_surgery = 0  # 重置计数器
        
        steps_since_last_surgery += 1
```

---

### 5.3 P007: Fisher Score 归零

#### 问题描述

Fisher Score 是剪枝决策的核心依据。如果 Score 全为 0，则剪枝会随机进行或完全失效。

#### 常见原因

| 原因 | 检查方法 | 解决方案 |
|------|----------|----------|
| Hook 未挂载 | `evaluator.hook_handle is None?` | 调用 `wrapper.attach_hooks()` |
| 模型在 eval 模式 | `model.training == False?` | 确保 `model.train()` |
| 无梯度流 | `loss.requires_grad == False?` | 检查 `with torch.no_grad()` 范围 |
| 数据未经过层 | 检查 `forward()` 路径 | 确保数据实际流经目标层 |

#### 诊断代码

```python
def diagnose_fisher(wrapper):
    for layer, evaluator in wrapper.evaluators.items():
        score = evaluator.get_score()
        if score is None or score.sum() == 0:
            print(f"[WARNING] {layer}: Fisher Score is ZERO!")
            print(f"  - Hook attached: {evaluator.hook_handle is not None}")
            print(f"  - Sample count: {evaluator.sample_count}")
```

---

## 6. 已知限制 (Known Limitations)

### 6.1 单机单卡优先

当前实现**不支持** DDP/多卡训练。相关理论设计已完成，代码实现暂缓。

### 6.2 最小神经元数限制

每层至少保留 1 个神经元，否则会导致维度为 0 的张量。

```python
# optimizer_wrapper.py - prune_global()
if hasattr(layer, 'out_features') and layer.out_features <= 1: continue
```

### 6.3 动态图兼容性

物理剪枝会改变 `nn.Parameter` 对象的身份（Python `id()` 变化），可能影响依赖于参数身份的代码（如 `grad_fn` 追踪）。

### 6.4 Checkpoint 兼容性

由于模型结构动态变化，标准的 `torch.save(model.state_dict())` 可能在 `load_state_dict()` 时失败。需要：

1. 保存结构元数据（各层维度）
2. 加载时先重建模型结构，再加载权重

---

## 7. 调试技巧与排查流程

### 7.1 快速问题诊断表

| 症状 | 可能原因 | 检查命令 | 解决方案 |
|------|----------|----------|----------|
| Loss = NaN | Adam 方差陷阱 | 检查是否使用最新 `optimizer_patch.py` | 更新代码 |
| RuntimeError: size mismatch | 依赖关系缺失 | 打印 `wrapper.chain_map` | 补全 `chain_layers()` |
| 显存不降 | PyTorch 缓存 | `nvidia-smi` | `torch.cuda.empty_cache()` |
| Fisher Score = 0 | Hook 未挂载 | `evaluator.hook_handle` | `model.train()` + `attach_hooks()` |
| 准确率骤降 | 手术过于激进 | 检查 `prune_ratio` | 降低剪枝率，增加 Healing |
| 参数量不减 | 调度器静默 | 检查 Scheduler 阶段 | 确认不在 warmup/cooldown |

### 7.2 完整排查流程

```
1. Loss = NaN?
   ├── Y → 检查 Adam 方差初始化 → 更新 optimizer_patch.py
   └── N → 继续

2. RuntimeError?
   ├── Y → 检查错误信息
   │       ├── "size mismatch" → 补全依赖链
   │       └── 其他 → 检查张量设备
   └── N → 继续

3. 训练不收敛?
   ├── 检查 Fisher Score
   │       ├── = 0 → Hook 问题
   │       └── ≠ 0 → 继续
   ├── 检查 Healing Phase
   │       ├── 无 → 添加愈合期
   │       └── 有 → 继续
   └── 检查超参数（prune_ratio, growth_ratio）

4. 精度低于预期?
   ├── 检查 EDHI 分布
   │       ├── 大量失败 → 调整 noise_scale
   │       └── 正常 → 继续
   └── 检查最终稀疏度是否合理
```

### 7.3 关键日志检查点

```python
# 推荐在代码中添加的检查点
print(f"[DEBUG] Layer {i}: out_features={layer.out_features}")
print(f"[DEBUG] Optimizer state keys: {optimizer.state[param].keys()}")
print(f"[DEBUG] exp_avg_sq stats: mean={v.mean():.6f}, min={v.min():.6f}")
print(f"[DEBUG] Fisher Score: sum={score.sum():.4f}, max={score.max():.4f}")
```

---

## 8. 网络层支持矩阵 (Layer Support Matrix)

本节详细记录神经元级进化和连接级进化分别支持哪些网络层类型。

### 8.1 支持矩阵总览

| 层类型 | 神经元级 | 连接级 | 文件位置 | 备注 |
|--------|:--------:|:------:|----------|------|
| **全连接层 (Linear)** | ✅ `LifeLinear` | ✅ `SparseLifeLinear` | `life_linear.py` / `sparse_life_linear.py` | 完整支持 |
| **2D卷积层 (Conv2d)** | ✅ `LifeConv2d` | ✅ `SparseLifeConv2d` | `life_conv.py` / `sparse_life_conv.py` | groups=1 |
| **2D批归一化 (BN2d)** | ✅ `LifeBatchNorm2d` | ✅ `SparseLifeBatchNorm2d` | `life_batchnorm.py` / `sparse_life_batchnorm.py` | 同步层 |
| **残差适配器** | ✅ `LifeAdapter` | ✅ `SparseLifeAdapter` | `life_resnet_block.py` / `sparse_life_adapter.py` | 辅助层 |
| **1D卷积层 (Conv1d)** | ❌ 未实现 | ❌ 未实现 | - | 可扩展 |
| **3D卷积层 (Conv3d)** | ❌ 未实现 | ❌ 未实现 | - | 可扩展 |
| **1D批归一化 (BN1d)** | ❌ 未实现 | ❌ 未实现 | - | 可扩展 |
| **层归一化 (LayerNorm)** | ❌ 未实现 | ❌ 不适用 | - | 需特殊处理 |
| **Attention 层** | ❌ 未实现 | ❌ 未实现 | - | 需架构设计 |
| **Embedding 层** | ❌ 未实现 | ❌ 未实现 | - | 可扩展 |
| **Depthwise Conv2d** | ❌ 不支持 | ❌ 不支持 | - | groups≠1 |

### 8.2 神经元级进化 (Neuron-level Evolution)

#### 8.2.1 LifeLinear - 动态全连接层

```python
# 位置: src/core/life_linear.py
class LifeLinear(nn.Module):
    """
    支持的操作:
    - prune_out_dim(): 输出神经元剪枝 (行剪枝)
    - grow_out_dim():  输出神经元生长 (行生长)
    - prune_in_dim():  输入维度剪枝 (列剪枝, 级联触发)
    - grow_in_dim():   输入维度生长 (列生长, 级联触发)
    """
```

**核心特性：**
- 权重张量形状：`[out_features, in_features]`
- 支持 Mitosis 策略（正交扰动分裂）
- 内置 `FisherImportanceEvaluator`
- 自动优化器状态迁移

#### 8.2.2 LifeConv2d - 动态2D卷积层

```python
# 位置: src/core/life_conv.py
class LifeConv2d(nn.Module):
    """
    支持的操作:
    - prune_out_channels(): 输出通道剪枝 (Filter Pruning)
    - grow_out_channels():  输出通道生长 (Filter Growth)
    - prune_in_channels():  输入通道剪枝 (Channel Pruning, 级联触发)
    - grow_in_channels():   输入通道生长 (Channel Growth, 级联触发)
    
    限制:
    - 仅支持 groups=1 (标准卷积)
    - 暂不支持 Depthwise Separable Convolution
    """
```

**核心特性：**
- 权重张量形状：`[out_channels, in_channels, kernel_h, kernel_w]`
- 支持 Mitosis 策略（正交扰动分裂）
- 内置 `FisherImportanceEvaluator`
- 可配合 `LifeBatchNorm2d` 使用

#### 8.2.3 LifeBatchNorm2d - 动态批归一化层

```python
# 位置: src/core/life_batchnorm.py
class LifeBatchNorm2d(nn.BatchNorm2d):
    """
    支持的操作:
    - prune_channels(): 通道剪枝 (同步上层 Conv)
    - grow_channels():  通道生长 (同步上层 Conv)
    
    注意: 这是一个"同步层"，不独立做剪枝决策，
          而是跟随其关联的 LifeConv2d 同步变化。
    """
```

**核心特性：**
- 同步更新 `weight`, `bias` 参数
- 同步更新 `running_mean`, `running_var` 统计量
- 通过 `wrapper.register_bn(conv, bn)` 注册关联

#### 8.2.4 LifeAdapter - 残差适配器

```python
# 位置: src/models/life_resnet_block.py
class LifeAdapter(nn.Module):
    """
    辅助层 - 处理 ResNet 残差连接的维度不匹配问题
    
    当主干网络通道数变化时，自动调整投影层
    """
```

### 8.3 连接级进化 (Connection-level Evolution)

#### 8.3.1 SparseLifeLinear - 稀疏动态全连接层

```python
# 位置: src/core/sparse_life_linear.py
class SparseLifeLinear(nn.Module):
    """
    支持的操作:
    - prune_connections(): 删除单个连接 (基于 keep_mask)
    - grow_connections():  添加新连接 (基于 new_edges)
    - prune_in_dim():      输入维度剪枝 (级联触发)
    - grow_in_dim():       输入维度生长 (级联触发)
    - prune_dead_neurons_with_callback(): 删除死亡神经元
    
    存储格式:
    - edge_indices: [2, num_connections] COO 索引 (row, col)
    - weight_values: [num_connections] 权重值 (可训练)
    """
```

**核心特性：**
- 使用 COO 稀疏格式存储权重
- 真正的物理删除（非 Mask 置零）
- 支持任意稀疏度
- 自动检测并删除"死亡神经元"（所有输出连接都被删除的神经元）

**重要性评估：**
```python
# 位置: src/core/connection_importance.py
class ConnectionImportanceEvaluator:
    """
    连接级 Fisher 重要性评估
    Importance[i] = |w[i]| * |∂L/∂w[i]|
    """
```

#### 8.3.2 SparseLifeConv2d - 稀疏动态卷积层

```python
# 位置: src/core/sparse_life_conv.py
class SparseLifeConv2d(nn.Module):
    """
    支持的操作:
    - prune_connections(): 删除单个连接
    - grow_connections():  添加新连接
    - prune_in_channels(): 输入通道剪枝 (级联触发)
    - grow_in_channels():  输入通道生长 (级联触发)
    - prune_dead_filters_with_callback(): 删除死亡滤波器
    
    存储格式:
    - connection_indices: [4, num_connections] (out_c, in_c, kh, kw)
    - connection_weights: [num_connections] 权重值 (可训练)
    
    注意:
    - 前向传播使用"密集权重 + 稀疏掩码"策略
    - 因为 PyTorch 对稀疏卷积的 GPU 支持有限
    """
```

**核心特性：**
- 连接索引为 4D：`(out_channel, in_channel, kernel_h, kernel_w)`
- 前向传播重建密集权重（GPU 效率考虑）
- 支持任意稀疏度
- 仅支持 `groups=1`

**重要性评估：**
```python
# 位置: src/core/sparse_life_conv.py
class ConvConnectionImportanceEvaluator:
    """
    卷积层连接级 Fisher 重要性评估
    Importance[i] = |connection_weights[i]| * |∂L/∂connection_weights[i]|
    """
```

#### 8.3.3 SparseLifeBatchNorm2d - 稀疏动态批归一化层

```python
# 位置: src/core/sparse_life_batchnorm.py
class SparseLifeBatchNorm2d(nn.BatchNorm2d):
    """
    配合 SparseLifeConv2d 使用的动态批归一化层
    
    支持的操作:
    - sync_prune_channels(): 当关联 Conv 删除死亡滤波器时同步
    - sync_grow_channels():  当关联 Conv 添加新滤波器时同步
    
    注册方式:
        wrapper.register_sparse_bn(conv_layer, bn_layer)
    """
```

**核心特性：**
- 与 `SparseLifeConv2d` 配合使用
- 当滤波器因连接级剪枝而"死亡"时，同步删除 BN 通道
- 自动处理 `weight`, `bias`, `running_mean`, `running_var`

#### 8.3.4 SparseLifeAdapter - 稀疏动态残差适配器

```python
# 位置: src/core/sparse_life_adapter.py
class SparseLifeAdapter(nn.Module):
    """
    配合连接级稀疏层使用的残差适配器
    
    结构:
        Input -> [1x1 Conv (SparseLifeConv2d)] -> [BN (SparseLifeBatchNorm2d)] -> Output
    
    支持的操作:
    - sync_prune_output(): 当主干网络删除死亡滤波器时同步
    - sync_grow_output():  当主干网络添加新滤波器时同步
    - sync_prune_input():  当前一层删除输出通道时同步
    - sync_grow_input():   当前一层添加输出通道时同步
    
    注册方式:
        wrapper.register_sparse_adapter(conv_layer, adapter)
    """
```

**核心特性：**
- 内部使用 `SparseLifeConv2d` 1x1 投影层
- 支持恒等初始化（当 in==out 且 stride==1）
- 包含 `SparseLifeResNetBlock` 示例实现

### 8.4 进化粒度对比

| 特性 | 神经元级 | 连接级 |
|------|----------|--------|
| **剪枝粒度** | 整行/整列（结构化） | 单个权重（非结构化） |
| **稀疏模式** | N:M 结构化稀疏 | 任意稀疏 |
| **GPU 效率** | ✅ 高（密集张量运算） | ⚠️ 中等（需重建密集权重） |
| **内存效率** | ✅ 高（物理删除整行/列） | ✅ 高（仅存储非零连接） |
| **理论最优性** | 次优（可能丢失重要连接） | 最优（保留所有重要连接） |
| **级联同步** | 必须（维度匹配） | 必须（维度匹配） |
| **死亡检测** | 自动（行/列全零） | 自动（神经元无输出连接） |

### 8.5 未支持的层类型及扩展建议

#### 8.5.1 Conv1d / Conv3d

**扩展方法：** 参考 `LifeConv2d` 实现，修改权重张量维度：
- Conv1d: `[out, in, kernel]`
- Conv3d: `[out, in, depth, height, width]`

#### 8.5.2 Depthwise Separable Convolution

**挑战：** `groups > 1` 时，输入输出通道不是全连接关系
**建议：** 分别处理 Depthwise 和 Pointwise 部分

#### 8.5.3 Attention / Transformer

**挑战：** Q/K/V 投影层可用 `LifeLinear`，但 Attention 矩阵需要特殊处理
**建议：** 
1. 将 Q/K/V 投影替换为 `LifeLinear`
2. 注意力头剪枝需要额外逻辑

#### 8.5.4 Embedding 层

**扩展方法：** 类似 `LifeLinear`，但需要处理离散索引
**建议：** 实现 `LifeEmbedding`，支持词向量维度剪枝

---

## 9. 实战排错日志 (Implementation Fix Log)

记录在 Phase 2/3 实验验证过程中遇到的具体代码实现错误及其修复。

### 9.1 缩进错误 (IndentationError)
- **位置：** `src/core/life_linear.py` (grow_in_dim), `src/core/optimizer_wrapper.py` (prune_global)
- **现象：** Python 语法错误，`expected an indented block`。
- **原因：** 在处理复杂逻辑（如 `try-except` 或 `if-else`）时，部分代码块缩进不正确。
- **修复：** 修正缩进层级，确保 `padding` 和 `all_scores` 等变量在正确的作用域内定义。

### 9.2 可视化器 API 不匹配
- **位置：** `experiments/phase2_mitosis_example.py`
- **现象：** `AttributeError: 'LNNVisualizer' object has no attribute 'plot_training_metrics'`。
- **原因：** `LNNVisualizer` 类经历了重构，旧方法名 `plot_training_metrics` 被弃用，改为更通用的 `plot_triple_metrics`。
- **修复：** 更新调用代码为 `visualizer.plot_triple_metrics(history)`。

### 9.3 调度器参数错位
- **位置：** `experiments/phase3_rcc_example.py`
- **现象：** `TypeError: AdaptiveEvolutionScheduler.__init__() got an unexpected keyword argument...`
- **原因：** 调度器类定义中的参数名（`base_prune_rate`）与调用时的参数名（`initial_prune_rate`）不一致。
- **修复：** 统一参数命名为 `base_prune_rate` 和 `base_grow_rate`，并确保传递 `total_epochs` 用于余弦退火计算。

### 9.4 拓扑度量计算类型错误
- **位置：** `src/monitoring/topology_metrics.py`
- **现象：** `TypeError: unsupported operand type(s) for *: 'float' and 'dict'`。
- **原因：** `compute_topology_health_score` 期望接收浮点数作为 `min_gradient_flow`，但传入了包含统计信息的字典。
- **修复：** 明确调用 `gradient_monitor.get_min_gradient_flow()` 获取标量值。

---

## 10. 版本更新日志

### v2.7 (2025-12-21)

- **混合粒度进化支持**
  - 新增 `evolve_all()` 统一进化接口，同时处理神经元级和连接级进化
  - 新增 `train_hybrid_evolution.py` 混合进化训练脚本
  - 支持神经元级层 (`LifeXxx`) 和连接级层 (`SparseLifeXxx`) 协同工作
  - 详细的进化日志输出（神经元变化、连接变化、稀疏度）

- **连接级进化扩展 BN 和 Adapter 支持**
  - 新增 `SparseLifeBatchNorm2d` - 配合 `SparseLifeConv2d` 使用的动态 BN
  - 新增 `SparseLifeAdapter` - 配合连接级稀疏层的残差适配器
  - 新增 `SparseLifeResNetBlock` - 完整的稀疏 ResNet Block 示例
  - 更新 `EvolutionaryOptimizerWrapper`:
    - 新增 `register_sparse_bn()` 方法
    - 新增 `register_sparse_adapter()` 方法
    - 更新 `_cascade_sync_sparse()` 支持 BN 和 Adapter 同步
    - 新增 `_cascade_grow_sparse()` 支持生长时的级联同步

- **扩展工具包 (v2.6 内容合并)**
  - 新增 `sparse_export.py` - 推理导出工具（CSR/Dense）
  - 新增 `growth_strategies.py` - 高级生长策略
  - 新增 `connection_edhi.py` - 连接级 EDHI
  - 新增 `sparse_checkpoint.py` - 动态检查点管理
  - 新增 `flatten_cascade.py` - Conv-FC 级联管理

- **新增文档**
  - `LNN_扩展任务规划书.md` - 后续扩展工作路线图

### v2.6 (2025-12-18)

- **新增网络层支持矩阵**
  - 详细记录神经元级/连接级进化支持的所有层类型
  - 添加进化粒度对比表
  - 添加未支持层类型的扩展建议

### v2.5 (2025-12-17)

- **[P001] 修复 Adam 方差陷阱**
  - `optimizer_patch.py`: `exp_avg_sq` 使用层平均方差初始化
  - 添加单元测试 `test_adam_variance_stability.py`

- **[P005] 引入 EDHI**
  - `mitosis_tracker.py`: 新增 `compute_edhi()` 方法
  - 添加 Utility Gate 和 Warmup 保护期

- **文档更新**
  - 所有文档添加 DDP 暂不支持声明
  - 创建本问题与解决方案文档
  - 新增 **实战排错日志** 章节

### v2.4 (2025-12-16)

- **[P003] LifeAdapter 实现**
  - 支持 ResNet 残差连接维度同步

- **[P004] 依赖链管理完善**
  - `chain_map`, `bn_map`, `adapter_map` 三件套

### v2.3 (2025-12-15)

- **基础神经元级剪枝功能**
  - `LifeLinear`, `LifeConv2d` 原子操作
  - `OptimizerPatcher` 基础状态迁移
  - `FisherImportanceEvaluator` 重要性评估

---

**文档维护者：** LNN Research Team  
**最后更新：** 2025-12-21

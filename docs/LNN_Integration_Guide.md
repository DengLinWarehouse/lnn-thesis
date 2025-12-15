# LNN (Life Neural Network) 完整技术集成指南

**版本：** v2.0 Academic Core
**适用范围：** 单机单卡 (Single GPU) 环境
**文档状态：** 生产就绪 (Production Ready)
**最后更新：** 2025-12-13

> **重要声明：** 本项目目前主要聚焦于单机单卡环境下的动态物理稀疏化功能验证。**暂时不考虑支持分布式训练 (DDP/Multi-GPU)**。

---

## 目录

1. [项目概述](#1-项目概述)
2. [理论基础](#2-理论基础)
3. [项目架构](#3-项目架构)
4. [快速开始](#4-快速开始)
5. [核心组件详解](#5-核心组件详解)
6. [集成三大定律](#6-集成三大定律)
7. [完整训练流程](#7-完整训练流程)
8. [高级功能与调优](#8-高级功能与调优)
9. [监控与可视化](#9-监控与可视化)
10. [实验操作指南](#10-实验操作指南)
11. [故障排除](#11-故障排除)
12. [API 参考](#12-api-参考)
13. [附录](#13-附录)

---

## 1. 项目概述

### 1.1 什么是 LNN？

LNN (Life Neural Network) 是一个基于 **动态物理稀疏化 (Dynamic Physical Sparsity)** 的神经网络框架。与传统的掩码剪枝 (Masking) 不同，LNN 在训练过程中能够 **物理地** 改变权重矩阵的形状 (Shape)，从而实现：

- ✅ **真实显存节省**：不是隐藏神经元，而是物理删除
- ✅ **真实计算加速**：矩阵乘法规模真正减小
- ✅ **动态拓扑搜索**：网络可以自动"生长"到最优结构

### 1.2 核心能力概览

| 组件 | 功能 | 文件位置 |
|------|------|----------|
| **LifeLinear** | 物理伸缩全连接层 | `src/core/life_linear.py` |
| **LifeConv2d** | 物理伸缩卷积层 | `src/core/life_conv.py` |
| **LifeBatchNorm2d** | 支持通道变化的批归一化 | `src/core/life_batchnorm.py` |
| **EvolutionaryOptimizerWrapper** | 进化控制器 (优化器状态迁移) | `src/core/optimizer_wrapper.py` |
| **OptimizerPatcher** | 状态迁移修补工具 | `src/core/optimizer_patch.py` |
| **MitosisTracker** | 有丝分裂追踪与 EDHI 计算 | `src/monitoring/mitosis_tracker.py` |
| **AdaptiveEvolutionScheduler** | 三阶段自适应调度器 | `src/schedulers/evolution_scheduler.py` |

### 1.3 与现有方法的关键区别

| 特性 | 传统剪枝 (Masking) | LNN (Physical) |
|------|-------------------|----------------|
| 显存占用 | 不变 | **真实下降** |
| 计算量 | 不变 (Sparse Ops 效率低) | **真实下降** |
| 网络生长 | 不支持 | ✅ 支持 (Mitosis) |
| 优化器兼容 | 无需处理 | **需要状态迁移** |

---

## 2. 理论基础

### 2.1 动态彩票假说 (Dynamic Lottery Ticket Hypothesis)

**传统理论 (Frankle & Carbin):**
> 大模型中包含一个稀疏子网络（"中奖彩票"），如果单独训练该子网络，可以达到与原模型相当的精度。

**LNN 进阶假设:**
> 我们不需要在训练前预设一个巨大的"奖池"（大模型），而是可以通过训练过程中的 **"动态拓扑搜索"**，让一个小规模网络自动"生长"并"迁移"到那张中奖彩票的形态。

### 2.2 Fisher 信息量近似

我们使用 Fisher 信息量来评估神经元的重要性，避免了一阶方法的缺陷。

**数学定义：**

第 $i$ 个神经元被移除后的 Loss 变化量：
$$\Delta \mathcal{L} \approx \frac{1}{2} \cdot H_{ii} \cdot z_i^2$$

由于 Hessian 计算昂贵，使用 Fisher 近似：
$$I_i \approx (g_i \cdot z_i)^2$$

其中：
- $g_i = \frac{\partial \mathcal{L}}{\partial z_i}$ 是激活值的梯度
- $z_i$ 是激活值

**为什么不用一阶方法？**
一阶近似 $S_i = |z_i| \cdot |\frac{\partial L}{\partial z_i}|$ 忽略了参数间的协方差（Co-adaptation），两个互相抵消的神经元会被误判为重要。

### 2.3 优化轨迹连续性

**挑战：** 改变网络结构 = 改变 Loss 地形。频繁变动会导致优化器跌出局部最优点。

**解决方案：** 引入 **手术恢复期 (Healing Phase)**

$$T_{evolution} = T_{accumulate} + T_{surgery} + T_{heal}$$

在手术后，必须冻结结构变化，仅更新权重，让优化器重新适应新的参数空间。

### 2.4 EDHI：有效分化健康指数

当神经元"分裂"（Mitosis）时，我们需要评估子神经元是否"健康"。

$$\text{EDHI} = \text{DHI} \times \text{UtilityGate}$$

- **DHI (分化指数):** 衡量几何差异性
  $$\text{DHI} = \alpha(1 - |\text{CosSim}|) + \beta(1 - \text{CKA})$$

- **UtilityGate (效用门控):** 衡量功能重要性
  $$\text{UtilityGate} = \text{Sigmoid}\left(\frac{\text{Fisher}_{child} - \text{Baseline}}{\tau}\right)$$

- **Time Window (保护期):** 在生长后的前 $T_{warmup}$ 步，强制 `UtilityGate = 1`，给子神经元成长的机会。

**意义：** 只有既不同于母体，又对 Loss 有贡献的神经元，才算分化成功。

---

## 3. 项目架构

### 3.1 目录结构

```text
DynamicPhysicalSparsity/
├── src/
│   ├── core/                       # 核心原子算子与优化器封装
│   │   ├── life_linear.py          # LifeLinear (物理伸缩全连接层)
│   │   ├── life_conv.py            # LifeConv2d (物理伸缩卷积层)
│   │   ├── life_batchnorm.py       # LifeBatchNorm2d (支持通道变化的BN)
│   │   ├── optimizer_wrapper.py    # EvolutionaryOptimizerWrapper
│   │   └── optimizer_patch.py      # OptimizerPatcher (状态迁移工具)
│   │
│   ├── models/                     # 模型定义示例
│   │   ├── life_resnet.py          # 支持动态稀疏的 ResNet 实现
│   │   └── life_resnet_block.py    # 包含 Adapter 的 ResNet Block
│   │
│   ├── monitoring/                 # 监控与指标计算
│   │   ├── mitosis_tracker.py      # 有丝分裂追踪与 EDHI 计算
│   │   ├── rcc_analyzer.py         # 层间耦合分析 (RCC)
│   │   ├── gradient_flow.py        # 梯度流监控
│   │   └── topology_metrics.py     # 拓扑熵与健康度计算
│   │
│   ├── schedulers/                 # 进化调度器
│   │   ├── evolution_scheduler.py  # AdaptiveEvolutionScheduler
│   │   └── checkpoint_manager.py   # 检查点管理器
│   │
│   ├── analysis/                   # 分析与可视化
│   │   └── visualization.py        # LNNVisualizer
│   │
│   └── utils/
│       └── fisher.py               # Fisher 信息量计算工具
│
├── experiments/                    # 实验脚本
│   ├── phase1_monitoring_example.py
│   ├── phase2_mitosis_example.py
│   ├── phase3_rcc_example.py       # 推荐参考
│   └── baseline_comparison.py
│
├── test/                           # 单元测试
│   ├── test_core_layers_new.py
│   ├── test_optimizer_wrapper.py
│   └── test_adam_variance_stability.py
│
└── docs/                           # 文档
    ├── LNN_Integration_Guide.md    # 本文档
    ├── LNN_架构重构白皮书.md
    ├── LNN_核心算法实现规范.md
    ├── LNN_高级优化策略_v2.4.md
    └── LNN_技术规格说明书_v1.md
```

### 3.2 依赖关系图

```
                    ┌─────────────────────┐
                    │EvolutionaryOptimizer│
                    │      Wrapper        │
                    └──────────┬──────────┘
                               │ 管理
        ┌──────────────────────┼──────────────────────┐
        ▼                      ▼                      ▼
┌───────────────┐      ┌───────────────┐      ┌───────────────┐
│  LifeLinear   │      │  LifeConv2d   │      │LifeBatchNorm2d│
└───────┬───────┘      └───────┬───────┘      └───────────────┘
        │                      │
        │ 调用                 │ 调用
        ▼                      ▼
┌───────────────────────────────────────┐
│         OptimizerPatcher              │
│   (状态迁移: 动量/方差 切片/拼接)      │
└───────────────────────────────────────┘
```

---

## 4. 快速开始

> **5 分钟上手：** 如果您只想快速体验 LNN，请按以下步骤操作：
> 1. 安装依赖 (4.1)
> 2. 运行 Hello World 示例 (4.2)
> 3. 观察控制台输出中的 "Pruned X neurons" 信息
> 
> 如果想深入理解原理，请阅读第 5-6 章。

### 4.1 环境准备

```bash
# 克隆项目
git clone <your-repo-url>
cd DynamicPhysicalSparsity

# 创建 Conda 环境 (推荐)
conda create -n life_nn python=3.9
conda activate life_nn

# 安装依赖
pip install torch torchvision  # PyTorch 1.10+
pip install pandas matplotlib seaborn numpy

# 设置 PYTHONPATH
# Windows PowerShell:
$env:PYTHONPATH = "$env:PYTHONPATH;$(pwd)"
# Linux/macOS:
export PYTHONPATH=$PYTHONPATH:.
```

### 4.2 最小化示例 (Hello World)

将一个普通的 Linear 模型转换为 LNN 模型只需 **三步**：
1.  替换层定义 (`nn.Linear` -> `LifeLinear`)
2.  包装优化器 (`EvolutionaryOptimizerWrapper`)
3.  在训练循环中插入手术逻辑 (`prune/grow`)

```python
import torch
import torch.nn as nn
import torch.optim as optim
from src.core.life_linear import LifeLinear
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

# ========== Step 1: 定义 LNN 模型 ==========
class SimpleLifeNet(nn.Module):
    def __init__(self):
        super().__init__()
        # 使用 LifeLinear 替代 nn.Linear
        self.fc1 = LifeLinear(784, 128) 
        self.relu = nn.ReLU()
        self.fc2 = LifeLinear(128, 10)
    
    def forward(self, x):
        x = torch.flatten(x, 1)
        x = self.relu(self.fc1(x))
        return self.fc2(x)

# 初始化
model = SimpleLifeNet().cuda()
optimizer = optim.Adam(model.parameters(), lr=0.001)
criterion = nn.CrossEntropyLoss()

# ========== Step 2: 包装优化器并建立依赖 ==========
wrapper = EvolutionaryOptimizerWrapper(optimizer, model)
# 告诉 Wrapper：fc1 的输出 对应 fc2 的输入 (级联关系)
wrapper.chain_layers(model.fc1, model.fc2) 

# ========== Step 3: 训练循环 ==========
steps_since_surgery = 0
HEALING_STEPS = 200  # 愈合期步数

for epoch in range(10):
    for batch_idx, (input, target) in enumerate(train_loader):
        input, target = input.cuda(), target.cuda()
        
        # --- 常规训练 ---
        wrapper.zero_grad()
        output = model(input)
        loss = criterion(output, target)
        loss.backward()
        wrapper.step()
        
        steps_since_surgery += 1
        
        # --- 进化手术 (Surgery) ---
        is_epoch_end = (batch_idx == len(train_loader) - 1)
        is_healed = (steps_since_surgery >= HEALING_STEPS)
        
        if is_epoch_end and is_healed:
            # 执行 10% 的剪枝
            prune_stats = wrapper.prune_global(prune_ratio=0.1)
            
            if prune_stats['total_pruned'] > 0:
                steps_since_surgery = 0  # 重置愈合计数器
                print(f"Epoch {epoch}: Pruned {prune_stats['total_pruned']} neurons")
```

---

## 5. 核心组件详解

本章提供每个核心组件的**快速理解**和**详细 API**。如果您只想快速上手，请先阅读每个组件开头的"一句话概括"和"核心方法速查"。

---

### 5.1 LifeLinear / LifeConv2d — 原子算子

> **一句话概括：** 能够自我伸缩的神经网络层，继承自 `nn.Module`，是 LNN 的最小构建单元。

#### 5.1.1 LifeLinear (物理伸缩全连接层)

**文件:** `src/core/life_linear.py`

**核心方法速查：**
*   `prune_out_dim(optimizer, keep_indices)`: 物理删除输出维度。
*   `grow_out_dim(optimizer, n_new, strategy='noise', parent_indices=None)`: 
    *   `strategy='noise'`: 随机初始化新神经元。
    *   `parent_indices`: 指定母体神经元索引 (用于有丝分裂)。
*   `prune_in_dim(optimizer, keep_indices)`: 级联删除输入维度（上层剪枝时自动调用）。
*   `grow_in_dim(optimizer, n_new, ...)`: 级联增加输入维度（上层生长时自动调用）。

**详细 API：**

```python
class LifeLinear(nn.Module):
    """
    能够动态改变自身 weight 和 bias 形状的原子层。
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        # 标准 Linear 初始化 + Fisher 评估器
        ...
```

| 方法 | 功能 | 参数 |
|------|------|------|
| `prune_out_dim(optimizer, keep_indices)` | 物理删除输出神经元 | `keep_indices`: 保留的神经元索引 |
| `grow_out_dim(optimizer, n_new, strategy, parent_indices)` | 物理增加输出神经元 | `strategy`: 'noise' 或 'mitosis' |
| `prune_in_dim(optimizer, keep_indices)` | 级联：删除输入维度 | 用于上一层剪枝时的同步 |
| `grow_in_dim(optimizer, n_new, strategy, parent_indices)` | 级联：增加输入维度 | 用于上一层生长时的同步 |

**生长策略详解：**

```python
# 1. 随机生长 (Noise)
# 新神经元权重为极小随机值，打破对称性
extension_weight = torch.randn(n_new, in_features) * 1e-6

# 2. 有丝分裂 (Mitosis) - 推荐
# 新神经元从活跃的父神经元"分裂"而来
# 使用对称正交扰动 (Symmetric Orthogonal Perturbation)
child_weight = parent_weight + orthogonal_noise
parent_weight_updated = parent_weight - orthogonal_noise  # 父也被修改
```

#### 5.1.2 LifeConv2d (物理伸缩卷积层)

**文件:** `src/core/life_conv.py`

API 与 `LifeLinear` 类似，但操作的是**通道维度**：

| 方法 | 功能 |
|------|------|
| `prune_out_channels(optimizer, keep_indices)` | 物理删除输出通道 |
| `grow_out_channels(optimizer, n_new, ...)` | 物理增加输出通道 |
| `prune_in_channels(optimizer, keep_indices)` | 级联：删除输入通道 |
| `grow_in_channels(optimizer, n_new, ...)` | 级联：增加输入通道 |

---

### 5.2 EvolutionaryOptimizerWrapper — 进化控制器

> **一句话概括：** 进化过程的指挥官，负责协调全局的剪枝与生长，管理层级依赖关系。

**文件:** `src/core/optimizer_wrapper.py`

**核心方法速查：**
*   `__init__(optimizer, model, fisher_beta=0.99)`:
    *   `optimizer`: 原生 PyTorch 优化器 (支持 SGD, Adam)。
    *   `fisher_beta`: Fisher 信息量 EMA 平滑系数，越大历史权重越高。
*   `prune_global(prune_ratio)`: 全局剪枝，移除 Fisher Score 最低的神经元。
*   `grow_global(grow_ratio, max_neurons)`: 全局生长 (有丝分裂)，复制最活跃的神经元。
*   `chain_layers(prev, next)`: 注册前后层依赖。
*   `register_bn(layer, bn)`: 注册 BN 依赖。
*   `set_mitosis_tracker(tracker)`: 绑定有丝分裂追踪器。

**详细 API：**

```python
class EvolutionaryOptimizerWrapper:
    def __init__(self, optimizer: Optimizer, model: nn.Module, fisher_beta: float = 0.99):
        """
        Args:
            optimizer: 原生 PyTorch 优化器 (支持 SGD, Adam)
            model: 包含 Life 层的模型
            fisher_beta: Fisher 信息量 EMA 平滑系数 (越大历史权重越高)
        """
```

| 方法 | 功能 | 返回值 |
|------|------|--------|
| `chain_layers(prev, next)` | 注册前后层依赖 | - |
| `register_bn(layer, bn)` | 注册 BN 依赖 | - |
| `register_adapter(layer, adapter)` | 注册残差适配器依赖 | - |
| `prune_global(prune_ratio)` | 全局剪枝 | `{'total_pruned': int}` |
| `grow_global(grow_ratio, max_neurons)` | 全局生长 | `{'total_grown': int}` |
| `set_mitosis_tracker(tracker)` | 绑定有丝分裂追踪器 | - |

---

### 5.3 AdaptiveEvolutionScheduler — 自适应调度器

> **一句话概括：** 根据训练阶段动态调整手术率的智能调度器。

**文件:** `src/schedulers/evolution_scheduler.py`

**三个阶段：**
1.  **探索期 (Exploration):** 高剪枝/生长率，快速搜索拓扑。
2.  **收敛期 (Convergence):** 余弦退火降低手术率，稳定结构。
3.  **精调期 (Fine-tuning):** 熵门控 (Entropy Gating)，仅在 Fisher 熵过高时进行微调。

**核心方法速查：**
*   `__init__(total_epochs, base_prune_rate, base_grow_rate, min_rate, ...)`: 初始化调度器参数。
*   `get_rates(epoch, entropy)`: 根据当前 epoch 和 Fisher 熵获取推荐的剪枝/生长率。

**使用示例：**

```python
scheduler = AdaptiveEvolutionScheduler(
    total_epochs=100,
    base_prune_rate=0.05,
    base_grow_rate=0.04,
    min_rate=0.01
)

# 在训练循环中
config = scheduler.get_rates(epoch, current_entropy)
prune_rate = config['prune_rate']
grow_rate = config['grow_rate']
phase = config['phase']  # 'exploration', 'convergence', 或 'finetuning'
```

---

### 5.4 OptimizerPatcher — 状态迁移工具

**文件:** `src/core/optimizer_patch.py`

当参数形状改变时，必须同步修改优化器内部状态 (动量/方差)。

**关键逻辑 (v2.5 修复)：**

```python
# 对于 Pruning (切片)
new_momentum = old_momentum.index_select(dim, keep_indices)
new_variance = old_variance.index_select(dim, keep_indices)

# 对于 Growth (拼接)
# 动量：新神经元从 0 开始积累
new_momentum = torch.cat([old_momentum, torch.zeros(n_new)])

# 方差：新神经元继承层平均方差 (关键修复！)
mean_variance = old_variance.mean(dim=dim, keepdim=True)
new_variance = torch.cat([old_variance, mean_variance.repeat(n_new)])
```

**为什么方差不能为 0？**
Adam 的更新公式：$\Delta w = \eta / \sqrt{v + \epsilon}$
如果 $v \approx 0$，则 $\Delta w \to \infty$，导致**梯度爆炸**。

---

## 6. 集成三大定律

要在复杂的自定义模型中使用 LNN，必须遵循以下 **"生命三大定律"**。

> **三大定律速记：**
> 1. **原子替换:** 把 `nn.Linear` / `nn.Conv2d` / `nn.BatchNorm2d` 换成对应的 Life 版本
> 2. **依赖注册:** 调用 `chain_layers()` / `register_bn()` / `register_adapter()` 告诉 Wrapper 层之间的关系
> 3. **愈合期控制:** 每次手术后，等待 100-500 步再进行下一次手术

**违反任何一条定律都会导致训练失败！** 请仔细阅读以下详细说明。

---

### 定律一：原子替换 (Atomic Replacement)

将模型中所有可训练层替换为对应的 Life 版本。

| 原生 PyTorch | LNN 组件 | 注意事项 |
|:---|:---|:---|
| `nn.Linear` | `LifeLinear` | 完全兼容 |
| `nn.Conv2d` | `LifeConv2d` | 完全兼容 |
| `nn.BatchNorm2d` | `LifeBatchNorm2d` | **必须替换**，以支持通道数变化 |

**示例：VGG Block 改造**

```python
# Before
class VGGBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.bn = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU()

# After
from src.core.life_conv import LifeConv2d
from src.core.life_batchnorm import LifeBatchNorm2d

class LifeVGGBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = LifeConv2d(in_ch, out_ch, 3, padding=1)  # 替换
        self.bn = LifeBatchNorm2d(out_ch)                     # 替换
        self.relu = nn.ReLU()
```

### 定律二：依赖注册 (Dependency Registration)

LNN **不会** 自动推断层级关系。当一层剪枝时，如果不通知下一层，会导致维度不匹配错误。

**必须手动构建依赖图 (Dependency Graph)**。

#### 场景 1：简单级联 (A -> B)

```python
# Layer A 的输出直接作为 Layer B 的输入
wrapper.chain_layers(layer_A, layer_B)
```

*后果：当 Layer A 剪枝输出神经元时，Layer B 会自动同步剪枝对应的输入权重列。*

#### 场景 2：批归一化 (Conv -> BN)

BN 层的通道数必须与前置卷积层的输出通道数一致：

```python
wrapper.register_bn(conv_layer, bn_layer)
```

#### 场景 3：残差连接 (ResNet Skip Connection) **[关键]**

在 $y = x + F(x)$ 结构中，如果 $F(x)$ 内部剪枝导致输出维度变化，如何保证与 $x$ 相加？

**必须使用适配器模式 (Adapter Mode)**：

```python
# 在 Block 输出端定义 adapter (通常是 1x1 Conv)
class LifeResNetBlock(nn.Module):
    def __init__(self, ...):
        ...
        self.adapter = LifeAdapter(in_channels)  # 用于调整 skip connection
    
    def forward(self, x):
        identity = self.adapter(x)  # 自动匹配维度
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        return self.relu(identity + out)

# 注册依赖
wrapper.register_adapter(block.conv2, block.adapter)
```

#### 3. 残差连接 (ResNet Special) **[关键]**
在 $y = x + F(x)$ 结构中，如果 $F(x)$ 内部剪枝，输出维度变了，如何保证与 $x$ 相
加？
*   **必须使用适配器模式 (Adapter Mode)**。
*   在 Block 输出端，定义一个 `adapter` (通常是 $1\times1$ Conv)。
*   注册关系：
    ```python
    # 强制 Conv2 的输出维度与 Adapter 的输出维度同步
    wrapper.register_adapter(block.conv2, block.adapter)
    ```
#### 完整示例：ResNet 依赖链构建

参考 `src/models/life_resnet.py` 中的 `build_chain` 方法：

```python
def build_chain(self, wrapper):
    """构建完整的依赖链"""
    
    # 1. 初始卷积 -> 第一个 Block
    wrapper.chain_layers(self.conv1, self.layer1[0].conv1)
    wrapper.register_bn(self.conv1, self.bn1)
    
    # 2. Block 内部链
    for block in self.layer1:
        wrapper.chain_layers(block.conv1, block.conv2)
        wrapper.register_bn(block.conv1, block.bn1)
        wrapper.register_bn(block.conv2, block.bn2)
        wrapper.register_adapter(block.conv2, block.adapter)
    
    # 3. Block 之间的连接
    for i in range(len(self.layer1) - 1):
        wrapper.chain_layers(self.layer1[i].conv2, self.layer1[i+1].conv1)
    
    # ... 类似地处理 layer2, layer3, layer4 ...
    
    # 4. 最后的全连接层
    wrapper.chain_layers(self.layer4[-1].conv2, self.fc)
```

### 定律三：愈合期控制 (Healing Phase Control)

**严禁** 在手术后立即进行下一次手术！必须给优化器留出时间来适应新的参数空间。

**推荐的训练循环逻辑：**

```python
steps_since_surgery = 0
HEALING_STEPS = 200  # 建议值：100-500 steps

for epoch in range(total_epochs):
    for batch_idx, (inputs, targets) in enumerate(dataloader):
        # ... Forward / Backward / Step ...
        steps_since_surgery += 1
        
        # 仅当满足以下所有条件时才尝试手术：
        # 1. 当前 Epoch 结束
        # 2. 已度过愈合期
        # 3. 调度器允许
        is_epoch_end = (batch_idx == len(dataloader) - 1)
        is_healed = (steps_since_surgery >= HEALING_STEPS)
        
        if is_epoch_end and is_healed:
            stats = wrapper.prune_global(0.1)
            
            if stats['total_pruned'] > 0:
                steps_since_surgery = 0  # 重置计数器，进入愈合期
                print(f"Surgery done. Entering {HEALING_STEPS}-step healing phase.")
```

**愈合期内的行为约束：**
1. **禁止手术：** 暂停所有 Pruning / Regrowth
2. **可选学习率预热：** 全局 LR 暂时降低 50%，然后线性回升
3. **EDHI 保护：** 不计算或不惩罚 EDHI，允许子神经元自由探索

---

## 7. 完整训练流程

以下是一个完整的 LNN 训练流程，包含所有关键组件。

> **关键检查点 Checklist：**
> 1. ✅ 模型使用 Life 系列层 (LifeLinear, LifeConv2d, LifeBatchNorm2d)
> 2. ✅ 创建 `EvolutionaryOptimizerWrapper` 并调用 `model.build_chain(wrapper)`
> 3. ✅ 设置 `HEALING_STEPS` 并在训练循环中检查愈合状态
> 4. ✅ (可选) 绑定 `MitosisTracker` 监控分化健康度
> 5. ✅ (可选) 使用 `AdaptiveEvolutionScheduler` 动态调整手术率

```python
import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import pandas as pd

# 添加项目根目录到 PATH
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.life_linear import LifeLinear
from src.core.life_conv import LifeConv2d
from src.models.life_resnet import LifeResNet
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper
from src.monitoring.topology_metrics import TopologyMetricsCalculator
from src.monitoring.gradient_flow import GradientFlowMonitor
from src.monitoring.mitosis_tracker import MitosisTracker
from src.monitoring.rcc_analyzer import LayerCouplingAnalyzer
from src.schedulers.evolution_scheduler import AdaptiveEvolutionScheduler
from src.schedulers.checkpoint_manager import CheckpointManager
from src.analysis.visualization import LNNVisualizer


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # ========== 1. 模型初始化 ==========
    model = LifeResNet(num_classes=10, depth=18, base_channels=64).to(device)
    
    # ========== 2. 优化器设置 ==========
    base_optimizer = optim.SGD(model.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4)
    wrapper = EvolutionaryOptimizerWrapper(base_optimizer, model)
    
    # 构建依赖链 (关键！)
    model.build_chain(wrapper)
    
    # 排除分类层 (通常不参与剪枝)
    if hasattr(model, 'fc') and model.fc in wrapper.life_layers:
        wrapper.life_layers.remove(model.fc)
    
    # ========== 3. 监控组件设置 ==========
    topology_metrics = TopologyMetricsCalculator(wrapper.life_layers)
    gradient_monitor = GradientFlowMonitor(model)
    
    # 有丝分裂追踪器
    mitosis_tracker = MitosisTracker(dhi_threshold_fail=0.4, track_duration=200)
    mitosis_tracker.register_hooks(model)
    wrapper.set_mitosis_tracker(mitosis_tracker)
    
    # 层间耦合分析器
    rcc_analyzer = LayerCouplingAnalyzer(model)
    rcc_analyzer.register_hooks(target_types=(LifeConv2d, LifeLinear))
    
    # ========== 4. 调度器与检查点 ==========
    scheduler = AdaptiveEvolutionScheduler(
        total_epochs=30,
        base_prune_rate=0.05,
        base_grow_rate=0.04,
        min_rate=0.01
    )
    
    checkpoint_manager = CheckpointManager("experiments/my_experiment")
    visualizer = LNNVisualizer()
    
    # ========== 5. 数据加载 ==========
    train_loader, test_loader = get_data_loaders()
    
    # ========== 6. 训练循环 ==========
    global_step = 0
    steps_since_surgery = 0
    HEALING_STEPS = 200
    
    history = {'Epoch': [], 'train_loss': [], 'val_acc': [], 'params': [], ...}
    
    for epoch in range(30):
        model.train()
        
        for batch_idx, (inputs, targets) in enumerate(train_loader):
            inputs, targets = inputs.to(device), targets.to(device)
            global_step += 1
            steps_since_surgery += 1
            
            # Forward
            wrapper.zero_grad()
            outputs = model(inputs)
            loss = nn.CrossEntropyLoss()(outputs, targets)
            
            # Backward
            loss.backward()
            
            # Update
            wrapper.step()
            
            # ========== 手术逻辑 ==========
            is_epoch_end = (batch_idx == len(train_loader) - 1)
            is_healed = (steps_since_surgery >= HEALING_STEPS)
            
            if is_epoch_end and is_healed:
                # 获取动态手术率
                topology_metrics.update_multiscale_fisher()
                entropy = topology_metrics.compute_fisher_entropy()
                config = scheduler.get_rates(epoch, entropy)
                
                # 执行手术
                prune_stats = wrapper.prune_global(config['prune_rate'])
                grow_stats = wrapper.grow_global(config['grow_rate'])
                
                if prune_stats['total_pruned'] + grow_stats['total_grown'] > 0:
                    steps_since_surgery = 0
        
        # ========== Validation ==========
        val_acc = validate(model, test_loader, device)
        
        # ========== EDHI 更新 ==========
        if len(mitosis_tracker.pairs) > 0:
            mitosis_tracker.enable_caching()
            # 运行一个 forward pass 以填充缓存
            sample_input, _ = next(iter(test_loader))
            with torch.no_grad():
                model(sample_input.to(device))
            mitosis_tracker.update(model, wrapper.life_layers, wrapper.evaluators)
            mitosis_tracker.disable_caching()
        
        # ========== 保存检查点 ==========
        checkpoint_manager.save_checkpoint(epoch, model, wrapper.optimizer, {...})
        
        # ========== 记录历史 ==========
        history['Epoch'].append(epoch)
        history['val_acc'].append(val_acc)
        history['params'].append(sum(p.numel() for p in model.parameters()))
        ...
    
    # ========== 训练结束，生成报告 ==========
    pd.DataFrame(history).to_csv('training_log.csv')
    visualizer.plot_triple_metrics('training_log.csv', 'results.png')
```

---

## 8. 高级功能与调优

### 8.1 AdaptiveEvolutionScheduler (三阶段调度)

```python
scheduler = AdaptiveEvolutionScheduler(
    total_epochs=100,
    base_prune_rate=0.05,  # 基础剪枝率
    base_grow_rate=0.04,   # 基础生长率 (略低于剪枝率，促进轻量化)
    min_rate=0.01,         # 最低率 (启用余弦退火)
    warmup_epochs=5,       # 预热期 (禁止手术)
    cooldown_epochs=10     # 冷却期 (禁止手术)
)
```

**三个阶段：**
1. **探索期 (Exploration):** 高剪枝/生长率，快速搜索拓扑
2. **收敛期 (Convergence):** 余弦退火降低手术率，稳定结构
3. **精调期 (Fine-tuning):** 熵门控 (Entropy Gating)，仅在 Fisher 熵过高时微调

### 8.2 启用有丝分裂监控 (EDHI)

> **为什么需要？** 为了防止模型生成"垃圾神经元"（高差异但低贡献），请启用 `MitosisTracker`。
> 
> 没有监控的情况下，生长出的新神经元可能只是在"制造噪声"而非"学习特征"。EDHI (有效分化健康指数) 能够识别并标记这些无用的神经元，将其加入优先剪枝队列。

**核心概念：**
*   **DHI (分化健康指数):** 衡量子神经元与父神经元的几何差异（越大越好）
*   **UtilityGate (效用门控):** 衡量子神经元对 Loss 的贡献（Fisher Score）
*   **EDHI = DHI × UtilityGate:** 只有既不同又有用的神经元才算分化成功

**使用方法：**

```python
from src.monitoring.mitosis_tracker import MitosisTracker

# 1. 初始化追踪器
tracker = MitosisTracker(
    dhi_threshold_fail=0.4,  # 低于此值判定为分化失败
    track_duration=200       # 追踪持续步数
)

# 2. 注册 Hook 并绑定到 Wrapper
tracker.register_hooks(model)
wrapper.set_mitosis_tracker(tracker)

# 3. 在 Validation 阶段更新 (需要激活值来计算 CKA)
tracker.enable_caching()
# 运行一个 forward pass 以填充缓存
sample_input, _ = next(iter(test_loader))
with torch.no_grad():
    model(sample_input.to(device))
tracker.update(model, wrapper.life_layers, layer_evaluators=wrapper.evaluators)
tracker.disable_caching()

# 4. 查看报告
tracker.print_report()
```

**分化失败的后果：**
如果一个神经元在经历了完整的愈合期后 EDHI 仍然低于阈值，会被判定为"分化失败"，将与其父神经元一起加入 **优先剪枝队列**。

### 8.3 关键超参数建议

| 参数 | 建议值 | 说明 |
|:---|:---|:---|
| **Healing Steps** | 100 - 500 | 每次手术后的恢复步数。Adam 需要更长恢复期。 |
| **Prune Rate** | 0.05 - 0.1 | 每次手术剪掉的神经元比例。过大可能导致特征坍塌。 |
| **Grow Rate** | 0.03 - 0.08 | 每次手术生长的神经元比例。应略低于剪枝率。 |
| **Fisher Beta** | 0.99 - 0.999 | Fisher Score 的 EMA 平滑系数。0.99 关注最近 ~100 步。 |
| **EDHI Threshold** | 0.4 - 0.5 | 低于此值的新神经元判定为分化失败并加入黑名单。 |
| **Max Neurons** | 512 - 1024 | 每层神经元的硬上限，防止无限生长。 |

### 8.4 显存优化策略

```python
# 手术阶段的显存清理
def surgery_with_memory_optimization(wrapper, prune_ratio, grow_ratio):
    # 1. (可选) 将模型迁移到 CPU 进行手术，避免显存碎片化
    # wrapper._offload_to_cpu()
    
    # 2. 执行手术
    prune_stats = wrapper.prune_global(prune_ratio)
    grow_stats = wrapper.grow_global(grow_ratio)
    
    # 3. 强制清理显存碎片
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    
    # 4. (可选) 迁移回 GPU
    # wrapper._restore_to_device()
    
    return prune_stats, grow_stats
```

---

## 9. 监控与可视化

> **为什么监控很重要？** LNN 的动态结构变化使得训练过程比静态网络更难调试。通过监控 Fisher 熵、拓扑健康度和分化状态，您可以及时发现问题（如特征坍塌、垃圾神经元）并调整超参数。

### 9.1 训练日志格式

训练脚本会生成 `training_log.csv`，包含以下关键字段：

| 字段 | 含义 | 健康范围 |
|------|------|----------|
| `Epoch` | 当前训练轮次 | - |
| `train_loss` | 训练损失 | 持续下降 |
| `val_acc` | 验证集准确率 | 持续上升 |
| `params` | 当前模型总参数量 | 应逐渐减少 (如果目标是压缩) |
| `fisher_entropy` | 全局 Fisher 信息熵 | 0.3-0.7 (过高=神经元冗余，过低=特征坍塌) |
| `ths` | 拓扑健康度分数 | > 0.5 为健康 |
| `pruned` | 当次手术剪枝数量 | - |
| `grown` | 当次手术生长数量 | - |

**如何解读 Fisher 熵？**
*   **熵过高 (> 0.8):** 神经元重要性过于均匀，说明存在大量冗余神经元，应加大剪枝力度
*   **熵过低 (< 0.3):** 少数神经元承担了大部分工作，网络可能过于稀疏，应适当生长
*   **熵适中 (0.4-0.7):** 理想状态，重要性分布健康

### 9.2 LNNVisualizer 使用

```python
from src.analysis.visualization import LNNVisualizer

viz = LNNVisualizer(figsize=(15, 10), dpi=150)

# 1. 三联图：Loss / Entropy / Accuracy
viz.plot_triple_metrics('training_log.csv', save_path='triple_metrics.png')

# 2. 参数量演化曲线
viz.plot_parameter_evolution('training_log.csv', save_path='param_evolution.png')

# 3. DHI 演化追踪 (需要从 MitosisTracker 获取历史)
viz.plot_dhi_evolution(tracker.dhi_history, save_path='dhi_evolution.png')

# 4. 多实验对比图
viz.plot_comparison({
    'LNN': 'experiments/lnn/training_log.csv',
    'Static': 'experiments/static/training_log.csv',
    'Pruning': 'experiments/pruning/training_log.csv'
}, metric='val_acc', save_path='comparison.png')

# 5. 拓扑健康度仪表板
viz.plot_topology_health_dashboard('training_log.csv', save_path='dashboard.png')
```

---

## 10. 实验操作指南

> **实验路线图：** 建议按顺序运行以下实验，逐步验证 LNN 的各项功能。
> 
> | 实验 | 目的 | 预计时间 | 难度 |
> |------|------|----------|------|
> | Phase 1 | 验证监控模块 (Fisher, 梯度流) | 5 分钟 | ⭐ |
> | Phase 2 | 验证有丝分裂与分化 | 10 分钟 | ⭐⭐ |
> | Phase 3 | 完整 ResNet 训练 + RCC 分析 | 30-60 分钟 | ⭐⭐⭐ |
> | 基线对比 | 生成论文级对比图表 | 60+ 分钟 | ⭐⭐ |

---

### 实验一：Phase 1 基础监控模块验证

**目标：** 验证 Fisher 信息计算、梯度流监控是否正常工作。

```bash
conda activate life_nn
python experiments/phase1_monitoring_example.py
```

**预期结果：**
- 控制台输出每一层的 Fisher 熵、梯度流均值
- `experiments/phase1_test/` 目录下生成训练日志和可视化图表

### 实验二：Phase 2 有丝分裂验证

**目标：** 验证 "Fisher-guided Mitosis" 机制，观察新分裂的神经元是否能成功分化。

```bash
python experiments/phase2_mitosis_example.py
```

**预期结果：**
- 随着 Epoch 增加，Cosine Similarity 应该下降（分化成功）
- 生成 `differentiation_metrics.png` 展示分化趋势

### 实验三：Phase 3 RCC 层间耦合分析 (核心)

**目标：** 在深层网络 (ResNet-18) 上验证 LNN 的稳定性。

```bash
python experiments/phase3_rcc_example.py
```

**预期结果：**
- 控制台定期打印 RCC 报告，显示各层状态 (Healthy/Redundant/Low Flow)
- 最终参数量应显著低于初始值 (~50% 压缩)

### 实验四：基线对比

**目标：** 生成论文所需的对比数据。

```bash
python experiments/baseline_comparison.py
```

**预期结果：**
- `experiments/baseline/comparison_result.png`：准确率对比、参数量对比、Pareto 前沿

---

## 11. 故障排除

> **调试技巧：** LNN 的大多数问题都源于三类原因：
> 1. **优化器状态不一致** → 检查是否使用了最新版本的 `optimizer_patch.py`
> 2. **依赖关系缺失** → 检查 `chain_layers` / `register_bn` / `register_adapter` 是否完整
> 3. **手术过于激进** → 降低 `prune_rate` 或增加 `HEALING_STEPS`

---

### Q1: 手术后 Loss 变成 NaN？

**原因：** Adam 优化器的方差状态 (`exp_avg_sq`) 初始化为 0，导致第一步更新步长无穷大。

**解决：** 确保使用的是 **v2.5** 版本的 `src/core/optimizer_patch.py`。该版本新神经元会自动继承层平均方差。

**验证方法：**
```bash
python test/test_adam_variance_stability.py
```

### Q2: 报错 `RuntimeError: size mismatch`？

**原因：** 层的依赖关系没有注册完整。

**解决：**
1. 检查报错层的前一层
2. 确认是否调用了 `wrapper.chain_layers(prev, current)`
3. 如果是 ResNet，检查是否注册了 Adapter

### Q3: 显存没有下降？

**原因：** PyTorch 的缓存分配机制 (Caching Allocator) 保留了显存。

**解决：**
- 这是正常现象。LNN 确实释放了张量，但 PyTorch 还没归还给 OS
- 可手动调用 `torch.cuda.empty_cache()` 强制清理
- 或观察 `nvidia-smi` 的 `Memory-Usage` 而不是 `Memory-Reserved`

### Q4: 支持多卡训练 (DDP) 吗？

**回答：** **不支持。** 目前 LNN 仅设计用于单机单卡环境。

**原因：** 在 DDP 下，由于各卡剪枝决策可能不一致，会导致同步失败。

**未来计划：** 实现 "Rank-0 Dictatorship" 策略，由 Rank 0 统一决策并广播。

### Q5: Windows 下出现多进程错误？

**解决：** 已在代码中设置 `num_workers=0` 以兼容 Windows。如果在 Linux 上运行，可手动修改 `get_cifar_loaders` 中的 `num_workers` 以提高速度。

### Q6: Fisher Score 全部为 0？

**原因：** Evaluator Hook 没有正确挂载。

**解决：**
1. 确保模型处于训练模式 (`model.train()`)
2. Fisher Score 在 `backward()` 时累积，确保有梯度流
3. 检查 `wrapper.evaluators[layer].get_score()` 是否返回非零值

---

## 12. API 参考

### 12.1 LifeLinear

```python
class LifeLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, bias: bool = True)
    
    def forward(self, input: torch.Tensor) -> torch.Tensor
    
    def prune_out_dim(
        self, 
        optimizer: Optimizer, 
        keep_indices: Union[torch.Tensor, list]
    ) -> int
    
    def grow_out_dim(
        self, 
        optimizer: Optimizer, 
        n_new: int, 
        strategy: str = 'noise',  # 'noise' or 'mitosis'
        parent_indices: Optional[torch.Tensor] = None,
        noise_scale: float = 0.01
    ) -> int
    
    def prune_in_dim(self, optimizer: Optimizer, keep_indices: Union[torch.Tensor, list])
    def grow_in_dim(self, optimizer: Optimizer, n_new: int, ...)
```

### 12.2 EvolutionaryOptimizerWrapper

```python
class EvolutionaryOptimizerWrapper:
    def __init__(
        self, 
        optimizer: Optimizer, 
        model: nn.Module, 
        fisher_beta: float = 0.99
    )
    
    def chain_layers(self, prev_layer: nn.Module, next_layer: nn.Module)
    def register_bn(self, layer: nn.Module, bn: LifeBatchNorm2d)
    def register_adapter(self, layer: nn.Module, adapter: nn.Module)
    def set_mitosis_tracker(self, tracker: MitosisTracker)
    
    def zero_grad(self)
    def step(self)
    
    def prune_global(self, prune_ratio: float = 0.1) -> Dict[str, int]
    def grow_global(self, grow_ratio: float = 0.1, max_neurons: int = 1000) -> Dict[str, int]
```

### 12.3 AdaptiveEvolutionScheduler

```python
class AdaptiveEvolutionScheduler:
    def __init__(
        self,
        total_epochs: int,
        base_prune_rate: float = 0.1,
        base_grow_rate: float = 0.05,
        min_rate: float = 0.01,
        warmup_epochs: int = 5,
        cooldown_epochs: int = 10
    )
    
    def get_rates(self, epoch: int, entropy: float) -> Dict[str, float]
    # Returns: {'prune_rate': float, 'grow_rate': float, 'phase': str}
```

### 12.4 MitosisTracker

```python
class MitosisTracker:
    def __init__(
        self,
        dhi_threshold_fail: float = 0.4,
        track_duration: int = 200
    )
    
    def register_hooks(self, model: nn.Module)
    def register_pair(self, layer_idx: int, parent_idx: int, child_idx: int)
    
    def enable_caching(self)
    def disable_caching(self)
    
    def update(
        self, 
        model: nn.Module, 
        life_layers: List[nn.Module], 
        layer_evaluators: Dict[nn.Module, FisherImportanceEvaluator]
    )
    
    def compute_edhi(
        self, 
        layer: nn.Module, 
        idx1: int, 
        idx2: int, 
        fisher_score: Optional[torch.Tensor] = None,
        warmup_steps: int = 500
    ) -> Tuple[float, float, float]  # (dhi, utility_gate, edhi)
    
    def print_report(self)
```

---

## 13. 附录

### 附录 A：完整超参数配置示例

```python
CONFIG = {
    # 基础训练
    'batch_size': 128,
    'epochs': 100,
    'base_lr': 0.1,
    'weight_decay': 5e-4,
    'momentum': 0.9,
    
    # Fisher 评估
    'fisher_beta': 0.99,
    
    # 进化调度
    'warmup_epochs': 5,
    'cooldown_epochs': 10,
    'base_prune_rate': 0.05,
    'base_grow_rate': 0.04,
    'min_rate': 0.01,
    
    # 愈合期
    'healing_steps': 200,
    
    # 有丝分裂监控
    'dhi_threshold_fail': 0.4,
    'track_duration': 200,
    'edhi_warmup_steps': 500,
    
    # 硬约束
    'max_neurons_per_layer': 1024,
    'min_neurons_per_layer': 1,
}
```

### 附录 B：从头构建自定义 LNN 模型的 Checklist

- [ ] 1. 所有 `nn.Linear` 替换为 `LifeLinear`
- [ ] 2. 所有 `nn.Conv2d` 替换为 `LifeConv2d`
- [ ] 3. 所有 `nn.BatchNorm2d` 替换为 `LifeBatchNorm2d`
- [ ] 4. 创建 `EvolutionaryOptimizerWrapper`
- [ ] 5. 调用 `chain_layers()` 注册所有前后层依赖
- [ ] 6. 调用 `register_bn()` 注册所有 BN 依赖
- [ ] 7. (如有残差连接) 创建 `LifeAdapter` 并调用 `register_adapter()`
- [ ] 8. 实现 `model.build_chain(wrapper)` 方法以方便调用
- [ ] 9. 在训练循环中加入 `HEALING_STEPS` 控制逻辑
- [ ] 10. (可选) 集成 `MitosisTracker` 和 `AdaptiveEvolutionScheduler`

### 附录 C：性能基准参考

| 模型 | 数据集 | 初始参数 | 最终参数 | 压缩率 | 准确率损失 |
|------|--------|----------|----------|--------|------------|
| LifeMLP | MNIST | 1.2M | 0.3M | 4x | < 0.5% |
| LifeResNet-18 | CIFAR-10 | 11.2M | 5.5M | 2x | < 1.0% |

### 附录 D：术语表 (Glossary)

| 术语 | 英文 | 含义 |
|------|------|------|
| **物理剪枝** | Physical Pruning | 真正删除权重矩阵的行/列，而非使用掩码 |
| **有丝分裂** | Mitosis | 复制一个活跃神经元，创建子神经元的过程 |
| **愈合期** | Healing Phase | 手术后暂停结构变化，让优化器适应的恢复期 |
| **Fisher 信息量** | Fisher Information | 衡量神经元对 Loss 曲率影响的二阶指标 |
| **Fisher 熵** | Fisher Entropy | Fisher Score 分布的熵值，衡量重要性分布均匀度 |
| **DHI** | Differentiation Health Index | 分化健康指数，衡量子神经元与父神经元的几何差异 |
| **EDHI** | Effective DHI | 有效分化健康指数 = DHI × UtilityGate |
| **UtilityGate** | Utility Gate | 基于 Fisher Score 的效用门控，衡量神经元贡献 |
| **THS** | Topology Health Score | 拓扑健康度分数，综合评估网络结构质量 |
| **RCC** | Layer Coupling Analyzer | 层间耦合分析器，监控信号/梯度流 |
| **Adapter** | Adapter | 残差连接中的维度匹配器 (通常是 1x1 Conv) |
| **Wrapper** | Optimizer Wrapper | 优化器包装器，管理进化过程和状态迁移 |

### 附录 E：快速问题诊断表

| 症状 | 可能原因 | 解决方案 |
|------|----------|----------|
| Loss = NaN | Adam 方差为 0 | 检查 `optimizer_patch.py` 版本 |
| RuntimeError: size mismatch | 依赖关系缺失 | 补全 `chain_layers` / `register_bn` |
| 显存不降 | PyTorch 缓存机制 | 调用 `torch.cuda.empty_cache()` |
| Fisher Score = 0 | Hook 未挂载 | 确保 `model.train()` 且有梯度流 |
| 准确率骤降 | 手术过于激进 | 降低 `prune_rate`，增加 `HEALING_STEPS` |
| 参数量不减 | 调度器静默 | 检查是否在 warmup/cooldown 阶段 |

### 附录 F：理论背景速查 (Quick Reference)

本附录提供核心数学公式的快速查阅，无需翻阅正文。

#### F.1 Fisher 重要性 (Fisher Importance)

$$I_i \approx \mathbb{E}[(g_i \cdot z_i)^2]$$

我们使用激活值 $z_i$ 和其梯度 $g_i$ 的乘积平方的移动平均来近似该神经元对 Loss 的二阶影响（Hessian 对角线近似）。

**直观理解：**
- $z_i$ 大：该神经元"活跃"
- $g_i$ 大：该神经元对 Loss "敏感"
- 两者都大：该神经元"重要"

#### F.2 EDHI (有效分化健康指数)

用于评估新分裂出的神经元是否"健康"。

$$\text{EDHI} = \text{DHI} \times \text{UtilityGate}$$

*   **DHI (分化健康指数):** 衡量几何差异性 $(1 - |\text{CosSim}|)$。
*   **UtilityGate (效用门控):** 衡量功能重要性 (基于 Fisher Score)。
*   **结论：** 只有既不同于母体，又对 Loss 有贡献的神经元，才算分化成功。

#### F.3 Adam 方差陷阱 (Variance Trap)

Adam 更新公式：

$$\Delta w = \frac{\eta}{\sqrt{v + \epsilon}} \cdot m$$

**问题：** 如果新神经元的 $v \approx 0$，则 $\Delta w \to \infty$（梯度爆炸）。

**解决：** 新神经元继承层平均方差 $v_{new} = \text{Mean}(v_{existing})$。

#### F.4 Fisher 熵 (Fisher Entropy)

$$H = -\sum_i p_i \log p_i, \quad p_i = \frac{I_i}{\sum_j I_j}$$

**解读：**
- 熵高 (> 0.8)：重要性分布均匀 → 存在冗余神经元
- 熵低 (< 0.3)：少数神经元承担大部分工作 → 网络过于稀疏
- 熵适中 (0.4-0.7)：理想状态

---

**文档维护者：** LNN Research Team
**联系方式：** (Your Email)
**许可证：** MIT License

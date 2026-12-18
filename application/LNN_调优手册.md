# LNN (Living Neural Network) 网络调优手册

## 目录

1. [参数总览](#1-参数总览)
2. [网络架构调优](#2-网络架构调优)
3. [进化策略调优](#3-进化策略调优)
4. [训练超参数调优](#4-训练超参数调优)
5. [三阶段调度调优](#5-三阶段调度调优)
6. [场景化配置方案](#6-场景化配置方案)
7. [故障诊断与调优](#7-故障诊断与调优)
8. [自动超参数优化 (AutoHPO)](#8-自动超参数优化-autohpo)
9. [实验设计建议](#9-实验设计建议)

---

## 1. 参数总览

### 1.1 配置文件位置

推荐使用 YAML 配置系统，配置文件位于 `src/configs/` 目录：

| 目录/文件 | 功能 |
|---------|------|
| `_base_/default.yaml` | 全局默认配置 |
| `_base_/model/*.yaml` | 模型配置（3种策略） |
| `_base_/evolution/*.yaml` | 进化策略配置 |
| `experiments/*.yaml` | 具体实验配置 |

**主要配置类别**：

| 配置类别 | YAML路径 | 功能 |
|---------|----------|------|
| 数据配置 | `data.*` | 批大小、增强策略 |
| 模型配置 | `model.*` | 网络类型、通道数 |
| 进化配置 | `evolution.*` | 剪枝率、生长率、方案选择 |
| 训练配置 | `training.*` | 学习率、优化器、调度器 |
| 输出配置 | `output.*` | 保存路径、日志 |

> 兼容方式：也可使用 `src/configs/lnn_config.py` 中的 Python 字典配置。

### 1.2 三种进化策略

| 策略 | 模型类 | 导入方式 | 特点 |
|------|--------|----------|------|
| 神经元级 | FilterResNet50（实现类 `LifeResNet50`） | `from models.lnn import LifeResNet50` | 整个Filter物理删除/生长 |
| 连接级 | `SparseLifeResNet50` | `from models.lnn import SparseLifeResNet50` | 单个权重稀疏化 |
| 统一融合 | `UnifiedLifeResNet50` | `from models.lnn import UnifiedLifeResNet50` | 双层协同进化 (推荐) |

> 术语提示：文档中的“FilterResNet-50”对应代码实现类 `LifeResNet50`；当需要编写脚本或导入模块时，请按代码类名使用。

### 1.2 参数影响关系图

```
                    ┌─────────────────────┐
                    │   最终模型性能      │
                    └─────────────────────┘
                              ↑
        ┌─────────────────────┼─────────────────────┐
        ↓                     ↓                     ↓
  ┌───────────┐        ┌───────────┐        ┌───────────┐
  │  准确率   │        │  压缩比   │        │  训练时间  │
  └───────────┘        └───────────┘        └───────────┘
        ↑                     ↑                     ↑
   ┌────┴────┐           ┌────┴────┐           ┌────┴────┐
   │网络深度 │           │剪枝率   │           │批大小   │
   │学习率   │           │生长率   │           │手术间隔  │
   │精调期   │           │最小通道 │           │Epochs   │
   └─────────┘           └─────────┘           └─────────┘
```

---

## 2. 网络架构调优

### 2.1 网络深度选择

```python
MODEL_CONFIG = {
    'depth': 50,  # 可选: 18, 34, 50
}
```

| 深度 | 初始参数 | 适用数据规模 | 特点 |
|------|---------|-------------|------|
| 18 | ~11M | <5K | 收敛快，不易过拟合 |
| 34 | ~21M | 5K-50K | 平衡选择 |
| 50 | ~25M | >10K | 表达能力强，LNN自动压缩 |

**调优建议：**

- **保守策略**：数据量少时选择浅层网络
- **激进策略**：使用深层网络 + 高剪枝率，让LNN自动找到最优结构
- **推荐策略**：保留ResNet-50，配合 `base_prune_rate=0.1` 实现自适应压缩

### 2.2 基础通道数

```python
'base_channels': 64,  # 默认64，可调整为32或128
```

| 值 | 效果 | 场景 |
|----|------|------|
| 32 | 参数减少75%，精度下降2-5% | 极限压缩、边缘部署 |
| 64 | 标准配置 | 通用场景 |
| 128 | 参数增加4倍，精度提升1-2% | 高精度需求 |

### 2.3 最小通道约束

```python
'min_channels': 8,  # 每层最少保留的通道数
```

**作用**：防止某一层被完全剪枝导致网络断裂

| 值 | 风险 | 收益 |
|----|------|------|
| 4 | 可能导致信息瓶颈 | 极致压缩 |
| 8 | 平衡选择（推荐） | 安全边界 |
| 16 | 限制压缩上限 | 稳定性好 |

---

## 3. 进化策略调优

### 3.1 剪枝率 (Prune Rate)

```python
EVOLUTION_CONFIG = {
    'base_prune_rate': 0.08,  # 每次手术剪枝的比例
}
```

**数学含义**：每次手术移除 Fisher 分数最低的 `prune_rate × 100%` 神经元

| 值 | 效果 | 适用场景 |
|----|------|---------|
| 0.03 | 保守剪枝，精度损失小 | 高精度要求 |
| 0.08 | 平衡配置（推荐） | 通用场景 |
| 0.15 | 激进剪枝，快速压缩 | 快速实验 |
| 0.20 | 极限压缩 | 不推荐，易崩溃 |

**调优公式**：

```
推荐剪枝率 = 0.05 + 0.03 × log10(数据量/1000)
```

例如：3886张图 → `0.05 + 0.03 × log10(3.886) ≈ 0.068`

### 3.2 生长率 (Grow Rate)

```python
'base_grow_rate': 0.05,  # 每次手术生长的比例
```

**作用**：通过 Mitosis 增加网络容量，探索更优拓扑

| 值 | 效果 | 适用场景 |
|----|------|---------|
| 0.00 | 纯剪枝模式 | 只需压缩，不需探索 |
| 0.03 | 保守生长 | 数据量小，防止过拟合 |
| 0.05 | 平衡配置（推荐） | 通用场景 |
| 0.10 | 激进探索 | 数据量大，需要更高容量 |

**黄金法则**：

```
生长率 ≤ 剪枝率 × 0.7
```

确保网络整体趋势是压缩而非膨胀。

### 3.3 手术间隔 (Surgery Interval)

```python
'surgery_interval': 50,  # 每多少步执行一次手术
```

**单位**：训练步数（batch数）

| 值 | 手术频率 | 效果 |
|----|---------|------|
| 20 | 非常频繁 | 快速探索，但不稳定 |
| 50 | 频繁（推荐） | 平衡探索与稳定 |
| 100 | 中等 | 更稳定，探索较慢 |
| 200 | 低频 | 保守，接近传统训练 |

**动态调整**：

```python
# 三阶段中，手术间隔会自动调整
探索期: surgery_interval (基础值)
收敛期: surgery_interval × (1 + cosine_factor)  # 逐渐增加
精调期: 200 或 ∞ (停止手术)
```

### 3.4 神经元上限

```python
'max_neurons': 512,  # 每层最大神经元数
```

**作用**：防止生长失控导致显存溢出

| 网络 | 原始最大通道 | 建议max_neurons |
|------|-------------|-----------------|
| ResNet-18 | 512 | 512 |
| ResNet-34 | 512 | 512 |
| ResNet-50 | 2048 | 1024-2048 |

### 3.5 剪枝模式选择

```python
EVOLUTION_CONFIG = {
    'pruning_mode': 'neuron',  # 可选: 'neuron', 'connection', 'hybrid'
}
```

**剪枝模式说明**：

| 模式 | 粒度 | 特点 | 适用场景 |
|------|------|------|---------|
| neuron | 神经元级（通道级） | 删除整个滤波器/神经元 | 传统压缩，硬件友好 |
| connection | 连接级 | 删除单个权重连接 | 极致稀疏化，研究用途 |
| hybrid | 混合 | **同时使用两种策略** | 最佳平衡 |

**架构设计** (模块化结构)：

```
┌─────────────────────────────────────────────────────────────┐
│                    models/lnn/ 模块化架构                    │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  core/                          # 核心原子层                │
│  ├── life_conv.py              ← LifeConv2d (神经元级)      │
│  ├── life_linear.py            ← LifeLinear (神经元级)      │
│  ├── sparse_life_conv.py       ← SparseLifeConv2d (连接级)  │
│  ├── sparse_life_linear.py     ← SparseLifeLinear (连接级)  │
│  ├── unified_life_conv.py      ← UnifiedLifeConv2d (统一)   │
│  └── unified_life_linear.py    ← UnifiedLifeLinear (统一)   │
│                                                             │
│  blocks/                        # 残差块                    │
│  ├── life_bottleneck.py        ← LifeBottleneck             │
│  ├── sparse_life_bottleneck.py ← SparseLifeBottleneck       │
│  └── unified_life_bottleneck.py← UnifiedLifeBottleneck      │
│                                                             │
│  networks/                      # 完整网络                  │
│  ├── life_resnet.py            ← FilterResNet50（类 `LifeResNet50`） │
│  ├── sparse_life_resnet.py     ← SparseLifeResNet50         │
│  └── unified_life_resnet.py    ← UnifiedLifeResNet50        │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│  统一进化接口 (每个网络类都有 .evolve() 方法):               │
│                                                             │
│  LifeResNet50.evolve(optimizer, prune_ratio, grow_ratio)   │
│  SparseLifeResNet50.evolve(optimizer, prune_ratio, grow_ratio) │
│  UnifiedLifeResNet50.evolve(optimizer,                      │
│      connection_prune_ratio, filter_grow_ratio,             │
│      connection_grow_ratio, target_filter_ratio,            │
│      target_prune_intensity, max_deaths)                    │
└─────────────────────────────────────────────────────────────┘
```

**统一融合模式配置（推荐）**：

```python
EVOLUTION_CONFIG = {
    'pruning_mode': 'unified',  # 使用 UnifiedLifeResNet50
    
    # 连接级配置
    'connection_prune_rate': 0.10,   # 连接剪枝率
    'connection_grow_rate': 0.05,    # 连接生长率
    
    # 定向灭活配置（target_filter_ratio>0 启用）
    'target_filter_ratio': 0.05,     # 定向灭活目标Filter比例
    'target_prune_intensity': 0.9,   # 目标Filter连接剪枝强度
    
    # Filter 生长
    'filter_grow_rate': 0.05,        # Filter生长率
    'enable_passive_death': True,    # 被动死亡检测
}
```

**三种策略的进化调用示例**：

```python
from models.lnn import LifeResNet50, SparseLifeResNet50, UnifiedLifeResNet50

# 方式1: 神经元级进化 (FilterResNet-50 / 类 `LifeResNet50`)
model = LifeResNet50(num_classes=3)
stats = model.evolve(
    optimizer, 
    prune_ratio=0.1,      # 神经元剪枝率
    grow_ratio=0.05       # 神经元生长率
)

# 方式2: 连接级进化 (SparseLifeResNet50)
model = SparseLifeResNet50(num_classes=3)
stats = model.evolve(
    optimizer, 
    prune_ratio=0.1,      # 连接剪枝率
    grow_ratio=0.05       # 连接生长率
)

# 方式3: 统一融合进化 (UnifiedLifeResNet50) ★推荐
model = UnifiedLifeResNet50(num_classes=3)
stats = model.evolve(
    optimizer,
    connection_prune_ratio=0.1,    # 连接剪枝率
    filter_grow_ratio=0.05,        # Filter生长率
    connection_grow_ratio=0.05,    # 连接生长率
    target_filter_ratio=0.05,      # >0启用定向灭活，=0纯连接剪枝
    target_prune_intensity=0.9,    # 目标Filter连接剪枝强度
)

# 返回统一统计
# stats = {
#     'before_connections': 23512130,
#     'after_connections': 19527581,
#     'evolution_count': 1,
#     ...
# }
```

**模式对比**：

```
神经元级剪枝:
┌──────────────────┐     ┌──────────────────┐
│ ○ ○ ○ ○ ○ ○ ○ ○ │  →  │ ○ ○ ○ ○ ○      │  (删除3个滤波器)
│ ○ ○ ○ ○ ○ ○ ○ ○ │     │ ○ ○ ○ ○ ○      │
└──────────────────┘     └──────────────────┘

连接级剪枝:
┌──────────────────┐     ┌──────────────────┐
│ ○─○─○─○─○─○─○─○ │  →  │ ○ ○─○ ○─○─○ ○  │  (删除稀疏连接)
│ ○─○─○─○─○─○─○─○ │     │ ○─○ ○ ○─○ ○─○  │
└──────────────────┘     └──────────────────┘

混合模式: 先神经元级，后连接级，协同压缩
```

**选择建议**：

| 场景 | 推荐模式 | 原因 |
|------|---------|------|
| 部署到边缘设备 | neuron | 结构化稀疏，硬件加速友好 |
| 学术研究/论文 | hybrid | 展示两种技术的协同效果 |
| 追求极致压缩 | hybrid → connection | 先用混合，后切换连接级 |
| 首次使用LNN | neuron | 简单稳定，易于理解 |

**混合模式执行顺序**：

```
每次手术:
1. 神经元级剪枝 (prune_global)
   ↓
2. 神经元级生长 (grow_global)
   ↓
3. 连接级剪枝 (prune_connections_global)
   ↓  检测死亡神经元 → 级联同步下游层
4. 连接级生长 (grow_connections_global)
```

**三阶段调度器对混合模式的支持**：

```python
# 调度器自动计算各阶段的剪枝/生长率
evo_config = scheduler.get_rates(epoch, entropy)

# 返回:
# {
#     'prune_rate': 0.08,              # 神经元级
#     'grow_rate': 0.05,               # 神经元级
#     'connection_prune_rate': 0.05,   # 连接级
#     'connection_grow_rate': 0.03,    # 连接级
#     'surgery_interval': 50,
#     'phase': 'exploration',
# }
```

**注意事项**：

1. **统一包装器**：使用单一的 `EvolutionaryOptimizerWrapper` 管理两种剪枝模式
2. **级联同步**：连接级剪枝导致神经元死亡时，自动同步下游层输入维度
3. **稀疏度计算方式**：
   - 神经元级：`1 - 当前通道数/原始通道数`
   - 连接级：`1 - 当前连接数/最大连接数`
4. **GPU加速**：连接级稀疏在当前GPU上加速效果有限，主要用于研究
5. **模型兼容性**：连接级剪枝需要模型使用 `SparseLifeConv2d` 和 `SparseLifeLinear`

---

## 4. 训练超参数调优

### 4.1 学习率

```python
TRAINING_CONFIG = {
    'adam': {
        'lr': 1e-4,  # Adam初始学习率
    },
    'sgd': {
        'lr': 0.01,  # SGD初始学习率
    },
}
```

**LNN特殊考量**：

由于网络结构动态变化，学习率需要比静态网络更保守：

| 优化器 | 静态网络推荐 | LNN推荐 | 原因 |
|--------|-------------|---------|------|
| Adam | 1e-3 | 1e-4 ~ 3e-4 | 手术后梯度信号变化 |
| SGD | 0.1 | 0.01 ~ 0.03 | 动量累积被重置 |

**学习率调度器选择**：

```python
'lr_scheduler': 'cosine',  # 推荐: cosine > step > plateau
```

| 调度器 | 适用场景 | 与LNN配合 |
|--------|---------|----------|
| cosine | 固定epochs数 | ★★★★★ 平滑过渡 |
| step | 需要阶段性调整 | ★★★☆☆ 可能与手术冲突 |
| plateau | 不确定收敛时间 | ★★☆☆☆ 触发时机难控制 |

### 4.2 批大小

```python
DATA_CONFIG = {
    'batch_size': 32,  # LNN推荐较小批大小
}
```

| 批大小 | 显存占用 | Fisher估计质量 | 建议 |
|--------|---------|---------------|------|
| 16 | 低 | 噪声大 | 显存不足时 |
| 32 | 中（推荐） | 较好 | 通用配置 |
| 64 | 高 | 好 | 显存充足时 |
| 128 | 很高 | 很好 | 不推荐LNN |

**LNN显存估算**：

```
LNN显存 ≈ 静态网络显存 × 1.3 + 手术时额外峰值
```

### 4.3 训练轮数

```python
'epochs': 30,  # 总训练轮数
```

| 数据规模 | 推荐epochs | 原因 |
|---------|-----------|------|
| <3K | 20-30 | 防止过拟合 |
| 3K-10K | 30-50 | LNN需要时间探索 |
| >10K | 50-100 | 充分利用数据 |

---

## 5. 三阶段调度调优

### 5.1 阶段比例配置

```python
# 当前配置: 2:4:4 (探索:收敛:精调)
'explore_phase_ratio': 0.2,    # 探索期结束点 (20%)
'finetune_phase_ratio': 0.6,   # 精调期开始点 (60%)
```

**阶段划分可视化**（以30 epochs为例）：

```
Epoch:  0    6    18   30
        |====|========|========|
        探索期  收敛期   精调期
        (20%)  (40%)   (40%)
        
手术率:  高     逐渐降低   极低/停止
```

### 5.2 不同场景的阶段配比

| 场景 | 探索:收敛:精调 | 配置方式 |
|------|---------------|---------|
| 快速实验 | 3:5:2 | `explore=0.3, finetune=0.8` |
| 平衡配置 | 2:4:4 | `explore=0.2, finetune=0.6` |
| 高精度 | 1:3:6 | `explore=0.1, finetune=0.4` |
| 极致压缩 | 4:4:2 | `explore=0.4, finetune=0.8` |

### 5.3 各阶段行为详解

**探索期 (Exploration)**：
```python
prune_rate = base_prune_rate × 1.2  # 放大20%
grow_rate = base_grow_rate × 1.2
surgery_interval = base_interval
```
- 目标：快速搜索拓扑空间
- 特点：高频手术，参数量波动大

**收敛期 (Convergence)**：
```python
# 余弦退火
t = (epoch - explore_end) / (converge_end - explore_end)
cosine_factor = 0.5 × (1 + cos(π × t))

prune_rate = min_rate + (base_rate - min_rate) × cosine_factor
surgery_interval = base_interval × (1 + (1 - cosine_factor))
```
- 目标：稳定结构，逐渐减少变动
- 特点：手术率渐减，间隔渐增

**精调期 (Fine-tuning)**：
```python
if current_entropy > threshold × target_entropy:
    prune_rate = finetune_rate  # 触发维护性剪枝
    grow_rate = 0
else:
    prune_rate = 0  # 停止手术
    grow_rate = 0
```
- 目标：权重精调，保持结构
- 特点：熵门控，极少手术

### 5.4 熵门控阈值

```python
'entropy_gate_threshold': 1.2,  # 熵超过目标的120%时触发剪枝
```

**作用**：精调期检测结构"健康度"

| 阈值 | 触发难度 | 效果 |
|------|---------|------|
| 1.1 | 易触发 | 更多维护性剪枝 |
| 1.2 | 中等（推荐） | 平衡 |
| 1.5 | 难触发 | 几乎不剪枝 |

---

## 6. 场景化配置方案

### 6.1 场景A：当前数据集（~3.5K图像）

```python
# 推荐配置：平衡精度与压缩
MODEL_CONFIG = {'depth': 50, 'min_channels': 8}

EVOLUTION_CONFIG = {
    'base_prune_rate': 0.08,
    'base_grow_rate': 0.05,
    'surgery_interval': 50,
    'max_neurons': 1024,
    'explore_phase_ratio': 0.2,
    'finetune_phase_ratio': 0.6,
}

TRAINING_CONFIG = {
    'epochs': 30,
    'adam': {'lr': 1e-4},
    'warmup_epochs': 3,
    'cooldown_epochs': 3,
}

DATA_CONFIG = {'batch_size': 32}
```

预期结果：
- 准确率：~88-91%
- 压缩比：~2-3×
- 训练时间：~30分钟 (GPU)

### 6.2 场景B：未来大数据集（>10K图像）

```python
MODEL_CONFIG = {'depth': 50, 'min_channels': 16}

EVOLUTION_CONFIG = {
    'base_prune_rate': 0.10,
    'base_grow_rate': 0.08,
    'surgery_interval': 100,
    'max_neurons': 2048,
    'explore_phase_ratio': 0.3,
    'finetune_phase_ratio': 0.7,
}

TRAINING_CONFIG = {
    'epochs': 50,
    'adam': {'lr': 3e-4},
    'warmup_epochs': 5,
}

DATA_CONFIG = {'batch_size': 64}
```

### 6.3 场景C：追求最高精度

```python
MODEL_CONFIG = {'depth': 50, 'min_channels': 32}

EVOLUTION_CONFIG = {
    'base_prune_rate': 0.03,  # 非常保守
    'base_grow_rate': 0.02,
    'surgery_interval': 100,
    'explore_phase_ratio': 0.1,
    'finetune_phase_ratio': 0.4,  # 60%精调期
}

TRAINING_CONFIG = {
    'epochs': 40,
    'adam': {'lr': 5e-5},  # 更小学习率
}
```

### 6.4 场景D：追求最大压缩

```python
MODEL_CONFIG = {'depth': 50, 'min_channels': 4}

EVOLUTION_CONFIG = {
    'base_prune_rate': 0.15,  # 激进剪枝
    'base_grow_rate': 0.03,   # 限制生长
    'surgery_interval': 30,   # 频繁手术
    'max_neurons': 256,       # 限制上限
    'explore_phase_ratio': 0.4,
    'finetune_phase_ratio': 0.8,
}
```

---

## 7. 故障诊断与调优

### 7.1 训练不稳定（Loss震荡）

**症状**：Loss曲线剧烈波动，不收敛

**诊断**：
```python
# 检查进化日志
import pandas as pd
log = pd.read_csv('checkpoints/evolution_log.csv')
print(log['Pruned'].sum(), log['Grown'].sum())  # 手术量过大？
print(log['Entropy'].std())  # 熵波动过大？
```

**解决方案**：

| 原因 | 解决方案 |
|------|---------|
| 手术过频 | 增加 `surgery_interval` 至 100+ |
| 剪枝过猛 | 降低 `base_prune_rate` 至 0.05 |
| 学习率过高 | 降低 `lr` 至原来的1/3 |
| 预热不足 | 增加 `warmup_epochs` 至 5 |

### 7.2 准确率下降明显

**症状**：相比静态网络，准确率下降>5%

**解决方案优先级**：

1. **增加精调期**：
   ```python
   'finetune_phase_ratio': 0.5  # 后50%为精调
   ```

2. **提高最小通道**：
   ```python
   'min_channels': 16  # 从8提高到16
   ```

3. **降低剪枝率**：
   ```python
   'base_prune_rate': 0.05
   ```

4. **禁用生长**：
   ```python
   'base_grow_rate': 0.0  # 纯剪枝模式
   ```

### 7.3 显存溢出

**症状**：CUDA out of memory

**解决方案**：

```python
# 方案1：减小批大小
DATA_CONFIG['batch_size'] = 16

# 方案2：增加显存清理频率
DEVICE_CONFIG['empty_cache_freq'] = 5

# 方案3：使用更浅网络
MODEL_CONFIG['depth'] = 18

# 方案4：限制神经元上限
EVOLUTION_CONFIG['max_neurons'] = 256
```

### 7.4 压缩比不足

**症状**：最终参数量仍然较大

**解决方案**：

```python
# 增加剪枝强度
'base_prune_rate': 0.12

# 限制生长
'base_grow_rate': 0.02

# 延长探索期
'explore_phase_ratio': 0.3

# 降低最小通道
'min_channels': 4
```

### 7.5 手术后梯度爆炸

**症状**：NaN loss，训练崩溃

**解决方案**：

```python
# 1. 添加梯度裁剪（需修改lnn_train.py）
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

# 2. 降低学习率
'lr': 5e-5

# 3. 增加手术间隔
'surgery_interval': 150
```

---

## 8. 自动超参数优化 (AutoHPO)

上述所有超参数都可以通过 AutoHPO 工具自动搜索最优值，无需手动逐一调试。

### 工作原理

AutoHPO 基于 Optuna 贝叶斯优化（TPE 采样器），用 20-30 次实验就能在大参数空间中找到近优解。每次 trial 在独立子进程中执行训练，保证 GPU 显存隔离。

### 使用方式

```bash
# 安装依赖
pip install optuna

# 自动搜索统一进化的最优参数
python -m tools.auto_hpo \
    --search-space configs/hpo/unified_search_space.yaml \
    --n-trials 30

# 运行完成后查看结果
cat experiments/hpo_unified_*/hpo_report.md     # 排名报告
cat experiments/hpo_unified_*/best_params.yaml  # 最优参数
```

### 搜索空间自定义

编辑 `configs/hpo/unified_search_space.yaml`，修改参数范围：

```yaml
search_space:
  evolution.budget_targeted.target_filter_ratio:
    type: float
    low: 0.0
    high: 0.15
  training.optimizer.lr:
    type: log_float
    low: 0.0001
    high: 0.01
```

详细文档见 `docs/AutoHPO_自动超参数优化方案.md`。

---

## 9. 实验设计建议

### 9.1 消融实验设计

| 实验ID | 变量 | 配置 | 目的 |
|--------|------|------|------|
| E1 | Baseline | 原始ResNet-50，无LNN | 对照组 |
| E2 | 纯剪枝 | `grow_rate=0` | 验证剪枝效果 |
| E3 | 纯生长 | `prune_rate=0` | 验证生长效果 |
| E4 | 无调度 | 固定rate，无三阶段 | 验证调度器价值 |
| E5 | 完整LNN | 默认配置 | 完整效果 |

### 9.2 超参数敏感性实验

```python
# 剪枝率敏感性
prune_rates = [0.03, 0.05, 0.08, 0.10, 0.15]

# 手术间隔敏感性
surgery_intervals = [20, 50, 100, 200]

# 最小通道敏感性
min_channels_list = [4, 8, 16, 32]
```

### 9.3 结果记录模板

| 实验 | 准确率 | 参数量 | 压缩比 | 训练时间 | 备注 |
|------|--------|--------|--------|---------|------|
| E1 | | | | | |
| E2 | | | | | |
| ... | | | | | |

### 9.4 可视化分析

```python
import pandas as pd
import matplotlib.pyplot as plt

# 加载进化日志
log = pd.read_csv('checkpoints/evolution_log.csv')

# 参数量演化
plt.figure(figsize=(12, 4))
plt.subplot(1, 3, 1)
plt.plot(log['GlobalStep'], log['Params'])
plt.title('Parameter Evolution')
plt.xlabel('Step')
plt.ylabel('Parameters')

# 手术统计
plt.subplot(1, 3, 2)
plt.bar(['Pruned', 'Grown'], [log['Pruned'].sum(), log['Grown'].sum()])
plt.title('Surgery Statistics')

# 熵变化
plt.subplot(1, 3, 3)
plt.plot(log['GlobalStep'], log['Entropy'])
plt.title('Fisher Entropy')
plt.xlabel('Step')

plt.tight_layout()
plt.savefig('analysis.png')
```

---

## 附录：快速参考卡片

### A. 参数速查表

| 参数 | 默认值 | 范围 | 效果 |
|------|--------|------|------|
| `depth` | 50 | 18/34/50 | ↑更强表达，↑过拟合风险 |
| `base_prune_rate` | 0.08 | 0.03-0.15 | ↑更多压缩，↑精度损失 |
| `base_grow_rate` | 0.05 | 0-0.10 | ↑更多探索，↑过拟合风险 |
| `surgery_interval` | 50 | 20-200 | ↓更频繁，↓稳定性 |
| `min_channels` | 8 | 4-32 | ↑更安全，↓压缩上限 |
| `lr` | 1e-4 | 1e-5-1e-3 | ↑更快收敛，↑不稳定 |
| `epochs` | 30 | 20-100 | ↑更充分，↑时间成本 |

### B. 经验公式

```
推荐剪枝率 = 0.05 + 0.03 × log10(数据量/1000)
推荐生长率 = 剪枝率 × 0.6
推荐手术间隔 = 100 / (剪枝率 × 10)
推荐epochs = max(20, 数据量/200)
```

### C. 检查清单

训练前检查：
- [ ] 数据路径正确
- [ ] 显存足够 (batch_size适当)
- [ ] 配置文件已保存

训练中监控：
- [ ] Loss稳定下降
- [ ] 手术正常执行
- [ ] 无NaN/Inf

训练后验证：
- [ ] 最佳模型已保存
- [ ] 进化日志完整
- [ ] 压缩比符合预期


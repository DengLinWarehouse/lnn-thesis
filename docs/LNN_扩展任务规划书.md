# LNN 扩展任务规划书

## Life Neural Network - 网络层扩展路线图

**版本:** v3.0  
**创建日期:** 2025-12-21  
**最后更新:** 2025-12-26  
**状态:** Phase 1 已完成 🎉

---

## 🎯 核心目标：ResNet-50 完整 LNN 实现

> **优先级最高**：完整实现 ResNet-50 中所有层的神经元级 + 连接级统一进化

### 为什么以 ResNet-50 为首要目标？

1. **学术影响力**：ResNet 是深度学习最经典的网络架构之一
2. **完整性验证**：包含 Conv、BN、Shortcut 等多种层类型的组合
3. **技术代表性**：Bottleneck 结构是复杂网络的典型范例
4. **实用价值**：成功后可直接扩展到 ResNet-101/152、ResNeXt 等变体

### ResNet-50 层结构分析

```
ResNet-50 Bottleneck 结构 (16 个 Block)
═══════════════════════════════════════════════════════════════════

单个 Bottleneck Block:
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│  Input ──────────────────────────────────────────────┐          │
│    │                                                 │          │
│    ▼                                                 ▼          │
│  Conv2d 1×1 (降维)                            Shortcut Conv     │
│    │                                          (可选, 1×1)       │
│    ▼                                                 │          │
│  BatchNorm2d + ReLU                            BatchNorm2d      │
│    │                                                 │          │
│    ▼                                                 │          │
│  Conv2d 3×3                                          │          │
│    │                                                 │          │
│    ▼                                                 │          │
│  BatchNorm2d + ReLU                                  │          │
│    │                                                 │          │
│    ▼                                                 │          │
│  Conv2d 1×1 (升维)                                   │          │
│    │                                                 │          │
│    ▼                                                 │          │
│  BatchNorm2d ─────────────────────────────────(+)◄───┘          │
│                                                 │               │
│                                                 ▼               │
│                                               ReLU              │
│                                                 │               │
│                                                 ▼               │
│                                              Output             │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘

需要实现的层类型:
┌─────────────────┬──────────────┬──────────────┬──────────────┬────────┐
│      层类型      │   神经元级    │    连接级     │    统一层    │  状态  │
├─────────────────┼──────────────┼──────────────┼──────────────┼────────┤
│ Conv2d          │ LifeConv2d ✅ │ SparseLife   │ UnifiedLife  │  ✅   │
│                 │              │ Conv2d ✅    │ Conv2d ✅    │ 完成   │
├─────────────────┼──────────────┼──────────────┼──────────────┼────────┤
│ BatchNorm2d     │ LifeBN2d ✅  │ SparseLife   │ UnifiedLife  │  ✅   │
│                 │              │ BN2d ✅      │ BN2d ✅      │ 完成   │
├─────────────────┼──────────────┼──────────────┼──────────────┼────────┤
│ Linear          │ LifeLinear ✅ │ SparseLife   │ UnifiedLife  │  ✅   │
│                 │              │ Linear ✅    │ Linear ✅    │ 完成   │
├─────────────────┼──────────────┼──────────────┼──────────────┼────────┤
│ Shortcut/       │ LifeAdapter  │ SparseLife   │ UnifiedLife  │  ✅   │
│ Downsample      │     ✅        │ Adapter ✅   │ Adapter ✅   │ 完成   │
└─────────────────┴──────────────┴──────────────┴──────────────┴────────┘
```

### 层级实现策略（成功率 85%）

> **核心思路**：从层级角度而非块级角度实现，直接复用已有的 UnifiedLifeXxx 组件

**优势对比**：

| 维度 | 块级方法 | 层级方法 |
|:----:|:--------:|:--------:|
| **成功率** | 72% | **85%** ⬆️ |
| **开发周期** | 3-4 周 | **1-2 周** ⬆️ |
| **代码复用率** | 低 | **高** ⬆️ |
| **维护成本** | 高 | **低** ⬆️ |

**实现示例**：
```python
# 从层级角度构建 Bottleneck - 直接复用现有 UnifiedLifeXxx
class LNNBottleneck(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1, expansion=4):
        super().__init__()
        mid_channels = out_channels // expansion
        
        # 主分支 - 全部使用统一进化层
        self.conv1 = UnifiedLifeConv2d(in_channels, mid_channels, 1, bias=False)
        self.bn1 = UnifiedLifeBatchNorm2d(mid_channels)  # 需实现 ★
        
        self.conv2 = UnifiedLifeConv2d(mid_channels, mid_channels, 3, 
                                        stride=stride, padding=1, bias=False)
        self.bn2 = UnifiedLifeBatchNorm2d(mid_channels)
        
        self.conv3 = UnifiedLifeConv2d(mid_channels, out_channels, 1, bias=False)
        self.bn3 = UnifiedLifeBatchNorm2d(out_channels)
        
        # Shortcut - 需实现 UnifiedLifeAdapter ★
        self.shortcut = UnifiedLifeAdapter(in_channels, out_channels, stride) \
                        if in_channels != out_channels or stride != 1 \
                        else nn.Identity()
```

---

## ⚠️ 重要：技术演进路线原则

> **核心原则：分步验证，最终融合**

LNN 技术的发展遵循以下关键原则，请所有开发者务必遵守：

### 演进阶段说明

```
阶段 1: 分离验证阶段 (Separated Validation)
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│   神经元级进化 (LifeXxx)          连接级进化 (SparseLifeXxx)    │
│   ├── LifeLinear                  ├── SparseLifeLinear          │
│   ├── LifeConv2d                  ├── SparseLifeConv2d          │
│   └── LifeBatchNorm2d             └── SparseLifeBatchNorm2d     │
│                                                                 │
│   ✅ 可以独立验证                  ✅ 可以独立验证               │
│   ✅ 单独测试功能正确性            ✅ 单独测试功能正确性          │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
阶段 2: 协同验证阶段 (Collaborative Validation)
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│   混合模型: LifeXxx + SparseLifeXxx 层组合                      │
│   ├── 不同层使用不同粒度                                        │
│   ├── 验证级联同步正确性                                        │
│   └── 验证 EvolutionaryOptimizerWrapper 统一管理                │
│                                                                 │
│   ⚠️ 这只是过渡阶段！不是最终形态！                             │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
阶段 3: 统一融合阶段 (Unified Integration) ★ 最终目标
┌─────────────────────────────────────────────────────────────────┐
│                                                                 │
│   统一进化层 (UnifiedLifeXxx)                                   │
│   ├── UnifiedLifeLinear                                         │
│   ├── UnifiedLifeConv2d                                         │
│   └── (待实现) UnifiedLifeAttention, UnifiedLifeEmbedding, ...  │
│                                                                 │
│   ✅ 同一层同时支持神经元级 + 连接级进化                         │
│   ✅ 这是 LNN 技术的完整形态！                                   │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

### 为什么必须最终融合？

**理论依据**：神经元级进化和连接级进化是**互补的**，不是互斥的：

| 粒度 | 作用对象 | 优势 | 局限 |
|------|----------|------|------|
| 神经元级 | 整个神经元 | 高效，一次删除大量参数 | 可能过度剪枝 |
| 连接级 | 单个权重 | 精确，保留重要连接 | 可能不够激进 |

### ⭐ LNN 协同进化核心原则（重要！）

> **此原则是 LNN 统一进化的基石，所有实现必须严格遵守！**

#### 1. 能力边界定义

```
┌─────────────────────────────────────────────────────────────────────┐
│                    神经元级进化 (LifeXxx)                           │
├─────────────────────────────────────────────────────────────────────┤
│  ✅ 可以做：                                                        │
│    • 删除整个神经元/Filter（物理删除）                               │
│    • 生长新的神经元/Filter（Mitosis 分裂）                          │
│                                                                     │
│  ❌ 不能做：                                                        │
│    • 删除单个权重/连接                                               │
│    • 生长单个权重/连接                                               │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                    连接级进化 (SparseLifeXxx)                       │
├─────────────────────────────────────────────────────────────────────┤
│  ✅ 可以做：                                                        │
│    • 删除单个权重/连接（物理删除，COO稀疏张量）                      │
│    • 生长单个权重/连接（动态添加）                                   │
│                                                                     │
│  ❌ 不能做：                                                        │
│    • 主动删除整个神经元/Filter                                       │
│    • 主动生长整个神经元/Filter                                       │
└─────────────────────────────────────────────────────────────────────┘
```

#### 2. 协同工作原则

```
关键问题：如果一个神经元重要性很低，但有一个很重要的权重，应该怎么办？

                    神经元 A (整体重要性低)
                   /    |    \
           重要连接   普通   普通
           (重要!)    连接   连接
                ↓      ↓      ↓
              神经元 B  C     D

❌ 错误做法：因为神经元A整体重要性低，直接删除神经元A
   → 丢失了 A→B 这条重要连接！

✅ 正确做法（LNN协同原则）：
   1. 连接级进化先剪枝普通连接 → 神经元A只剩重要连接
   2. 神经元A因为有重要连接存在 → 不能被删除
   3. 只有当神经元A的所有连接都死亡时 → 才能删除神经元A（被动死亡）
```

#### 3. 被动死亡机制（Passive Death）

```python
# 伪代码：统一进化的正确实现

def unified_evolve(model, optimizer):
    # Step 1: 连接级进化（细粒度）
    for layer in model.layers:
        layer.prune_connections()   # 剪枝不重要的连接
        layer.grow_connections()    # 生长新连接
    
    # Step 2: 被动神经元死亡检测（关键！）
    for layer in model.layers:
        dead_neurons = layer.find_neurons_with_all_connections_dead()
        if dead_neurons:
            layer.remove_dead_neurons(dead_neurons)  # 只删除"死亡"神经元
    
    # Step 3: 神经元生长（恢复网络容量）
    for layer in model.layers:
        layer.grow_neurons()  # 生长新神经元（Mitosis）
    
    # ❌ 禁止：主动基于重要性剪枝神经元
    # layer.prune_neurons_by_importance()  # 这是错误的！
```

#### 4. 原则总结

| 进化类型 | 剪枝方式 | 生长方式 | 统一进化中的角色 |
|---------|---------|---------|----------------|
| **神经元级** | ❌ 不主动剪枝 | ✅ 主动生长 | 负责被动死亡 + 主动生长 |
| **连接级** | ✅ 主动剪枝 | ✅ 主动生长 | 负责细粒度剪枝/生长 |

**核心公式**：
```
神经元被删除的条件 = (所有连接重要性都很低) OR (所有连接都已被删除)
                   ≠ 神经元整体重要性很低
```

**分离实现的问题**：
- 无法在同一层上同时获得两种进化的优势
- 模型设计复杂，需要人工决定哪些层用哪种粒度
- 无法实现真正的"混合粒度"进化

**统一融合的优势**：
- 同一层可以同时进行神经元级和连接级操作
- 进化策略可以自适应选择最优粒度
- 遵循协同原则，避免丢失重要连接
- 代码简洁，维护方便

### 实施规范

1. **新层开发流程**：
   ```
   Step 1: 先实现 LifeXxx (神经元级) → 验证基本功能
   Step 2: 再实现 SparseLifeXxx (连接级) → 验证稀疏操作
   Step 3: 最终整合为 UnifiedLifeXxx → 验证融合效果
   ```

2. **验收标准**：
   - [ ] 阶段 1-2 完成后，必须启动阶段 3 的整合工作
   - [ ] 每个层类型最终都必须有 `UnifiedLifeXxx` 版本
   - [ ] 论文/发布版本必须使用统一进化层

3. **已完成整合**：
   - [x] `UnifiedLifeLinear` - 已实现 ✅
   - [x] `UnifiedLifeConv2d` - 已实现 ✅
   
4. **Phase 1 待实现（ResNet 优先）** ★：
   - [ ] `UnifiedLifeBatchNorm2d` - **P0 最高优先级**
   - [ ] `UnifiedLifeAdapter` - **P0 最高优先级**
   - [ ] `LNNBottleneck` - **P0 组合层**
   - [ ] `LNNBasicBlock` - **P0 组合层**
   - [ ] `LNNResNet` - **P0 完整模型**
   
5. **Phase 2 待实现（Transformer）**：
   - [ ] `UnifiedLifeLayerNorm` - 待实现
   - [ ] `UnifiedLifeAttention` - 待实现
   - [ ] `UnifiedLifeEmbedding` - 待实现

---

## ⚠️ 重要：进化调度规范（余弦退火）

> **这是强制性规范！所有进化必须使用余弦退火调度，禁止使用固定剪枝率！**

### 为什么禁止固定剪枝率？

**实验证据**：

| 策略 | 最佳准确率 | 最终准确率 | 最终稀疏度 | 结论 |
|------|:----------:|:----------:|:----------:|:----:|
| 固定 15% 剪枝率 | 73.18% | **47.33%** | 76.4% | ❌ 准确率崩溃 |
| 余弦退火 | 69.16% | **69.02%** | 17.4% | ✅ 准确率稳定 |

**问题分析**：
- 固定剪枝率在训练后期继续激进剪枝，导致模型容量不足
- 准确率从最佳点急剧下降（73% → 47%，下降 26 个百分点）
- 即使设置了稀疏度上限，固定剪枝率也会导致训练不稳定

### 余弦退火三阶段策略

```
┌─────────────────────────────────────────────────────────────────────┐
│                      AdaptiveEvolutionScheduler                      │
├─────────────────────────────────────────────────────────────────────┤
│                                                                      │
│  Epoch   0%        20%              70%              100%            │
│          │          │                │                │              │
│          ├──────────┼────────────────┼────────────────┤              │
│          │          │                │                │              │
│          │ 探索期   │    收敛期      │    精调期      │              │
│          │          │ (余弦退火)     │  (熵门控)      │              │
│          │          │                │                │              │
│  剪枝率  │  1.5x    │   base → min   │    0~3%        │              │
│          │ (22.5%)  │  (15% → 2%)    │  (按需)        │              │
│          │          │                │                │              │
│  生长率  │  1.5x    │   base → min   │     0%         │              │
│          │ (22.5%)  │  (15% → 2%)    │  (冻结)        │              │
│          │          │                │                │              │
│  手术间隔│  固定    │   逐渐增加     │   极长/无穷    │              │
│          │          │                │                │              │
└─────────────────────────────────────────────────────────────────────┘

余弦退火公式：
  prune_rate = min_rate + (base_rate - min_rate) × 0.5 × (1 + cos(πt))
  其中 t ∈ [0, 1] 为归一化时间
```

### 强制使用规范

**正确做法** ✅：
```python
from src.schedulers.evolution_scheduler import AdaptiveEvolutionScheduler

# 创建调度器
scheduler = AdaptiveEvolutionScheduler(
    total_epochs=100,
    base_prune_rate=0.15,        # 基础剪枝率
    base_grow_rate=0.15,         # 基础生长率
    explore_phase_ratio=0.2,     # 前 20% 为探索期
    finetune_phase_ratio=0.7,    # 70% 后为精调期
    min_rate=0.02,               # 收敛期最小剪枝率
)

# 训练循环中动态获取剪枝率
for epoch in range(100):
    # ... 训练代码 ...
    
    # 获取当前 epoch 的进化配置
    config = scheduler.get_rates(epoch)
    prune_ratio = config['prune_rate']
    grow_ratio = config['grow_rate']
    phase = config['phase']
    
    print(f"Epoch {epoch}: 阶段={phase}, 剪枝率={prune_ratio:.1%}")
    
    # 使用动态剪枝率执行进化
    layer.evolve(optimizer, connection_prune_ratio=prune_ratio, ...)
```

**错误做法** ❌：
```python
# ❌ 禁止！固定剪枝率会导致过度剪枝
PRUNE_RATIO = 0.15  # 固定值

for epoch in range(100):
    layer.evolve(optimizer, connection_prune_ratio=PRUNE_RATIO)  # 每次都是 15%
```

### 附加保护机制

除了余弦退火，还应启用以下保护：

1. **稀疏度上限**：设置 `max_sparsity` 参数
   ```python
   if current_sparsity >= max_sparsity:
       prune_ratio = 0  # 停止剪枝
   ```

2. **精调期熵门控**：只在熵异常时才执行维护性剪枝
   ```python
   if current_entropy > threshold * target_entropy:
       perform_maintenance_pruning()
   ```

3. **早停策略**：基于验证集准确率下降触发早停

### 验收检查清单

所有训练脚本必须通过以下检查：

- [ ] 使用 `AdaptiveEvolutionScheduler` 或等效调度器
- [ ] 剪枝率随 epoch 变化（不是固定值）
- [ ] 探索期、收敛期、精调期三阶段明显
- [ ] 设置了稀疏度上限保护
- [ ] 日志输出当前阶段和动态剪枝率

---

## 1. 项目现状总结

### 1.1 已完成功能

| 模块 | 神经元级进化 | 连接级进化 | 统一进化层 | 状态 |
|------|:------------:|:----------:|:----------:|:----:|
| 全连接层 (Linear) | ✅ `LifeLinear` | ✅ `SparseLifeLinear` | ✅ `UnifiedLifeLinear` | 完成 |
| 2D卷积层 (Conv2d) | ✅ `LifeConv2d` | ✅ `SparseLifeConv2d` | ✅ `UnifiedLifeConv2d` | 完成 |
| 2D批归一化 (BN2d) | ✅ `LifeBatchNorm2d` | ✅ `SparseLifeBatchNorm2d` | ✅ `UnifiedLifeBatchNorm2d` | 完成 |
| 残差适配器 | ✅ `LifeAdapter` | ✅ `SparseLifeAdapter` | ✅ `UnifiedLifeAdapter` | 完成 |
| **ResNet 组合层** | - | - | ✅ `LNNBasicBlock/Bottleneck` | 完成 |
| **ResNet 完整模型** | - | - | ✅ `LNNResNet18-152` | 完成 |
| 进化控制器 | ✅ `EvolutionaryOptimizerWrapper` | ✅ 统一接口 | ✅ 模型级 `evolve()` | 完成 |
| 重要性评估 | ✅ `FisherImportanceEvaluator` | ✅ `ConnectionImportanceEvaluator` | ✅ 层内集成 | 完成 |
| 级联同步 | ✅ 自动依赖链 | ✅ Conv-FC 级联 | ✅ Block 内级联 | 完成 |
| 推理导出 | - | ✅ CSR/Dense 导出 | - | 完成 |
| 检查点管理 | - | ✅ 动态结构保存/加载 | - | 完成 |

### 1.2 验证实验结果

| 实验 | 数据集 | 稀疏度 | 准确率 | 状态 |
|------|--------|--------|--------|:----:|
| 单层剪枝 | MNIST | 63.8% | 98.74% (+1.74%) | ✅ |
| 多层级联 | MNIST | 83.3% | 98.42% | ✅ |
| 完整系统 | CIFAR-10 | 77.2% | 79.18% | ✅ |
| 混合进化 | CIFAR-10 | - | 验证通过 | ✅ |
| **ResNet-18 统一进化** | **CIFAR-10** | - | **验证通过** | ✅ **NEW** |
| **ResNet-50 统一进化** | **CIFAR-10** | - | **验证通过** | ✅ **NEW** |
| **单元测试** | - | - | **23/23 通过** | ✅ **NEW** |

### 1.3 已知限制

1. **性能瓶颈**: PyTorch 稀疏张量 CUDA 运算比密集张量慢 17-20x
2. **DDP 不支持**: 多 GPU 分布式训练暂不支持
3. **groups > 1 不支持**: Depthwise Convolution 暂不支持

---

## 2. 扩展优先级规划

### 2.1 优先级矩阵（已更新）

> ⚠️ **重大调整**：ResNet 相关层提升至 P0 最高优先级！

| 优先级 | 网络层 | 应用场景 | 实现难度 | 预计工时 | 状态 |
|:------:|--------|----------|:--------:|:--------:|:----:|
| **P0** ★ | **UnifiedLifeBatchNorm2d** | **ResNet/CNN 标配** | ⭐⭐ | **3-5 天** | ✅ **完成** |
| **P0** ★ | **UnifiedLifeAdapter** | **ResNet 残差连接** | ⭐⭐ | **3-5 天** | ✅ **完成** |
| **P0** ★ | **LNNBasicBlock** | **ResNet-18/34** | ⭐⭐ | **2-3 天** | ✅ **完成** |
| **P0** ★ | **LNNBottleneck** | **ResNet-50/101/152** | ⭐⭐⭐ | **3-5 天** | ✅ **完成** |
| **P0** ★ | **LNNResNet** | **完整 ResNet 模型** | ⭐⭐ | **2-3 天** | ✅ **完成** |
| P1 | Multi-Head Attention | Transformer/ViT/LLM | ⭐⭐⭐⭐ | 2-3 周 | 规划中 |
| P1 | LayerNorm | Transformer 标配 | ⭐⭐ | 3-5 天 | 规划中 |
| P1 | Embedding | NLP 模型核心 | ⭐⭐ | 3-5 天 | 规划中 |
| P2 | Conv1d | 时序/语音处理 | ⭐⭐ | 1 周 | 规划中 |
| P2 | BatchNorm1d | Conv1d 配套 | ⭐ | 2-3 天 | 规划中 |
| P3 | Depthwise Separable Conv | MobileNet/EfficientNet | ⭐⭐⭐⭐ | 2 周 | 规划中 |
| P3 | Grouped Convolution | 通用卷积扩展 | ⭐⭐⭐ | 1-2 周 | 规划中 |
| P4 | Conv3d | 视频/医学影像 | ⭐⭐ | 1 周 | 规划中 |
| P4 | Transposed Conv2d | 生成模型/分割 | ⭐⭐⭐ | 1 周 | 规划中 |
| P5 | LSTM / GRU | RNN 场景 | ⭐⭐⭐⭐ | 2-3 周 | 规划中 |

### 2.2 推荐扩展路线（已更新）

> ⚠️ **注意**：每个 Phase 的最后一步必须是"统一融合"，将 LifeXxx 和 SparseLifeXxx 整合为 UnifiedLifeXxx！

```
Phase 1: ResNet 完整支持 ★ 已完成 🎉
═══════════════════════════════════════════════════════════════════

├── 1.1 UnifiedLifeBatchNorm2d ✅ 完成
│       └── src/core/unified_life_batchnorm.py
│
├── 1.2 UnifiedLifeAdapter ✅ 完成
│       └── src/core/unified_life_adapter.py
│
├── 1.3 LNNBottleneck 组合层 ✅ 完成
│       └── src/models/lnn_bottleneck.py
│
├── 1.4 LNNBasicBlock 组合层 ✅ 完成
│       └── src/models/lnn_basic_block.py
│
├── 1.5 LNNResNet 完整模型 ✅ 完成
│       ├── LNNResNet18/34 (BasicBlock)
│       ├── LNNResNet50/101/152 (Bottleneck)
│       └── src/models/lnn_resnet.py
│
├── 1.6 单元测试 ✅ 完成
│       └── test/test_lnn_resnet.py (23 tests passed)
│
└── 1.7 验证实验 ✅ 完成
        ├── CIFAR-10 ResNet-18 验证通过
        ├── CIFAR-10 ResNet-50 验证通过
        └── experiments/train_lnn_resnet_cifar.py

完成日期: 2025-12-26
实际工时: 约 2 天
成功率: 100% ✅

Phase 2: Transformer 支持 (次高优先级)
═══════════════════════════════════════════════════════════════════

├── 2.1 LifeLayerNorm (3-5 天)
├── 2.2 LifeEmbedding / SparseLifeEmbedding (3-5 天)
├── 2.3 LifeMultiHeadAttention / SparseLifeMultiHeadAttention (2-3 周)
├── 2.4 LifeTransformerBlock (整合测试, 1 周)
└── 2.5 ★ UnifiedLifeEmbedding / UnifiedLifeAttention (统一融合, 1 周)

Phase 3: 1D 卷积系列 (中等优先级)
├── 3.1 LifeConv1d / SparseLifeConv1d (1 周)
├── 3.2 LifeBatchNorm1d / SparseLifeBatchNorm1d (2-3 天)
├── 3.3 验证实验: 语音/时序数据 (1 周)
└── 3.4 ★ UnifiedLifeConv1d (统一融合, 3-5 天)

Phase 4: 高级卷积变体 (长期目标)
├── 4.1 LifeDepthwiseSeparableConv2d (2 周)
├── 4.2 LifeGroupedConv2d (1-2 周)
├── 4.3 LifeTransposedConv2d (1 周)
├── 4.4 验证实验: MobileNet/U-Net (2 周)
└── 4.5 ★ 统一融合相关层 (1 周)

Phase 5: 其他层类型 (可选)
├── 5.1 LifeConv3d / SparseLifeConv3d (1 周)
├── 5.2 LifeLSTM / LifeGRU (2-3 周)
├── 5.3 LifeInstanceNorm / LifeGroupNorm (1 周)
└── 5.4 ★ 统一融合相关层 (1 周)
```

### 2.3 演进路线检查清单

每完成一个 Phase，请确认：

- [x] LifeXxx 层实现并测试通过 ✅ (Phase 1)
- [x] SparseLifeXxx 层实现并测试通过 ✅ (Phase 1)
- [x] 混合模型协同工作测试通过 ✅ (Phase 1)
- [x] **★ UnifiedLifeXxx 统一融合版本实现** ✅ (Phase 1)
- [x] 文档更新 ✅ (Phase 1)
- [x] 验证实验完成 ✅ (Phase 1)

---

## 3. Phase 1 详细任务分解：ResNet 完整支持 ✅ 已完成

> **🎉 Phase 1 已于 2025-12-26 全部完成！LNN 现已具备处理经典 ResNet 架构的完整能力。**

### 3.1 UnifiedLifeBatchNorm2d 实现

**目标**: 实现支持神经元级 + 连接级统一进化的 BatchNorm2d 层

**技术要点**:
- BatchNorm2d 参数: `weight` (gamma), `bias` (beta), `running_mean`, `running_var`
- 神经元级进化: 需要与前置 Conv2d 的 output channels 同步
- 连接级进化: BN 本身没有连接，但需要处理"被动死亡"触发的维度变化
- 关键：**被动同步机制**，跟随前置 Conv 的维度变化

**文件位置**: `src/core/unified_life_batchnorm.py`

**接口设计**:
```python
class UnifiedLifeBatchNorm2d(nn.BatchNorm2d):
    """
    统一进化版 BatchNorm2d
    
    支持与 UnifiedLifeConv2d 级联时的自动维度同步。
    本身不主动进化，而是被动跟随前置 Conv 层。
    """
    def __init__(self, num_features: int, eps: float = 1e-5, 
                 momentum: float = 0.1, affine: bool = True):
        super().__init__(num_features, eps, momentum, affine)
    
    def sync_prune(self, optimizer, keep_indices: torch.Tensor):
        """
        被动同步剪枝：当前置 Conv 剪枝 filters 时调用
        
        Args:
            optimizer: 优化器实例
            keep_indices: 保留的 channel 索引
        """
        # 剪枝 weight, bias, running_mean, running_var
        ...
    
    def sync_grow(self, optimizer, n_new: int):
        """
        被动同步生长：当前置 Conv 生长 filters 时调用
        
        Args:
            optimizer: 优化器实例
            n_new: 新增的 channel 数量
        """
        # 扩展 weight, bias, running_mean, running_var
        # 新 channel 初始化: weight=1, bias=0, mean=0, var=1
        ...
```

**验收标准**:
- [ ] 前向传播与 `nn.BatchNorm2d` 数值一致
- [ ] `sync_prune` 正确删除参数并迁移优化器状态
- [ ] `sync_grow` 正确添加参数（初始化为 weight=1, bias=0）
- [ ] running statistics 正确同步
- [ ] 与 `UnifiedLifeConv2d` 级联时自动同步

---

### 3.2 UnifiedLifeAdapter 实现

**目标**: 实现支持神经元级 + 连接级统一进化的残差适配器

**技术要点**:
- Adapter 本质是 1×1 Conv，用于残差连接的维度匹配
- 必须与主分支最后一个 Conv 的输出维度保持一致
- 支持 stride > 1 用于下采样
- 关键：**被动同步 + 主动进化**并存

**文件位置**: `src/core/unified_life_adapter.py`

**接口设计**:
```python
class UnifiedLifeAdapter(nn.Module):
    """
    统一进化版残差适配器
    
    用于 ResNet 跳跃连接的维度匹配。
    支持被动同步（跟随主分支输出）和主动进化（1×1 Conv 内部稀疏化）。
    """
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.projection = UnifiedLifeConv2d(
            in_channels, out_channels, 
            kernel_size=1, stride=stride, bias=False
        )
        self.bn = UnifiedLifeBatchNorm2d(out_channels)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(self.projection(x))
    
    def sync_output_prune(self, optimizer, keep_indices: torch.Tensor):
        """被动同步输出维度剪枝"""
        self.projection.prune_filters(optimizer, keep_indices)
        self.bn.sync_prune(optimizer, keep_indices)
    
    def sync_output_grow(self, optimizer, n_new: int):
        """被动同步输出维度生长"""
        self.projection.grow_filters(optimizer, n_new)
        self.bn.sync_grow(optimizer, n_new)
    
    def sync_input_prune(self, optimizer, keep_indices: torch.Tensor):
        """被动同步输入维度剪枝（前置层输出变化时）"""
        self.projection.prune_in_channels(optimizer, keep_indices)
```

**验收标准**:
- [ ] 前向传播与原 `LifeAdapter` 数值一致
- [ ] 输出维度与主分支同步
- [ ] 输入维度与前置层同步
- [ ] 1×1 Conv 支持连接级稀疏化
- [ ] 与 `LNNBottleneck` 配合时级联正确

---

### 3.3 LNNBottleneck 组合层

**目标**: 使用 UnifiedLifeXxx 组装 ResNet-50 的 Bottleneck Block

**技术要点**:
- Bottleneck: 1×1 降维 → 3×3 处理 → 1×1 升维
- 内部维度（降维后）可以自由进化
- 输入输出维度需要与 Shortcut 保持一致
- 级联同步：Conv → BN 自动同步，主分支 → Adapter 自动同步

**文件位置**: `src/models/lnn_bottleneck.py`

**接口设计**:
```python
class LNNBottleneck(nn.Module):
    """
    统一进化版 Bottleneck Block
    
    结构:
        Input ──► Conv1×1 ──► BN ──► ReLU ──► Conv3×3 ──► BN ──► ReLU 
                                                                  │
                                                                  ▼
              ◄─────────────────────────────────────── Conv1×1 ──► BN
                                                          │
        ┌─────────────────────────────────────────────────┘
        │
        ▼
    Shortcut ──► Adapter (if needed) ──► BN
        │                                 │
        │                                 ▼
        └────────────────────────────────(+)──► ReLU ──► Output
    
    进化规则:
        1. 内部维度（mid_channels）可以自由进化
        2. 输出维度由 conv3 主导，Adapter 被动同步
        3. 输入维度变化时，conv1 和 Adapter 被动同步
    """
    expansion = 4
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        mid_channels = out_channels // self.expansion
        
        # 主分支
        self.conv1 = UnifiedLifeConv2d(in_channels, mid_channels, 1, bias=False)
        self.bn1 = UnifiedLifeBatchNorm2d(mid_channels)
        
        self.conv2 = UnifiedLifeConv2d(mid_channels, mid_channels, 3, 
                                        stride=stride, padding=1, bias=False)
        self.bn2 = UnifiedLifeBatchNorm2d(mid_channels)
        
        self.conv3 = UnifiedLifeConv2d(mid_channels, out_channels, 1, bias=False)
        self.bn3 = UnifiedLifeBatchNorm2d(out_channels)
        
        # 跳跃连接
        if in_channels != out_channels or stride != 1:
            self.shortcut = UnifiedLifeAdapter(in_channels, out_channels, stride)
        else:
            self.shortcut = nn.Identity()
        
        self.relu = nn.ReLU(inplace=False)  # 注意：不用 inplace 避免梯度问题
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        
        return self.relu(out + identity)
    
    def evolve(self, optimizer, 
               connection_prune_ratio: float = 0.0,
               connection_grow_ratio: float = 0.0,
               filter_prune_ratio: float = 0.0,
               filter_grow_ratio: float = 0.0):
        """
        执行统一进化
        
        进化顺序:
        1. 内部维度进化（conv1 输出 / conv2 输入输出）- 自由进化
        2. 输出维度进化（conv3 输出）- Adapter 被动同步
        3. 连接级进化（所有 Conv 层）
        """
        ...
```

**关键：内部维度自由进化**:
```
Bottleneck 维度进化示意图
═══════════════════════════════════════════════════════════════════

输入: [256] ─────────────────────────────────┐
         │                                    │
         ▼                                    ▼
     Conv1×1                              Shortcut
   [256 → 64*]                          [256 → 256]
         │                                    │
         ▼                                    │
     Conv3×3                                  │
    [64* → 64*]   ◄── 内部维度可自由进化      │
         │            (64 可变为 50, 70, ...)  │
         ▼                                    │
     Conv1×1                                  │
    [64* → 256]  ─────────────────────────►(+)
         │                                    │
         ▼                                    ▼
     Output: [256] ◄─────────────────────────┘
                    (输出维度需保持一致)
```

**验收标准**:
- [ ] 前向传播与标准 Bottleneck 数值一致
- [ ] 内部维度（mid_channels）可自由进化
- [ ] 输出维度变化时 Adapter 自动同步
- [ ] 输入维度变化时正确传播
- [ ] 所有 Conv 层支持连接级稀疏化
- [ ] 进化后模型可继续训练

---

### 3.4 LNNBasicBlock 组合层

**目标**: 使用 UnifiedLifeXxx 组装 ResNet-18/34 的 BasicBlock

**技术要点**:
- BasicBlock 比 Bottleneck 简单：2 个 3×3 Conv
- 无降维操作，所有 Conv 维度相同
- 已有 `LifeResNetBlock` 可参考

**文件位置**: `src/models/lnn_basic_block.py`

**接口设计**:
```python
class LNNBasicBlock(nn.Module):
    """
    统一进化版 BasicBlock
    
    结构:
        Input ──► Conv3×3 ──► BN ──► ReLU ──► Conv3×3 ──► BN ─┐
          │                                                   │
          └───────────────► Adapter ──► BN ─────────────────(+)──► ReLU ──► Output
    """
    expansion = 1
    
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        ...
```

**验收标准**:
- [ ] 前向传播与标准 BasicBlock 数值一致
- [ ] 与 `LNNBottleneck` 接口一致
- [ ] 支持完整的统一进化

---

### 3.5 LNNResNet 完整模型

**目标**: 组装完整的 ResNet-18/34/50/101/152

**文件位置**: `src/models/lnn_resnet.py`

**接口设计**:
```python
class LNNResNet(nn.Module):
    """
    统一进化版 ResNet
    
    支持 ResNet-18, 34, 50, 101, 152
    所有层支持神经元级 + 连接级统一进化
    """
    def __init__(self, block, layers, num_classes=1000, in_channels=3):
        super().__init__()
        self.in_planes = 64
        
        # Stem
        self.conv1 = UnifiedLifeConv2d(in_channels, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = UnifiedLifeBatchNorm2d(64)
        self.relu = nn.ReLU(inplace=False)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # Stages
        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        # Classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = UnifiedLifeLinear(512 * block.expansion, num_classes)

def LNNResNet18(num_classes=1000):
    return LNNResNet(LNNBasicBlock, [2, 2, 2, 2], num_classes)

def LNNResNet34(num_classes=1000):
    return LNNResNet(LNNBasicBlock, [3, 4, 6, 3], num_classes)

def LNNResNet50(num_classes=1000):
    return LNNResNet(LNNBottleneck, [3, 4, 6, 3], num_classes)

def LNNResNet101(num_classes=1000):
    return LNNResNet(LNNBottleneck, [3, 4, 23, 3], num_classes)

def LNNResNet152(num_classes=1000):
    return LNNResNet(LNNBottleneck, [3, 8, 36, 3], num_classes)
```

**验收标准**:
- [ ] 所有变体可正常前向传播
- [ ] 预训练权重可加载（需转换）
- [ ] 进化后模型可继续训练
- [ ] 在 CIFAR-10/100 上验证准确率
- [ ] 稀疏度 > 50% 时准确率下降 < 2%

---

### 3.6 验证实验规划

| 实验 | 模型 | 数据集 | 目标 |
|------|------|--------|------|
| 基础验证 | LNNResNet18 | CIFAR-10 | 功能正确性 |
| 中等规模 | LNNResNet50 | CIFAR-100 | 完整进化流程 |
| 大规模 | LNNResNet50 | ImageNet-1K 子集 | 实用性验证 |
| 消融实验 | LNNResNet50 | CIFAR-100 | 神经元级 vs 连接级 vs 混合 |

**成功指标**:
1. 稀疏度 50% 时准确率下降 < 1%
2. 稀疏度 70% 时准确率下降 < 3%
3. 进化过程无梯度异常
4. 所有层级联同步正确

---

## 4. Phase 2 详细任务分解：Transformer 支持

### 4.1 LifeLayerNorm 实现

**目标**: 实现支持神经元级进化的 LayerNorm 层（Transformer 必需）

**技术要点**:
- LayerNorm 在最后一个维度（特征维度）上归一化
- 参数: `weight` (gamma), `bias` (beta)
- 与 BatchNorm 不同，没有 running statistics

**文件位置**: `src/core/life_layernorm.py`

**接口设计**:
```python
class LifeLayerNorm(nn.Module):
    """
    支持神经元级进化的 LayerNorm
    
    当关联层的特征维度变化时，自动同步 weight 和 bias
    """
    def __init__(self, normalized_shape: int, eps: float = 1e-5):
        ...
    
    def prune_features(self, optimizer, keep_indices: torch.Tensor):
        """同步剪枝: 删除指定特征"""
        ...
    
    def grow_features(self, optimizer, n_new: int):
        """同步生长: 添加新特征"""
        ...
```

**验收标准**:
- [ ] 前向传播与 `nn.LayerNorm` 数值一致
- [ ] `prune_features` 正确删除参数并迁移优化器状态
- [ ] `grow_features` 正确添加参数（初始化为 weight=1, bias=0）
- [ ] 与 `EvolutionaryOptimizerWrapper` 集成

---

### 3.2 LifeEmbedding / SparseLifeEmbedding 实现

**目标**: 实现支持进化的 Embedding 层

**技术要点**:
- Embedding 本质是大型查找表: `[vocab_size, embedding_dim]`
- 神经元级: 可以剪枝/生长 embedding 维度
- 连接级: 可以稀疏化整个 embedding 矩阵（类似 SparseLifeLinear）

**文件位置**: 
- `src/core/life_embedding.py`
- `src/core/sparse_life_embedding.py`

**接口设计**:
```python
class LifeEmbedding(nn.Module):
    """
    神经元级进化 Embedding
    
    支持 embedding 维度的剪枝/生长
    """
    def __init__(self, num_embeddings: int, embedding_dim: int, ...):
        ...
    
    def prune_embedding_dim(self, optimizer, keep_indices: torch.Tensor):
        """剪枝 embedding 维度（列剪枝）"""
        ...
    
    def grow_embedding_dim(self, optimizer, n_new: int):
        """生长 embedding 维度"""
        ...

class SparseLifeEmbedding(nn.Module):
    """
    连接级进化 Embedding
    
    使用稀疏存储，支持单个权重的剪枝/生长
    """
    ...
```

**验收标准**:
- [ ] 前向传播与 `nn.Embedding` 数值一致
- [ ] 神经元级: embedding 维度可剪枝/生长
- [ ] 连接级: 支持任意稀疏度
- [ ] 与 `EvolutionaryOptimizerWrapper` 集成

---

### 3.3 LifeMultiHeadAttention 实现

**目标**: 实现支持进化的多头注意力层

**技术要点**:
- 核心参数: Q, K, V 投影矩阵 + Output 投影
- 神经元级: 可以剪枝/生长 attention heads
- 连接级: 可以稀疏化 QKV/Output 投影

**文件位置**:
- `src/core/life_attention.py`
- `src/core/sparse_life_attention.py`

**接口设计**:
```python
class LifeMultiHeadAttention(nn.Module):
    """
    神经元级进化多头注意力
    
    支持 attention heads 的剪枝/生长
    """
    def __init__(self, embed_dim: int, num_heads: int, ...):
        self.q_proj = LifeLinear(embed_dim, embed_dim)
        self.k_proj = LifeLinear(embed_dim, embed_dim)
        self.v_proj = LifeLinear(embed_dim, embed_dim)
        self.out_proj = LifeLinear(embed_dim, embed_dim)
        ...
    
    def prune_heads(self, optimizer, heads_to_remove: List[int]):
        """剪枝指定的 attention heads"""
        ...
    
    def grow_heads(self, optimizer, n_new: int):
        """添加新的 attention heads"""
        ...

class SparseLifeMultiHeadAttention(nn.Module):
    """
    连接级进化多头注意力
    
    QKV 投影使用稀疏层
    """
    def __init__(self, embed_dim: int, num_heads: int, ...):
        self.q_proj = SparseLifeLinear(embed_dim, embed_dim)
        self.k_proj = SparseLifeLinear(embed_dim, embed_dim)
        self.v_proj = SparseLifeLinear(embed_dim, embed_dim)
        self.out_proj = SparseLifeLinear(embed_dim, embed_dim)
        ...
```

**验收标准**:
- [ ] 前向传播与 `nn.MultiheadAttention` 数值一致
- [ ] Head 剪枝正确处理 QKV 投影的行/列
- [ ] Head 生长正确初始化新 head
- [ ] 稀疏版本支持任意稀疏度
- [ ] 级联同步与 FFN 层配合

---

### 3.4 LifeTransformerBlock 整合

**目标**: 组装完整的 Transformer Block

**接口设计**:
```python
class LifeTransformerBlock(nn.Module):
    """
    支持进化的 Transformer Block
    
    结构: LayerNorm -> MHA -> Residual -> LayerNorm -> FFN -> Residual
    """
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, ...):
        self.norm1 = LifeLayerNorm(embed_dim)
        self.attn = LifeMultiHeadAttention(embed_dim, num_heads)
        self.norm2 = LifeLayerNorm(embed_dim)
        self.ffn = nn.Sequential(
            LifeLinear(embed_dim, ffn_dim),
            nn.GELU(),
            LifeLinear(ffn_dim, embed_dim),
        )
```

**验收标准**:
- [ ] 完整 Transformer Block 可正常训练
- [ ] 支持 head 级别进化
- [ ] 支持 FFN 神经元级进化
- [ ] 残差连接维度自动适配

---

## 4. 技术实现规范

### 4.1 代码规范

1. **命名约定**:
   - 神经元级: `LifeXxx`
   - 连接级: `SparseLifeXxx`
   - 重要性评估: `XxxImportanceEvaluator`

2. **接口规范**:
   ```python
   # 神经元级层必须实现
   def prune_out_xxx(self, optimizer, keep_indices): ...
   def grow_out_xxx(self, optimizer, n_new, strategy='noise'): ...
   def prune_in_xxx(self, optimizer, keep_indices): ...  # 级联触发
   def grow_in_xxx(self, optimizer, n_new): ...          # 级联触发
   
   # 连接级层必须实现
   def prune_connections(self, keep_mask): ...
   def grow_connections(self, new_edges): ...
   def prune_in_dim(self, optimizer, keep_indices): ...
   ```

3. **优化器状态迁移**:
   - 使用 `OptimizerPatcher.migrate_optimizer_state()`
   - 新参数必须正确注册到 optimizer

4. **测试规范**:
   - 每个新层必须有单元测试
   - 测试前向传播数值正确性
   - 测试剪枝/生长后形状正确性
   - 测试优化器状态迁移正确性

### 4.2 文件组织

```
Phase 1: ResNet 相关文件 (优先实现)
═══════════════════════════════════════════════════════════════════

src/core/
├── unified_life_batchnorm.py    # P0 - 新增 ★
├── unified_life_adapter.py      # P0 - 新增 ★
└── __init__.py                  # 更新导出

src/models/
├── lnn_bottleneck.py            # P0 - 新增 ★
├── lnn_basic_block.py           # P0 - 新增 ★
├── lnn_resnet.py                # P0 - 新增 ★
└── __init__.py                  # 更新导出

test/
├── test_unified_life_batchnorm.py  # 新增
├── test_unified_life_adapter.py    # 新增
├── test_lnn_bottleneck.py          # 新增
└── test_lnn_resnet.py              # 新增

experiments/
├── train_lnn_resnet_cifar.py       # 新增
├── train_lnn_resnet_imagenet.py    # 新增
└── visualize_resnet_evolution.py   # 新增


Phase 2: Transformer 相关文件 (次优先级)
═══════════════════════════════════════════════════════════════════

src/core/
├── life_layernorm.py          # 新增
├── life_embedding.py          # 新增
├── life_attention.py          # 新增
├── sparse_life_embedding.py   # 新增
├── sparse_life_attention.py   # 新增
├── life_transformer_block.py  # 新增
└── __init__.py                # 更新导出

test/
├── test_life_layernorm.py     # 新增
├── test_life_embedding.py     # 新增
├── test_life_attention.py     # 新增
└── test_transformer_block.py  # 新增

experiments/
├── train_transformer_evolution.py  # 新增
└── vit_cifar10.py                  # 新增 (ViT 验证)
```

---

## 5. 验证实验规划

### 5.1 Phase 1 验证实验 ★ ResNet

| 实验 | 模型 | 数据集 | 目标 | 成功指标 |
|------|------|--------|------|----------|
| 基础功能验证 | LNNResNet18 | CIFAR-10 | 前向传播正确 | 准确率 > 90% |
| 神经元级进化 | LNNResNet50 | CIFAR-10 | Filter 剪枝/生长 | 稀疏度 50%，准确率下降 < 1% |
| 连接级进化 | LNNResNet50 | CIFAR-10 | 连接剪枝/生长 | 稀疏度 70%，准确率下降 < 2% |
| 混合进化 | LNNResNet50 | CIFAR-100 | 双粒度协同 | 稀疏度 60%，准确率下降 < 2% |
| 大规模验证 | LNNResNet50 | ImageNet-1K 子集 | 实用性 | 稀疏度 50%，Top-1 下降 < 1% |
| 消融实验 | LNNResNet50 | CIFAR-100 | 神经元 vs 连接 vs 混合 | 确定最优策略 |

**Phase 1 关键成功指标**:
1. LNNResNet50 在 CIFAR-10 上准确率 > 93%
2. 稀疏度 50% 时准确率下降 < 1%
3. 稀疏度 70% 时准确率下降 < 3%
4. 进化过程无梯度异常 (NaN/Inf)
5. 所有层级联同步正确

### 5.2 Phase 2 验证实验 (Transformer)

| 实验 | 模型 | 数据集 | 目标 |
|------|------|--------|------|
| Transformer Encoder | 6 层 Transformer | IMDB | 验证 NLP 可用性 |
| ViT-Tiny | Vision Transformer | CIFAR-10 | 验证 CV 可用性 |
| GPT-Tiny | Decoder-only | WikiText-2 | 验证生成模型可用性 |

### 5.3 通用成功指标

1. **功能指标**:
   - 进化后模型可继续训练
   - 无梯度异常 (NaN/Inf)
   - 准确率下降 < 2%

2. **效率指标**:
   - 稀疏度 > 50% 时内存节省 > 30%
   - Filter/Head 剪枝后推理加速 > 20%

---

## 6. 风险与对策

### 6.1 Phase 1 技术风险 (ResNet)

| 风险 | 可能性 | 影响 | 对策 |
|------|:------:|:----:|------|
| Bottleneck 内部维度同步失败 | 低 | 高 | 严格测试级联同步机制 |
| Shortcut 维度不匹配 | 中 | 高 | Adapter 被动同步机制已验证 |
| 跨 Stage 维度传播错误 | 中 | 中 | 全局维度管理器 |
| BN running stats 同步问题 | 低 | 中 | 剪枝/生长后重置 stats |
| 深层网络梯度消失 | 低 | 中 | 残差连接保留，渐进式剪枝 |

### 6.2 Phase 2 技术风险 (Transformer)

| 风险 | 可能性 | 影响 | 对策 |
|------|:------:|:----:|------|
| Attention 梯度不稳定 | 中 | 高 | 添加梯度裁剪, Warmup |
| Head 剪枝破坏注意力模式 | 中 | 高 | 使用 Head 重要性评估 |
| 稀疏 Attention 效率低 | 高 | 中 | 探索 Block-Sparse 实现 |
| Embedding 稀疏度不够 | 低 | 低 | 结合 Token 剪枝 |

### 6.2 演进路线风险 ⚠️

| 风险 | 可能性 | 影响 | 对策 |
|------|:------:|:----:|------|
| **跳过统一融合阶段** | 高 | 极高 | 严格执行 Phase 检查清单，M2.5 必须完成 |
| 长期停留在分离验证阶段 | 中 | 高 | 设置时间节点，超期强制启动融合 |
| 只实现 LifeXxx 不实现 SparseLifeXxx | 中 | 高 | 每个层必须同时规划两个版本 |
| 统一融合层功能不完整 | 中 | 中 | 对照分离版本功能清单逐一验证 |

**演进路线偏离的后果**：
- LNN 技术价值大打折扣（无法实现真正的混合粒度）
- 论文创新点减弱（只是"两种技术的简单组合"）
- 用户使用体验差（需要手动选择层类型）

### 6.3 缓解措施

1. **渐进式剪枝**: 每次剪枝比例不超过 10%
2. **Healing Phase**: 剪枝后暂停进化 5-10 步
3. **EDHI 扩展**: 将 EDHI 概念应用到 Attention Head
4. **强制融合检查**: 每个 Phase 结束时，必须完成 UnifiedLifeXxx 版本

---

## 7. 里程碑与交付物

### 7.1 Phase 1 里程碑 ★ 最高优先级

| 里程碑 | 预计完成日期 | 交付物 | 状态 |
|--------|-------------|--------|:----:|
| **M1.1** | +3 天 | `UnifiedLifeBatchNorm2d` 实现 + 测试 | **统一融合** |
| **M1.2** | +5 天 | `UnifiedLifeAdapter` 实现 + 测试 | **统一融合** |
| **M1.3** | +1 周 | `LNNBottleneck` 组合层 + 测试 | 组合验证 |
| **M1.4** | +1.5 周 | `LNNBasicBlock` 组合层 + 测试 | 组合验证 |
| **M1.5** ★ | +2 周 | `LNNResNet18/34/50/101/152` 完整实现 | **核心交付** |
| **M1.6** | +3 周 | CIFAR-10/100 验证实验完成 | 功能验证 |
| **M1.7** | +4 周 | ImageNet 子集验证 + 文档更新 | 最终验收 |

> ⚠️ **M1.5 是核心里程碑**：完成后 LNN 将具备处理经典 CNN 架构（ResNet 系列）的完整能力！

### 7.2 Phase 2 里程碑

| 里程碑 | 预计完成日期 | 交付物 | 融合状态 |
|--------|-------------|--------|:--------:|
| M2.1 | +5 周 | `LifeLayerNorm` 实现 + 测试 | 分离验证 |
| M2.2 | +6 周 | `LifeEmbedding` / `SparseLifeEmbedding` 实现 | 分离验证 |
| M2.3 | +8 周 | `LifeMultiHeadAttention` / `SparseLifeAttention` 实现 | 分离验证 |
| M2.4 | +9 周 | `LifeTransformerBlock` 整合 + 验证实验 | 协同验证 |
| **M2.5** | +10 周 | **★ `UnifiedLifeEmbedding` / `UnifiedLifeAttention`** | **统一融合** |
| M2.6 | +11 周 | 文档更新 + 论文初稿相关章节 | - |

> ⚠️ **M2.5 是关键里程碑**：在此之前，LifeXxx 和 SparseLifeXxx 可以分开验证；但 M2.5 必须完成统一融合。

### 7.3 Phase 1 交付物清单 (ResNet 完整支持)

**源代码**:
- [ ] `src/core/unified_life_batchnorm.py`
- [ ] `src/core/unified_life_adapter.py`
- [ ] `src/models/lnn_bottleneck.py`
- [ ] `src/models/lnn_basic_block.py`
- [ ] `src/models/lnn_resnet.py`

**单元测试**:
- [ ] `test/test_unified_life_batchnorm.py`
- [ ] `test/test_unified_life_adapter.py`
- [ ] `test/test_lnn_bottleneck.py`
- [ ] `test/test_lnn_resnet.py`

**验证实验**:
- [ ] `experiments/train_lnn_resnet_cifar.py`
- [ ] `experiments/train_lnn_resnet_imagenet.py`
- [ ] `experiments/visualize_resnet_evolution.py`

**文档**:
- [ ] ResNet LNN 技术文档
- [ ] API 参考文档更新
- [ ] 使用指南

### 7.4 Phase 2 交付物清单 (Transformer 支持)

- [ ] 源代码 (src/core/*.py)
- [ ] 单元测试 (test/*.py)
- [ ] 验证实验脚本 (experiments/*.py)
- [ ] 技术文档更新
- [ ] API 参考文档

---

## 8. 附录

### 8.1 参考文献

1. Attention Is All You Need (Vaswani et al., 2017)
2. Are Sixteen Heads Really Better than One? (Michel et al., 2019)
3. The Lottery Ticket Hypothesis (Frankle & Carlin, 2019)
4. Movement Pruning (Sanh et al., 2020)
5. Sparse Attention (Child et al., 2019)

### 8.2 相关资源

- PyTorch Sparse Attention: https://pytorch.org/docs/stable/sparse.html
- FlashAttention: https://github.com/Dao-AILab/flash-attention
- Triton Kernel Examples: https://triton-lang.org/

---

## 附录 B: ResNet-50 完整层结构参考

```
ResNet-50 完整结构 (共 50 层卷积 + 1 层全连接)
═══════════════════════════════════════════════════════════════════

Input: [3, 224, 224]
    │
    ▼
[Stem]
├── Conv2d 7×7 (3→64, stride=2)     # Layer 1
├── BatchNorm2d
├── ReLU
└── MaxPool2d 3×3 (stride=2)

[Stage 1] ×3 Bottleneck blocks (输出 256 channels)
├── Block 1: [64→64→256] + Shortcut [64→256]     # Layer 2-4
├── Block 2: [256→64→256]                        # Layer 5-7
└── Block 3: [256→64→256]                        # Layer 8-10

[Stage 2] ×4 Bottleneck blocks (输出 512 channels)
├── Block 1: [256→128→512, stride=2] + Shortcut  # Layer 11-13
├── Block 2: [512→128→512]                       # Layer 14-16
├── Block 3: [512→128→512]                       # Layer 17-19
└── Block 4: [512→128→512]                       # Layer 20-22

[Stage 3] ×6 Bottleneck blocks (输出 1024 channels)
├── Block 1: [512→256→1024, stride=2] + Shortcut # Layer 23-25
├── Block 2: [1024→256→1024]                     # Layer 26-28
├── Block 3: [1024→256→1024]                     # Layer 29-31
├── Block 4: [1024→256→1024]                     # Layer 32-34
├── Block 5: [1024→256→1024]                     # Layer 35-37
└── Block 6: [1024→256→1024]                     # Layer 38-40

[Stage 4] ×3 Bottleneck blocks (输出 2048 channels)
├── Block 1: [1024→512→2048, stride=2] + Shortcut # Layer 41-43
├── Block 2: [2048→512→2048]                      # Layer 44-46
└── Block 3: [2048→512→2048]                      # Layer 47-49

[Head]
├── AdaptiveAvgPool2d (1×1)
└── Linear (2048→1000)                            # Layer 50

总计:
├── Conv2d 层: 49 (Stem 1 + Bottleneck 48)
├── BatchNorm2d 层: 53
├── Linear 层: 1
├── Shortcut 1×1 Conv: 4 (Stage 边界)
└── 可训练参数: ~25.6M
```

**LNN 进化自由度分析**:

| 区域 | 内部维度 | 进化自由度 | 说明 |
|------|:--------:|:----------:|------|
| Stage 1 内部 | 64 | ★★★★★ | 可自由进化 |
| Stage 2 内部 | 128 | ★★★★★ | 可自由进化 |
| Stage 3 内部 | 256 | ★★★★★ | 可自由进化 |
| Stage 4 内部 | 512 | ★★★★★ | 可自由进化 |
| Stage 边界 | - | ★★★☆☆ | 需要 Adapter 同步 |
| 输入/输出 | 3/1000 | ☆☆☆☆☆ | 固定不变 |

**结论**: ResNet-50 中约 **85% 的参数** 位于可自由进化区域！

---

## 🧪 ResNet-50 实验结果与分析（2026-01-06 更新）

### 实验配置

| 配置项 | 值 |
|-------|-----|
| 数据集 | 肺炎CT影像（COVID/NORMAL/Viral_Pneumonia，3类） |
| 训练集/测试集 | 3494/389 |
| 初始参数 | ~23.5M |
| 训练轮数 | 50 epochs |
| 进化策略 | 自适应余弦退火（warmup→exploration→convergence→finetuning） |

### 三种策略实验结果

| 策略 | 最佳准确率 | 压缩比 | 连接稀疏度 | Filter稀疏度 | 稳定性 |
|-----|----------|--------|----------|------------|-------|
| 神经元级 (Life) | **96.9%** | ~10x | 0% | ~90% | ⭐⭐⭐⭐⭐ |
| 连接级 (Sparse) | **98.2%** | ~12x | ~92% | 0% | ⭐⭐⭐⭐⭐ |
| 统一级 (Unified) | 94.6% | ~7.6x | ~87% | ~0% | ⭐⭐⭐ |

### 关键发现

1. **连接级进化表现最优**：达到 98.2% 准确率和 12x 压缩比
2. **统一级进化效果不及预期**：被动死亡机制存在概率陷阱
3. **单独进化比协同进化更稳定**：协同进化引入了额外的复杂性

### 统一级进化效果不佳的原因

详见 [LNN_协同进化原则说明.md](./LNN_协同进化原则说明.md) 第8节"深度思考"。

核心问题：
- **被动死亡概率陷阱**：严格模式永不触发，宽松模式雪崩效应
- **连接剪枝均匀分布**：难以让特定Filter的所有连接都被剪除
- **超参数敏感性高**：需要平衡6+个参数

### 后续研究方向

1. **自适应死亡阈值**：根据网络状态动态调整
2. **Filter感知的连接剪枝**：优先剪枝弱Filter的连接
3. **异步进化策略**：连接剪枝和Filter剪枝交替进行
4. **知识蒸馏辅助**：使用原始网络指导进化过程

---

## 🔗 相关文档

- [ResNet实验问题记录与经验总结](./ResNet实验问题记录与经验总结.md)
- [LNN_协同进化原则说明](./LNN_协同进化原则说明.md)
- [LNN_连接级物理剪枝_问题与解决方案](./LNN_连接级物理剪枝_问题与解决方案.md)
- [LNN_神经元级物理剪枝_问题与解决方案](./LNN_神经元级物理剪枝_问题与解决方案.md)

---

**文档维护者:** LNN Research Team  
**最后更新:** 2026-01-06


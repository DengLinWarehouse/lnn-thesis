# LNN 文档更新日志
**Document Change Log**

---

## 2026-01-06 - v3.1.0 ResNet 实验问题总结与统一进化深度分析 📊

### 概述

本次更新**全面总结了 ResNet-50 上三种进化策略的实验结果**，并深入分析了统一级进化效果不如单独进化的原因。

### 新增文档

| 文件 | 功能 |
|------|------|
| `docs/ResNet实验问题记录与经验总结.md` | 三种策略在 ResNet 上的完整实验记录 |
| `基于ResNet的肺炎CT影像识别/docs/LNN_ResNet实现问题与解决方案.md` | 实现过程中的所有问题和解决方案 |

### 更新文档

| 文件 | 更新内容 |
|------|---------|
| `LNN_协同进化原则说明.md` | 新增第8节"深度思考：为什么统一级进化效果不如单独进化？" |
| `LNN_扩展任务规划书.md` | 新增"ResNet-50 实验结果与分析"章节 |

### 关键发现

1. **实验结果**：

| 策略 | 最佳准确率 | 压缩比 |
|-----|----------|--------|
| 神经元级 | 96.9% | ~10x |
| 连接级 | **98.2%** | ~12x |
| 统一级 | 94.6% | ~7.6x |

2. **统一级进化效果不佳的核心原因**：
   - **被动死亡概率陷阱**：严格模式永不触发，宽松模式雪崩效应
   - **连接剪枝均匀分布**：难以让特定 Filter 的所有连接都被剪除
   - **级联效应风险**：Filter 死亡会传导到下游层
   - **超参数敏感性高**：需要平衡 6+ 个参数

3. **踩坑记录（完整列表）**：
   - CUDA 断言错误（类别数不匹配）
   - AttributeError（should_evolve 方法不存在）
   - BN 层维度不匹配崩溃
   - Filter 稀疏度始终为 0%
   - 雪崩效应（功能性死亡阈值）
   - 生长功能不触发

### 后续研究方向

1. 自适应死亡阈值
2. Filter 感知的连接剪枝
3. 异步进化策略
4. 知识蒸馏辅助

---

## 2025-12-26 - v3.0.0 ResNet 完整统一进化实现 🎉 里程碑更新

### 概述

这是 LNN 技术的**重大里程碑更新**！完整实现了 ResNet 架构中所有层类型的神经元级 + 连接级统一进化。

**核心成就**：ResNet-18/34/50/101/152 全系列现已可用！

### 新增文件

| 文件路径 | 功能 |
|---------|------|
| `src/core/unified_life_batchnorm.py` | 统一进化 BatchNorm2d |
| `src/core/unified_life_adapter.py` | 统一进化残差适配器 |
| `src/models/lnn_basic_block.py` | LNN ResNet BasicBlock |
| `src/models/lnn_bottleneck.py` | LNN ResNet Bottleneck |
| `src/models/lnn_resnet.py` | LNN ResNet 完整模型 |
| `src/models/__init__.py` | 模型导出模块 |
| `test/test_lnn_resnet.py` | ResNet 单元测试 (23 tests) |
| `experiments/train_lnn_resnet_cifar.py` | CIFAR-10/100 验证脚本 |

### 新增组件

#### 1. `UnifiedLifeBatchNorm2d` - 统一进化 BatchNorm2d
```python
class UnifiedLifeBatchNorm2d(nn.BatchNorm2d):
    def sync_prune_channels(self, optimizer, keep_indices)  # 同步剪枝
    def sync_grow_channels(self, optimizer, n_new)          # 同步生长
```
- 配合 `UnifiedLifeConv2d` 自动同步通道变化
- 支持 `running_mean` / `running_var` 的动态调整
- 优化器状态正确迁移

#### 2. `UnifiedLifeAdapter` - 统一进化残差适配器
```python
class UnifiedLifeAdapter(nn.Module):
    def sync_prune_output(self, optimizer, keep_indices)  # 输出同步剪枝
    def sync_grow_output(self, optimizer, n_new)          # 输出同步生长
    def sync_prune_input(self, optimizer, keep_indices)   # 输入同步剪枝
    def sync_grow_input(self, optimizer, n_new)           # 输入同步生长
```
- 内部使用 `UnifiedLifeConv2d` 1×1 卷积
- 支持 Shortcut 连接的进化
- 恒等初始化（当维度匹配时）

#### 3. `LNNBasicBlock` - ResNet-18/34 基础块
```python
class LNNBasicBlock(nn.Module):
    # 2 个 UnifiedLifeConv2d + 2 个 UnifiedLifeBatchNorm2d + UnifiedLifeAdapter
    def evolve(self, optimizer, ...)  # 统一进化接口
```

#### 4. `LNNBottleneck` - ResNet-50/101/152 瓶颈块
```python
class LNNBottleneck(nn.Module):
    # 3 个 UnifiedLifeConv2d + 3 个 UnifiedLifeBatchNorm2d + UnifiedLifeAdapter
    # 支持内部维度 (mid_channels) 进化
    def evolve(self, optimizer, ...)  # 统一进化接口
```

#### 5. `LNNResNet` - 完整 ResNet 模型
```python
# 支持的架构
LNNResNet18(num_classes=10)       # ResNet-18
LNNResNet34(num_classes=10)       # ResNet-34
LNNResNet50(num_classes=1000)     # ResNet-50
LNNResNet101(num_classes=1000)    # ResNet-101
LNNResNet152(num_classes=1000)    # ResNet-152

# CIFAR 专用版本
LNNResNet18_CIFAR(num_classes=10)  # 适配 32×32 输入
LNNResNet50_CIFAR(num_classes=10)  # 适配 32×32 输入
```

### 进化日志完整性

v3.0 修复了进化日志不完整的问题，现在可以看到所有类型的进化操作：

```
[UnifiedLifeConv2d] 连接剪枝: -103 连接, 剩余 1625     ← 连接级剪枝 ✅
[UnifiedLifeConv2d] 连接生长: +26 连接, 总计 1651      ← 连接级生长 ✅
[UnifiedLifeConv2d] 主动 Filter 剪枝: 64 -> 58 (-6)   ← 神经元级剪枝 ✅
[UnifiedLifeConv2d] Filter 生长 (Mitosis): 58 -> 61  ← 神经元级生长 ✅
[UnifiedLifeBN2d] 同步剪枝: 64 -> 61 (-3)            ← BN 同步 ✅
[UnifiedLifeConv2d] 输入通道级联同步: in_channels=61  ← 级联同步 ✅
```

### 验证结果

```
test/test_lnn_resnet.py
├── TestUnifiedLifeBatchNorm2d (3 tests)  ✅
├── TestUnifiedLifeAdapter (3 tests)      ✅
├── TestLNNBottleneck (4 tests)           ✅
├── TestLNNBasicBlock (3 tests)           ✅
├── TestLNNResNet (7 tests)               ✅
├── TestGradientFlow (2 tests)            ✅
└── TestEvolutionStability (1 test)       ✅

总计: 23 tests passed in 446.242s ✅
```

### 关键修复

1. **级联同步修复**：`LNNBottleneck.evolve()` 中的内部维度级联逻辑修正
   - 新增 `conv2.prune_in_channels()` 同步
   - 新增 `bn2.sync_prune()` 同步
   
2. **进化日志补全**：
   - `UnifiedLifeConv2d._prune_connections_by_mask()` 添加剪枝日志
   - `UnifiedLifeLinear._prune_connections_by_mask()` 添加剪枝日志

### 文档更新

1. **`docs/README.md`**：版本升级至 v3.0.0，添加 ResNet 实现说明
2. **`docs/LNN_文档更新日志.md`**：添加 v3.0 更新日志（本条目）
3. **`docs/LNN_扩展任务规划书.md`**：更新任务完成状态

### 影响范围

- 新增 8 个核心代码文件
- 新增 1 个测试文件
- 新增 1 个实验脚本
- 更新 3 个文档文件

---

## 2025-12-22 - v2.8.1 余弦退火调度器强制规范 ⚠️ 重要规范

### 概述

本次更新**强制规定所有进化必须使用余弦退火调度器**，禁止使用固定剪枝率。

### 背景：固定剪枝率的问题

**实验发现**：使用固定 15% 剪枝率训练 30 个 epoch：
- 最佳准确率：73.18%
- 最终准确率：**47.33%**（崩溃式下降！）
- 最终稀疏度：76.4%

**问题根因**：固定剪枝率在训练后期继续激进剪枝，导致模型容量不足。

### 解决方案：余弦退火调度器

**使用余弦退火**（15 个 epoch）：
- 最佳准确率：69.16%
- 最终准确率：**69.02%**（稳定保持！）
- 最终稀疏度：17.4%

### 新增规范

在以下文档中添加了**强制性规范**：

1. **`docs/README.md`**：添加「进化调度规范」章节
2. **`docs/LNN_扩展任务规划书.md`**：添加完整的余弦退火使用规范

### 验收检查清单（所有训练脚本必须满足）

- [ ] 使用 `AdaptiveEvolutionScheduler` 或等效调度器
- [ ] 剪枝率随 epoch 变化（不是固定值）
- [ ] 探索期、收敛期、精调期三阶段明显
- [ ] 设置了稀疏度上限保护
- [ ] 日志输出当前阶段和动态剪枝率

### 代码更新

**`experiments/train_unified_evolution.py`**：
- 集成 `AdaptiveEvolutionScheduler`
- 添加 `--no-cosine` 参数（默认启用余弦退火）
- 添加 `--max-sparsity` 参数（稀疏度上限保护）

---

## 2025-12-21 - v2.8 统一进化层（LNN 完整形态）⭐ 重要更新

### 概述

这是 LNN 技术的**里程碑更新**！实现了「统一进化层」，解决了神经元级进化和连接级进化**只能分开使用**的局限性。

**核心问题**：之前 `LifeXxx`（神经元级）和 `SparseLifeXxx`（连接级）是分离的层类型，无法在同一层上同时进行两种粒度的进化。

**解决方案**：创建 `UnifiedLifeXxx` 系列层，在同一层上同时支持：
- 主动神经元级剪枝（Fisher 信息）
- 主动连接级剪枝（Taylor 近似）
- 被动神经元死亡检测
- 神经元级生长（Mitosis）
- 连接级生长

### 新增文件

| 文件 | 功能 |
|------|------|
| `src/core/unified_life_linear.py` | 统一进化全连接层 |
| `src/core/unified_life_conv.py` | 统一进化卷积层 |
| `test/test_unified_evolution.py` | 统一进化层测试套件（12 个测试全部通过） |

### 新增功能

#### 1. `UnifiedLifeLinear` - 统一进化全连接层
```python
class UnifiedLifeLinear(nn.Module):
    # 同一层同时支持：
    def prune_neurons(self, optimizer, prune_ratio)    # 主动神经元级剪枝
    def prune_connections(self, optimizer, prune_ratio) # 主动连接级剪枝
    def prune_dead_neurons(self, optimizer)             # 被动神经元死亡
    def grow_neurons(self, optimizer, n_new, strategy)  # 神经元级生长 (Mitosis)
    def grow_connections(self, optimizer, n_new)        # 连接级生长
    
    # 统一进化接口
    def evolve(self, optimizer, 
               neuron_prune_ratio, connection_prune_ratio,
               neuron_grow_ratio, connection_grow_ratio)
```

#### 2. `UnifiedLifeConv2d` - 统一进化卷积层
- 类似 `UnifiedLifeLinear`，但针对 2D 卷积
- 支持 Filter 级（神经元级）+ 连接级进化

#### 3. 技术演进路线规范

在 `LNN_扩展任务规划书.md` 中添加了重要的演进原则：

```
阶段 1: 分离验证阶段 → LifeXxx / SparseLifeXxx 独立验证 ✅
阶段 2: 协同验证阶段 → 混合模型测试 ⚠️ 过渡阶段
阶段 3: 统一融合阶段 → UnifiedLifeXxx ★ 最终目标
```

**关键原则**：
- 验证阶段可以分开验证神经元级和连接级
- **技术验证通过后，必须进行统一融合**
- 每个层类型最终都必须有 `UnifiedLifeXxx` 版本

### 验证结果

```
============================================================
测试核心问题：神经元级 + 连接级能否在同一层协同工作？
============================================================

--- Epoch 1 ---
Before: neurons=64, connections=8192, sparsity=0.0%
After: neurons=61, connections=6766, sparsity=13.3%
  - Pruned connections: 1638       # 连接级剪枝
  - Pruned neurons (active): 6     # 神经元级剪枝
  - Grown connections: 491         # 连接级生长
  - Grown neurons: 3               # 神经元级生长 (Mitosis)

--- Epoch 3 ---
Before: neurons=58, connections=5515, sparsity=25.7%
After: neurons=55, connections=4488, sparsity=36.3%

============================================================
结论：神经元级和连接级进化可以在同一层协同工作！
============================================================
[PASS] All 12 tests passed
```

### 文档更新

1. **`LNN_扩展任务规划书.md`**：
   - 添加「⚠️ 重要：技术演进路线原则」章节
   - 更新 Phase 规划，每个 Phase 最后一步为统一融合
   - 添加演进路线检查清单
   - 添加演进路线风险与对策

2. **`README.md`**：
   - 添加「⚠️ 重要：技术演进路线原则」说明
   - 更新版本号至 v2.8
   - 添加 v2.8 新增内容说明

### 设计决策

| 决策 | 选择 | 理由 |
|------|------|------|
| 统一层存储格式 | COO 稀疏 | 保持与连接级剪枝兼容，同时支持神经元概念 |
| 进化执行顺序 | 连接剪枝 → 被动神经元死亡 → 主动神经元剪枝 → 连接生长 → 神经元生长 | 细粒度优先，逐步扩大 |
| 神经元重要性 | Fisher 信息聚合 | 与现有 `LifeXxx` 层一致 |
| 连接重要性 | Taylor 一阶近似 | 与现有 `SparseLifeXxx` 层一致 |

### 影响范围

- 新增 2 个核心模块文件
- 新增 1 个测试文件
- 更新 `__init__.py` 导出
- 更新 2 个文档文件

---

## 2025-12-21 - v2.7 混合粒度进化

### 概述

实现神经元级进化与连接级进化的**协同工作**，支持在同一模型中混合使用两种进化粒度。

### 新增功能

#### 1. 混合进化支持
- **`EvolutionaryOptimizerWrapper.evolve_all()`** 统一进化接口
  - 同时处理神经元级剪枝/生长和连接级剪枝/生长
  - 自动识别 `LifeXxx` 和 `SparseLifeXxx` 层
  - 支持独立配置两种粒度的进化比例

#### 2. 连接级进化扩展组件
- **`SparseLifeBatchNorm2d`** - 配合 `SparseLifeConv2d` 的动态 BN
- **`SparseLifeAdapter`** - 连接级稀疏残差适配器
- **`SparseLifeResNetBlock`** - 完整的稀疏 ResNet Block 示例

#### 3. 混合进化训练脚本
- **`experiments/train_hybrid_evolution.py`**
  - 演示神经元级 + 连接级协同工作
  - 包含完整的日志输出（神经元变化、连接变化、稀疏度）
  - 支持 CIFAR-10 数据集

### 验证结果

```
🧬 神经元级进化结果:
  - 剪枝神经元: 28
  - 生长神经元: 12
  - conv1: 32 -> 33 (+1)
  - conv2: 64 -> 67 (+3)
  - fc2: 128 -> 105 (-23)

🔗 连接级进化结果:
  - 剪枝连接: 150732
  - 生长连接: 8847
  - 死亡神经元 (因连接剪枝): 52
  - sparse_conv1: 稀疏度 0.0% -> 16.0%
  - sparse_fc1: 稀疏度 0.0% -> 20.3%
```

---

## 2025-12-21 - v2.6 扩展工具包

### 概述

为连接级物理剪枝添加完整的工程工具链，包括推理导出、高级生长策略、EDHI 扩展、检查点管理和 Conv-FC 级联管理。

### 新增文件

| 文件 | 功能 |
|------|------|
| `src/core/sparse_export.py` | 推理导出工具（CSR/Dense） |
| `src/core/growth_strategies.py` | 高级生长策略 |
| `src/core/connection_edhi.py` | 连接级 EDHI |
| `src/core/sparse_checkpoint.py` | 动态检查点管理 |
| `src/core/flatten_cascade.py` | Conv-FC 级联管理 |
| `test/test_new_features.py` | 新功能测试（16 个测试全部通过） |

### 新增功能详情

#### 1. 推理导出工具 (`sparse_export.py`)
- `SparseModelExporter`: 导出训练好的稀疏模型
- `CSRSparseLinear`: CSR 格式推理层
- 支持格式: COO, CSR, Dense, 元数据

#### 2. 高级生长策略 (`growth_strategies.py`)
- `GradientProjectionStrategy`: 基于梯度投影选择候选连接
- `ActivationCorrelationStrategy`: 基于激活相关性选择
- `HybridGrowthStrategy`: 混合策略（可配置比例）

#### 3. 连接级 EDHI (`connection_edhi.py`)
- `ConnectionEDHI`: 计算连接的有效分化健康指数
- `ConnectionEDHITracker`: 追踪新生连接的健康状态
- 支持 warmup 保护期

#### 4. 检查点管理 (`sparse_checkpoint.py`)
- `SparseCheckpointManager`: 保存/加载动态结构模型
- 支持保存稀疏层元数据（indices, values, dimensions）
- 支持正确重建模型结构

#### 5. Conv-FC 级联管理 (`flatten_cascade.py`)
- `ConvFCCascadeManager`: 管理 Conv -> Flatten -> FC 级联
- `AutoCascadeWrapper`: 自动检测和管理级联关系
- 自动推断空间尺寸，正确映射索引

### 新增文档

- **`docs/LNN_扩展任务规划书.md`** - 后续扩展工作路线图

---

## 2025-12-02 - v2.4 重大更新

### 概述

基于与大师级 AI 架构师的深度技术讨论，项目文档体系从 v2.3 升级至 v2.4，引入三大核心高级机制：
1. **神经元分化验证体系** - 解决有丝分裂后的功能冗余问题
2. **拓扑健康度监控系统** - 多维度评估网络结构的优化状态  
3. **自适应进化衰减策略** - 数据驱动的手术频率与强度调控

---

## 新增文档

### 1. LNN_高级优化策略_v2.4.md ⭐ **核心新文档**

**路径：** `docs/LNN_高级优化策略_v2.4.md`

**内容结构：**
- **第 1 章：神经元分化验证体系**
  - 多层次度量：余弦相似度（几何）、CKA（功能）、梯度分化度
  - 分化健康指数（DHI）综合评估
  - 失败分化的延迟清理策略（策略B）
  - 改进的有丝分裂初始化（正交噪声注入）

- **第 2 章：拓扑健康度监控体系**
  - Fisher 信息熵（神经元级 + 层级）
  - 梯度流强度监控（检测梯度消失）
  - 层间耦合强度（RCC - 可选研究模块）
  - 多时间尺度 Fisher 聚合（双时间尺度 + 方差稳定性）
  - 拓扑健康分数（THS）综合度量
  - **关键理论洞察：** Fisher 信息的局限性讨论

- **第 3 章：自适应进化衰减机制**
  - 三阶段进化策略（探索期、收敛期、精调期）
  - 余弦退火 vs 指数衰减的数学对比
  - 熵门控维护策略（精调期）
  - Checkpoint 回溯机制（事后最优模型选择）
  - 超参数敏感性分析与调参指南

- **第 4 章：实现优先级与模块化设计**
  - Phase 1-4 开发阶段划分
  - 代码架构建议（新增 monitoring/、schedulers/ 模块）
  - 集成到现有训练循环的示例代码

- **第 5 章：开放性问题与未来研究方向**
  - 神经元重要性的最优度量标准（理论未解之谜）
  - 拓扑熵与泛化能力的因果关系
  - 动态拓扑搜索的收敛性保证
  - 大规模模型的可扩展性挑战
  - 潜在学术论文方向（ICLR/NeurIPS/MLSys）

**文档定位：** 研究与开发阶段（R&D），包含大量未经实验验证的理论推测，需以实验数据为最终判断标准。

---

## 更新的文档

### 2. LNN_核心算法实现规范.md

**更新版本：** v2.3 → v2.4

**主要更改：**

#### 2.1 算法一：Fisher 重要性评估
- **新增 § 2.1.1：多时间尺度 Fisher 聚合**
  - 双时间尺度方案（短期 β=0.9，长期 β=0.999）
  - 双重门控剪枝逻辑
  - Fisher 方差作为稳定性指标
  - 剪枝优先级评分公式

#### 2.4 算法四：神经元有丝分裂
- **v2.4 改进：正交噪声注入**
  - 自适应噪声尺度（相对于权重标准差的 5%）
  - 正交投影算法（确保噪声垂直于母神经元权重）
  - 数学保证：输出功能严格不变
  - 几何直觉：沿垂直方向探索新特征
  - 新增第 6 步：分化追踪（注册到 MitosisTracker）

#### 5. 超参数规范
- **重组结构：**
  - § 5.1：基础超参数（v2.3 Stable）
  - § 5.2：高级超参数（v2.4 扩展）
  
- **新增 9 个高级超参数：**
  - `fisher_beta_short` / `fisher_beta_long`（多时间尺度）
  - `orth_noise_scale`（正交噪声）
  - `dhi_threshold_fail` / `dhi_threshold_success`（分化验证）
  - `entropy_gate_threshold`（熵门控）
  - `checkpoint_interval`（Checkpoint 策略）
  - `explore_phase_ratio` / `finetune_phase_ratio`（三阶段衰减）

**文档状态：** Released → Updated

---

### 3. LNN_架构重构白皮书.md

**更新版本：** v2.3 → v2.4

**主要更改：**

#### 1.2 评估指标的数学修正
- **新增：v2.4 理论扩展**
  - 多时间尺度 Fisher 聚合的理论动机
  - Fisher 信息的理论局限性认识
  - 学术争议：Fisher 是否为最优度量标准
  - 开放性问题：统一理论框架的缺失

#### 1.3 优化轨迹的连续性
- **新增：v2.4 扩展**
  - 自适应衰减机制（理论类比学习率衰减）
  - 三阶段策略详细说明
  - Checkpoint 策略（非破坏性回溯）

#### 新增 § 1.4：拓扑健康度理论
- **拓扑熵定义：**
  - 数学公式（基于 Fisher 分数的信息熵）
  - 物理意义（冗余度 vs 优化度）
  - 预期演化轨迹
  
- **拓扑健康分数（THS）：**
  - 综合度量公式（神经元熵 + 层级熵 + 梯度流）
  - 权重建议（$w_1=0.5, w_2=0.3, w_3=0.2$）
  
- **开放性理论问题：**
  - 因果关系未明
  - 收敛性保证缺失
  - 最优熵值假说

#### 5. 预期成果与验证标准
- **重组结构：**
  - § 5.1：基础验证（v2.3）
  - § 5.2：高级验证（v2.4 扩展）
  - § 5.3：对照实验设计
  
- **新增 5 项高级验证指标：**
  - 神经元分化验证（CKA 演化曲线）
  - 拓扑熵演化轨迹（预期模式识别）
  - 自适应衰减有效性（对比实验）
  - Checkpoint 最优模型选择
  - 层间耦合分析（RCC vs Fisher）
  
- **新增：对照实验设计**
  - 必须实现的 3 类基线（静态小/大网络、传统剪枝）
  - 核心验证假设
  - 学术诚实性声明（负面结果报告要求）

---

## 关键设计决策记录

### 决策 1：神经元分化失败处理策略

**问题：** 如果有丝分裂后的两个子神经元功能高度相似（分化失败），应如何处理？

**候选方案：**
- 策略 A：强制杀死其中一个
- **策略 B：延迟清理（Lazy Cleanup）** ✅ **已选定**
- 策略 C：重新分裂

**决策依据：**
- 避免频繁结构干预，保持优化稳定性
- 让训练过程自然淘汰
- 在下次全局剪枝时对失败分化对施加 Fisher 分数惩罚（×0.5）

---

### 决策 2：Fisher 信息的理论局限性

**问题：** 如果 RCC（表示变化相关性）显示某层重要性极低，但 Fisher 分数不低，这意味着什么？

**理论洞察：**
- Fisher 信息反映"参数对当前批次 Loss 的瞬时敏感度"
- 但不能反映"该层对全局优化轨迹的长期贡献"
- 这暗示 Fisher 可能不是最优的剪枝标准

**当前立场：**
- 承认理论不确定性
- 在文档中明确标注为"学术争议"和"开放性问题"
- 建议未来研究探索多维度重要性度量的加权融合

---

### 决策 3：训练后期的处理策略

**问题：** 如果 Loss 进入极平坦区域（Hessian 特征值接近 0），是否应该触发最后一轮激进剪枝？

**用户选择：** ❌ **拒绝激进剪枝+冻结**

**理由：**
- 破坏性操作，无法撤销
- 可能误杀重要神经元

**替代方案：** ✅ **Checkpoint 回溯机制**
- 每 N 个 epoch 保存模型
- 事后基于多目标评分选择最优 checkpoint
- 非破坏性，保留所有历史状态

---

### 决策 4：衰减策略的数学曲线选择

**问题：** 剪枝率/生长率应该如何衰减？

**候选方案对比：**
- 指数衰减：初期过快，后期过早归零
- 线性衰减：缺乏平滑性
- **余弦退火：** ✅ **已选定**
- 阶段性衰减：突变风险

**选择依据：**
- 平滑过渡，后期保持非零
- 数学性质优良（边界处导数为 0）
- 最小值可控（设置 $r_{\min}=0.05$）

**完整策略：** 三阶段（探索期固定 → 收敛期余弦退火 → 精调期熵门控）

---

## 技术债务与待实现功能

### Phase 1：基础监控（优先级：高）
- [ ] Fisher 信息熵计算（神经元级 + 层级）
- [ ] 梯度流强度监控
- [ ] 训练日志扩展（CSV + TensorBoard）
- [ ] Entropy-Loss-Accuracy 三联图

**预期时间：** 2-3 天  
**风险：** 低

---

### Phase 2：自适应衰减（优先级：中）
- [ ] `AdaptiveEvolutionScheduler` 类实现
- [ ] Checkpoint 机制
- [ ] 事后最优模型选择
- [ ] 消融实验：固定 vs 自适应

**预期时间：** 3-5 天  
**风险：** 中

---

### Phase 3：分化验证（优先级：中-高）
- [ ] `MitosisTracker` 类实现
- [ ] CKA 计算（激活值缓存）
- [ ] DHI 综合评分
- [ ] 失败分化的优先剪枝逻辑
- [ ] 改进有丝分裂（正交噪声）

**预期时间：** 5-7 天  
**风险：** 高（显存压力）

---

### Phase 4：层间耦合分析（优先级：低，研究性）
- [ ] RCC 扰动分析实现
- [ ] Fisher vs RCC 相关性研究
- [ ] 学术论文数据收集

**预期时间：** 未定  
**风险：** 极高（理论不确定性）

---

## 超参数调参建议汇总

### 数据集依赖性强的参数

| 参数 | MNIST | CIFAR-10 | ImageNet（预估） |
|------|-------|----------|-----------------|
| `explore_phase_ratio` | 0.15-0.20 | 0.25-0.35 | 0.35-0.45 |
| `base_prune_rate` | 0.05-0.10 | 0.08-0.12 | 0.05-0.08 |
| `T_warmup` | 500 | 1000 | 2000 |

### 鲁棒性较强的参数

| 参数 | 推荐值 | 可调范围 | 影响 |
|------|--------|----------|------|
| `fisher_beta_short` | 0.9 | 0.85-0.95 | 短期敏感度 |
| `fisher_beta_long` | 0.999 | 0.995-0.9995 | 长期记忆 |
| `orth_noise_scale` | 0.05 | 0.01-0.10 | 分化强度 |
| `entropy_gate_threshold` | 1.2 | 1.1-1.3 | 精调期触发频率 |

---

## 理论贡献与学术价值

### 潜在发表方向

1. **ICLR/NeurIPS（理论+实证）**
   - 论文标题建议："Multi-Timescale Importance Estimation for Dynamic Neural Architecture Search"
   - 核心贡献：多时间尺度 Fisher 聚合的实证验证

2. **MLSys（系统+工程）**
   - 论文标题建议："LNN: A PyTorch Framework for Physical Dynamic Sparsity with Optimizer State Migration"
   - 核心贡献：物理级动态稀疏的工程实现

3. **JMLR（深度理论分析）**
   - 论文标题建议："Topology Entropy in Neural Networks: A Theoretical Framework for Structural Health Assessment"
   - 核心贡献：拓扑熵的理论分析与收敛性证明（如果能证明的话）

### 实证发现的价值

即使最终实验结果不支持"动态拓扑搜索优于静态网络"的核心假设，以下发现仍有学术价值：
- 神经元分化的定量分析（CKA 演化轨迹）
- Fisher 信息与 RCC 的相关性研究
- 拓扑熵作为结构健康度指标的可行性验证
- 多时间尺度重要性估计的有效性

**学术诚实性原则：** 诚实报告负面结果，分析理论缺陷，为未来研究提供参考。

---

## 版本控制建议

### Git 分支策略

```
main (v2.3 Stable)
  |
  |-- dev/v2.4-monitoring (Phase 1)
  |     |-- feat/fisher-entropy
  |     |-- feat/gradient-flow
  |
  |-- dev/v2.4-scheduler (Phase 2)
  |     |-- feat/adaptive-decay
  |     |-- feat/checkpoint
  |
  |-- dev/v2.4-mitosis (Phase 3)
        |-- feat/mitosis-tracker
        |-- feat/orthogonal-noise
```

### 实验命名规范

```
exp_<dataset>_<model>_<version>_<date>

例如：
- exp_cifar10_resnet18_v2.3_baseline_1202
- exp_cifar10_resnet18_v2.4_adaptive_decay_1215
- exp_mnist_vgg_v2.4_multiscale_fisher_1220
```

---

## 文档维护责任

**主要维护者：** [用户名]  
**审阅者：** 大师级 AI 架构师（AI Assistant）  
**更新频率：** 每个开发阶段完成后更新  
**下一次审查：** Phase 1 完成时（预计 2025-12-05）

---

## 附录：关键数学符号表

| 符号 | 含义 |
|------|------|
| $F_i$ | 第 $i$ 个神经元的 Fisher 分数 |
| $\mathcal{H}_{\text{FI}}$ | Fisher 信息熵 |
| $\text{THS}$ | 拓扑健康分数（Topology Health Score） |
| $\text{DHI}$ | 分化健康指数（Differentiation Health Index） |
| $\text{CKA}$ | 中心核对齐（Centered Kernel Alignment） |
| $\text{RCC}$ | 表示变化相关性（Representation Change Correlation） |
| $\text{GFS}$ | 梯度流强度（Gradient Flow Strength） |
| $\beta$ | EMA 衰减因子 |
| $r(t)$ | 剪枝率/生长率（随时间变化） |

---

**文档生成时间：** 2025-12-02  
**文档版本：** v2.4.0  
**状态：** Released for Internal Review


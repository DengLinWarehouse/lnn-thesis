# LNN (Living Neural Network) 肺炎CT影像识别 实验指南

## 概述

本项目将**动态物理稀疏性 (Dynamic Physical Sparsity)** 技术应用于肺炎CT影像识别任务。通过 **Fisher-guided Mitosis** 和 **自适应进化调度器**，实现ResNet在训练过程中的**结构自适应优化**，在保持诊断准确率的同时大幅压缩模型参数。

## 核心技术

### 1. 动态物理稀疏性

与传统的mask-based pruning不同，LNN采用**物理剪枝**：

- **物理删除神经元/Filter（结构化）**：当删除导致层的通道维度发生变化时，可真实减少参数量，并在导出为更小的稠密模型后带来推理端的算力/显存收益
- **物理生长神经元**：通过有丝分裂(Mitosis)增加网络容量
- **优化器状态迁移**：保持Adam/SGD动量连续性

> 重要澄清：连接级（Sparse/Unified）在本工程当前实现中通常仍会在 `forward()` 时重建稠密权重并调用稠密算子，因此训练阶段不必然带来显存/速度下降；其价值主要体现在“可追踪的稀疏结构演化 + 最终可压缩/可导出的模型结构”。

### 2. Fisher-guided Mitosis

基于Fisher信息量选择"活跃"神经元进行分裂：

```
Score_i ≈ (z_i × g_i)²
```

其中 `z_i` 是激活值，`g_i` 是梯度。分裂时使用**对称正交扰动**打破对称性：

```
W_child = W_parent + ε × N_ortho
W_parent' = W_parent - ε × N_ortho
```

### 3. 三阶段进化调度

| 阶段 | Epoch范围 | 策略 | 目的 |
|------|-----------|------|------|
| 探索期 | 0-20% | 高手术率 (1.2×基础) | 快速拓扑搜索 |
| 收敛期 | 20-60% | 余弦退火 | 结构稳定 |
| 精调期 | 60-100% | 熵门控 | 权重优化 |

## 文件结构

```
基于ResNet的肺炎CT影像识别/
├── src/
│   ├── train.py                   # ★ 统一训练入口（YAML配置）
│   ├── main.py                    # CLI入口（train/predict/compare/visualize）
│   │
│   ├── configs/                   # ★ YAML配置系统
│   │   ├── __init__.py
│   │   ├── config_loader.py       # 配置加载器（支持继承）
│   │   ├── config_validator.py    # 配置验证器
│   │   ├── config_utils.py        # 配置工具函数
│   │   ├── _base_/                # 基础配置（可继承）
│   │   │   ├── default.yaml       # 全局默认配置
│   │   │   ├── model/             # 模型配置
│   │   │   └── evolution/         # 进化策略配置
│   │   ├── hpo/                   # AutoHPO 搜索空间配置
│   │   │   ├── unified_search_space.yaml
│   │   │   ├── connection_search_space.yaml
│   │   │   └── neuron_search_space.yaml
│   │   └── experiments/           # 实验配置
│   │       ├── unified_baseline.yaml
│   │       └── unified_budget_targeted.yaml
│   │
│   ├── data/                      # 数据处理模块
│   │   ├── __init__.py
│   │   └── data_loader.py         # 数据加载与预处理
│   │
│   ├── models/                    # 模型定义模块
│   │   ├── __init__.py
│   │   ├── resnet.py              # 基础ResNet
│   │   └── lnn/                   # LNN子模块（模块化架构）
│   │       ├── __init__.py        # 统一导出接口
│   │       │
│   │       ├── core/              # ★ 核心原子层
│   │       │   ├── life_conv.py           # LifeConv2d (神经元级)
│   │       │   ├── life_linear.py         # LifeLinear (神经元级)
│   │       │   ├── sparse_life_conv.py    # SparseLifeConv2d (连接级)
│   │       │   ├── unified_life_conv.py   # UnifiedLifeConv2d (统一)
│   │       │   └── ...
│   │       │
│   │       ├── blocks/            # ★ 残差块
│   │       │   ├── life_bottleneck.py
│   │       │   ├── sparse_life_bottleneck.py
│   │       │   └── unified_life_bottleneck.py
│   │       │
│   │       ├── networks/          # ★ 完整网络
│   │       │   ├── life_resnet.py          # FilterResNet50（实现类 `LifeResNet50`）
│   │       │   ├── sparse_life_resnet.py   # SparseLifeResNet50
│   │       │   └── unified_life_resnet.py  # UnifiedLifeResNet50
│   │       │
│   │       ├── training/          # 训练工具
│   │       ├── visualization/     # 可视化工具
│   │       └── evolution.py       # 进化优化器+调度器
│   │
│   ├── training/                  # 训练模块
│   │   ├── base_trainer.py        # 基础训练器
│   │   └── lnn_trainer.py         # LNN训练器
│   │
│   ├── tools/                     # ★ 分析工具
│   │   ├── analyze_experiments.py # 实验分析 v3.0（7 种分析命令）
│   │   └── auto_hpo.py           # ★ 自动超参数优化
│   │
│   └── utils/                     # 工具模块
│       ├── visualization.py       # 可视化工具
│       ├── metrics.py             # 评估指标
│       ├── experiment_logger.py   # 实验日志
│       └── early_stopping.py      # 早停机制
│
├── scripts/                       # 脚本目录
│   ├── train_lnn.py               # CLI训练脚本
│   └── test_lnn.py                # 模块测试脚本
│
├── data/
│   └── input_data/                # 肺炎影像数据集
│
├── experiments/                   # 实验结果目录
│
├── docs/                          # 文档目录
│
├── requirements.txt               # Python依赖清单
├── LNN_实验指南.md                 # 本文档
├── LNN_调优手册.md                 # 详细调优指南
└── LNN_命令运行手册.md             # 命令参考
```

## 快速开始

### 环境要求

```
Python >= 3.8
PyTorch >= 1.10
torchvision
numpy
matplotlib
tqdm
Pillow
PyYAML
optuna          # AutoHPO 自动超参数优化
```

### 1. 准备数据

确保数据已解压到 `data/input_data/` 目录，包含三个子文件夹：
- `NORMAL/` - 正常肺部影像（PNG/JPG 等）
- `Viral_Pneumonia/` - 病毒性肺炎影像
- `COVID/` - COVID-19 肺炎影像

> 注：本工程按 `torchvision.datasets.ImageFolder` 读取数据，实际影像模态（CT 切片 / X-ray 等）以你放入 `data/input_data/` 的数据集为准；论文中必须记录 `class_to_idx` 以保证可复现解释。

### 2. 训练模型

```bash
cd src

# 训练LNN (默认)
python main.py train --mode lnn

# 训练基础ResNet (对照组)
python main.py train --mode base
```

训练过程会显示：
- 实时Loss和Accuracy
- 手术事件（剪枝/生长）
- 当前参数量和压缩比
- 进化阶段（探索/收敛/精调）

### 3. 预测

```bash
cd src

# 使用测试样本预测
python main.py predict

# 预测单张图片
python main.py predict --image path/to/image.png

# 批量预测文件夹
python main.py predict --batch path/to/folder

# 指定模型文件
python main.py predict --model path/to/model.pth --image path/to/image.png
```

## 配置调优

### 网络深度选择

在 `configs/lnn_config.py` 中修改：

```python
MODEL_CONFIG = {
    'depth': 50,  # 可选: 18, 34, 50
    ...
}
```

**建议**：
- 小数据集 (<5000) → ResNet-18
- 中等数据集 (5000-50000) → ResNet-34
- 大数据集 (>50000) → ResNet-50

### 进化参数调优

```python
EVOLUTION_CONFIG = {
    'base_prune_rate': 0.08,   # 降低 → 更保守的剪枝
    'base_grow_rate': 0.05,    # 降低 → 更少的生长
    'surgery_interval': 50,    # 增加 → 更少的手术次数
    'max_neurons': 512,        # 增加 → 允许更大的网络
    'min_neurons': 8,          # 增加 → 更安全的下界
}
```

### 三阶段比例调整

医学任务推荐更长的精调期：

```python
'explore_phase_ratio': 0.2,    # 探索期占比
'finetune_phase_ratio': 0.6,   # 精调期开始点
```

## 实验对比

### 对照实验设计

| 实验 | 描述 | 命令 |
|------|------|------|
| Baseline | 原始ResNet-50 | `python main.py train --mode base` |
| LNN-18 | FilterResNet-18 | 修改depth=18后 `python main.py train --mode lnn` |
| LNN-50 | FilterResNet-50 | `python main.py train --mode lnn` |

### 评估指标

1. **准确率 (Accuracy)**: 分类正确率
2. **参数量 (Parameters)**: 最终模型参数数
3. **压缩比 (Compression)**: 初始参数/最终参数
4. **推理速度 (Inference Time)**: 单张图片处理时间

### 预期结果

基于DynamicPhysicalSparsity项目在CIFAR-10上的实验结果，预期：

| 指标 | Baseline | LNN |
|------|----------|-----|
| 准确率 | ~92% | ~88-90% |
| 参数量 | 11.5M | ~5-6M |
| 压缩比 | 1× | ~2× |

## 常见问题

### Q1: 训练时显存溢出

**解决方案**：
1. 减小 `batch_size` (建议: 16-32)
2. 使用 ResNet-18 代替 ResNet-50
3. 增大 `empty_cache_freq`

### Q2: 准确率下降明显

**解决方案**：
1. 减小 `base_prune_rate` (如 0.05)
2. 增加 `min_neurons` (如 16)
3. 延长预热期 `warmup_epochs` (如 3-5)

### Q3: 手术后梯度爆炸

**解决方案**：
1. 减小学习率 `lr` (如 5e-5)
2. 使用梯度裁剪
3. 检查进化日志中的熵值变化

### Q4: 模型加载失败

由于LNN会动态改变网络结构，保存的checkpoint可能与初始模型不匹配。

**解决方案**：
- 预测器会自动处理部分加载
- 或保存完整的模型结构而非仅权重

## 早停机制

本项目已集成早停机制 (Early Stopping)，可自动在验证准确率不再提升时停止训练。

### 配置

在 `configs/lnn_config.py` 中配置：

```python
TRAINING_CONFIG = {
    # ...
    'early_stopping': {
        'enabled': True,   # 启用早停
        'patience': 8,     # 允许8个epoch无改善
        'min_delta': 0.001,# 最小改善量
    },
}
```

在 `configs/base_config.py` 中配置：

```python
EARLY_STOPPING = {
    'enabled': True,   # 启用早停
    'patience': 5,     # 允许5个epoch无改善
    'min_delta': 0.1,  # 最小改善量（准确率%）
}
```

### 工作原理

1. **Base训练**：每个epoch后检查验证准确率，连续N个epoch无改善则停止
2. **LNN训练**：仅在**精调期 (finetuning)** 检查早停，保护探索期和收敛期的拓扑搜索

### 禁用早停

设置 `enabled: False` 或 `patience: 0` 即可禁用早停

## 数据收集与对比分析

本项目内置完整的实验数据收集系统，支持论文所需的全部对比数据。

### 自动收集的数据

训练过程中会自动记录以下数据：

| 数据类型 | 文件 | 说明 |
|---------|------|------|
| 训练日志 | `training_log.csv` | Loss/Acc/Params/时间/阶段/Fisher熵 |
| 手术日志 | `surgery_log.csv` | 每次剪枝/生长的详细记录 |
| 层级演化 | `layer_evolution.csv` | 每层神经元数量变化 |
| 实验报告 | `final_report.json` | 完整实验摘要 |

### 运行完整对比实验

一键运行 Base vs LNN 对比实验：

```bash
cd src

# 同时训练Base和LNN，并自动生成对比报告
python main.py train --mode both
```

### 手动生成对比报告

```bash
# 如果已有两个实验的报告
python main.py compare \
    --base experiments/Base_ResNet_xxx/final_report.json \
    --lnn experiments/LNN_ResNet_xxx/final_report.json \
    --output ./comparison_reports
```

### 生成可视化图表

```bash
# 生成完整的对比可视化图表
python main.py visualize \
    --base experiments/Base_ResNet_xxx/ \
    --lnn experiments/LNN_ResNet_xxx/ \
    --output ./visualizations
```

生成的图表包括：
- `accuracy_comparison.png` - 准确率曲线对比
- `loss_comparison.png` - 损失曲线对比
- `parameter_evolution.png` - 参数量演化与压缩比
- `lnn_evolution_details.png` - LNN进化详情 (Fisher熵、手术事件)
- `layer_evolution_heatmap.png` - 层级神经元变化热力图
- `comparison_dashboard.png` - **综合对比仪表板**

### 生成的对比报告内容

| 指标 | Base ResNet | LNN | 差异 |
|------|-------------|-----|------|
| 测试准确率 | XX.XX% | XX.XX% | ±X.XX% |
| 参数量 | X,XXX,XXX | X,XXX,XXX | XX% reduction |
| 压缩比 | 1.00x | X.XXx | +X.XXx |
| 训练时间 | XXXs | XXXs | ±XXs |

### 数据分析示例

**推荐方式：使用内置分析工具（v3.0）**

```bash
# 第一步：增量汇总（自动跳过已处理目录、清洗脏数据）
python src/tools/analyze_experiments.py ingest

# 全量分析（一键生成所有图表和 JSON）
# 自动扫描 ./experiments、./experiments_archive，以及 服务器训练实验数据/** 下的实验
python src/tools/analyze_experiments.py full -o ./analysis_output

# 单独对比（若实验目录重名，建议直接粘贴完整路径）
python src/tools/analyze_experiments.py compare LNN_xxx Base_xxx -o ./analysis_output

# 单实验训练曲线（6 子图）
python src/tools/analyze_experiments.py curves LNN_xxx -o ./analysis_output

# 混淆矩阵
python src/tools/analyze_experiments.py confusion LNN_xxx -o ./analysis_output

# 若需禁用服务器目录自动扫描，可加 --no-auto-server-roots
```

**手动代码方式（使用 training_history.json）**：

```python
import json
import matplotlib.pyplot as plt

with open('experiments/LNN_xxx/training_history.json') as f:
    lnn = json.load(f)['history']
with open('experiments/Base_xxx/training_history.json') as f:
    base = json.load(f)['history']

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.plot([r['epoch'] for r in lnn], [r['val_acc'] for r in lnn], label='LNN')
plt.plot([r['epoch'] for r in base], [r['val_acc'] for r in base], label='Base')
plt.xlabel('Epoch')
plt.ylabel('Validation Accuracy (%)')
plt.legend()
plt.title('Accuracy Comparison')

plt.subplot(1, 2, 2)
plt.plot([r['epoch'] for r in lnn], [r['connection_sparsity'] for r in lnn], label='LNN Sparsity')
plt.xlabel('Epoch')
plt.ylabel('Connection Sparsity')
plt.legend()
plt.title('Sparsity Evolution')

plt.tight_layout()
plt.savefig('comparison_figure.png', dpi=300)
```

## 自动超参数优化 (AutoHPO)

项目内置了基于 Optuna 贝叶斯优化的自动超参数搜索工具。只需定义搜索空间和实验次数，系统自动运行多次训练、分析结果、推荐最优参数。

### 快速使用

```bash
# 安装依赖
pip install optuna

# 快速测试（3 次 trial，每次 5 epoch）
python -m tools.auto_hpo \
    --search-space configs/hpo/unified_search_space.yaml \
    --n-trials 3 --epochs-per-trial 5

# 正式运行统一进化 HPO（30 次 trial）
python -m tools.auto_hpo \
    --search-space configs/hpo/unified_search_space.yaml \
    --n-trials 30

# 三种策略串行排队（单卡无人值守）
python -m tools.auto_hpo --search-space configs/hpo/neuron_search_space.yaml --n-trials 20 && \
python -m tools.auto_hpo --search-space configs/hpo/connection_search_space.yaml --n-trials 20 && \
python -m tools.auto_hpo --search-space configs/hpo/unified_search_space.yaml --n-trials 30
```

### 输出文件

运行完成后在 `experiments/hpo_*/` 目录下自动生成：
- `hpo_report.md` — 全部 trial 排名报告
- `best_params.yaml` — 最优参数配置
- `study.db` — Optuna 数据库（支持断点续跑）

### 详细文档

完整方案设计见 `docs/AutoHPO_自动超参数优化方案.md`。

## 进阶实验

### 消融实验

1. **只剪枝不生长**：设置 `base_grow_rate = 0`
2. **只生长不剪枝**：设置 `base_prune_rate = 0`
3. **固定手术率**：禁用自适应调度，使用固定rate

### 可视化分析

使用训练日志进行分析：

```python
import pandas as pd
import matplotlib.pyplot as plt

# 读取训练日志
log = pd.read_csv('experiments/LNN_xxx/training_log.csv')

# 多维度可视化
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Loss曲线
axes[0, 0].plot(log['Epoch'], log['TrainLoss'], label='Train')
axes[0, 0].plot(log['Epoch'], log['TestLoss'], label='Test')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].legend()
axes[0, 0].set_title('Loss Curve')

# Accuracy曲线
axes[0, 1].plot(log['Epoch'], log['TrainAcc'], label='Train')
axes[0, 1].plot(log['Epoch'], log['TestAcc'], label='Test')
axes[0, 1].set_xlabel('Epoch')
axes[0, 1].set_ylabel('Accuracy (%)')
axes[0, 1].legend()
axes[0, 1].set_title('Accuracy Curve')

# 参数量演化
axes[1, 0].plot(log['Epoch'], log['Params']/1e6, color='green')
axes[1, 0].set_xlabel('Epoch')
axes[1, 0].set_ylabel('Parameters (M)')
axes[1, 0].set_title('Parameter Evolution')

# Fisher熵
if 'FisherEntropy' in log.columns:
    axes[1, 1].plot(log['Epoch'], log['FisherEntropy'], color='purple')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Fisher Entropy')
    axes[1, 1].set_title('Fisher Entropy Evolution')

plt.tight_layout()
plt.savefig('lnn_analysis.png', dpi=300)
```

## 模块化使用

除了命令行入口，也可以在代码中直接导入使用：

```python
# 导入三种进化策略的模型
from models.lnn import (
    # 神经元级进化 (Filter级物理删除/生长)
    LifeResNet50,
    
    # 连接级进化 (权重级稀疏化)
    SparseLifeResNet50,
    
    # 统一融合进化 (同时支持神经元级+连接级)
    UnifiedLifeResNet50,
)

# 导入数据
from data import get_loaders

# 导入训练器
from training import LNNTrainer

# 导入预测器
from inference import Predictor

# 导入工具
from utils import plot_training_curves, compute_metrics

# 术语说明: FilterResNet-50 在代码中对应的实现类名为 `LifeResNet50`，
# 下文若提到 FilterResNet-50，均与 `LifeResNet50` 完全等价。

# ========== 使用示例 ==========

# 方式1: 神经元级进化 (FilterResNet-50, 推荐用于硬件部署)
model = LifeResNet50(num_classes=3)
stats = model.evolve(optimizer, prune_ratio=0.1, grow_ratio=0.05)

# 方式2: 连接级进化 (追求极致稀疏度)
model = SparseLifeResNet50(num_classes=3)
stats = model.evolve(optimizer, prune_ratio=0.1, grow_ratio=0.05)

# 方式3: 统一融合进化 (论文推荐，最佳效果)
model = UnifiedLifeResNet50(num_classes=3)
stats = model.evolve(
    optimizer,
    connection_prune_ratio=0.1,    # 连接剪枝率
    filter_grow_ratio=0.05,        # Filter生长率
    connection_grow_ratio=0.05,    # 连接生长率
    target_filter_ratio=0.05,      # >0启用定向灭活，=0纯连接剪枝
    target_prune_intensity=0.9,    # 目标Filter连接剪枝强度
)

# 方式4: 预算化定向灭活（target_filter_ratio > 0 即启用）
stats = model.evolve(
    optimizer,
    target_filter_ratio=0.05,      # >0启用定向灭活，=0禁用
    target_prune_intensity=0.9,    # 目标剪枝强度
    max_deaths=3                   # 每层最大死亡数
)
```

### 三种策略对比

| 策略 | 模型类 | 压缩方式 | 适用场景 |
|------|--------|----------|----------|
| 神经元级 | FilterResNet-50（实现类 `LifeResNet50`） | 整个通道删除/生长 | 边缘设备部署 |
| 连接级 | `SparseLifeResNet50` | 单个权重稀疏化 | 学术研究 |
| 统一融合 | `UnifiedLifeResNet50` | 双层协同进化 | **论文推荐** |

## 引用

如果本项目对您的研究有帮助，请引用：

```bibtex
@misc{lnn_pneumonia_2024,
  title={Living Neural Networks for Medical Image Classification},
  author={Your Name},
  year={2024},
  note={Based on Dynamic Physical Sparsity Framework}
}
```

## 参考文献

1. Han et al., "Learning both Weights and Connections for Efficient Neural Networks" (2015)
2. Mocanu et al., "Scalable Training of Artificial Neural Networks with Adaptive Sparse Connectivity" (2018)
3. Evci et al., "Rigging the Lottery: Making All Tickets Winners" (2020)
4. DynamicPhysicalSparsity: A Living Neural Network Framework (本项目基础)

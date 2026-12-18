# LNN 肺炎CT影像识别 - 命令运行手册

> **版本**: v1.0  
> **更新日期**: 2025-12-30  
> **项目路径**: `基于ResNet的肺炎CT影像识别/`

---

## 目录

1. [环境准备](#1-环境准备)
2. [数据集配置](#2-数据集配置)
3. [快速开始](#3-快速开始)
4. [训练命令详解](#4-训练命令详解)
5. [测试与验证](#5-测试与验证)
6. [实验对比](#6-实验对比)
7. [常用参数说明](#7-常用参数说明)
8. [实验结果查看](#8-实验结果查看)
9. [故障排除](#9-故障排除)

---

## 1. 环境准备

### 1.1 依赖安装

```bash
# 进入项目目录
cd 基于ResNet的肺炎CT影像识别

# 安装依赖（推荐使用 conda 环境）
pip install torch torchvision tqdm pillow matplotlib numpy
```

### 1.2 环境验证

```bash
# 验证 PyTorch 和 CUDA
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}')"
```

### 1.3 模块导入测试

```bash
# 运行模块测试脚本
python scripts/test_lnn.py
```

**预期输出**：
```
============================================================
LNN 模块测试
============================================================
测试模块导入...
✓ 所有模块导入成功!

测试 LifeResNet50...
  模型创建成功: LifeResNet50
  前向传播: 输入 torch.Size([2, 3, 224, 224]) -> 输出 torch.Size([2, 2])
  ...
✓ LifeResNet50 测试通过!

✓ 所有测试通过!
```

---

## 2. 数据集配置

### 2.1 数据集结构

项目使用 **COVID-19 胸部X射线图像数据集**，支持以下目录结构：

```
data/
├── input_data/
│   ├── COVID/           # 1200 张 COVID-19 肺炎
│   ├── NORMAL/          # 1341 张 正常肺部
│   └── Viral_Pneumonia/ # 1345 张 病毒性肺炎
└── input_data.zip       # 数据压缩包（可选）
```

### 2.2 数据集自动解压

如果 `data/input_data/` 目录不存在，训练脚本会自动从 `input_data.zip` 解压。

### 2.3 类别配置

| 类别ID | 类别名称 | 样本数 |
|--------|----------|--------|
| 0 | 正常肺部 (NORMAL) | 1341 |
| 1 | 病毒性肺炎 (Viral_Pneumonia) | 1345 |
| 2 | COVID-19 (COVID) | 1200 |

---

## 3. 快速开始

### 3.1 一键训练（推荐）

```bash
# 使用统一融合进化策略（推荐）
python scripts/train_lnn.py --model_type unified --epochs 100

# 快速测试（少量轮次）
python scripts/train_lnn.py --model_type unified --epochs 10 --visualize
```

### 3.2 三种进化策略

| 策略 | 命令参数 | 特点 |
|------|----------|------|
| 神经元级 | `--model_type life` | Filter 级别剪枝/生长 |
| 连接级 | `--model_type sparse` | 细粒度连接稀疏化 |
| 统一融合 | `--model_type unified` | 双粒度进化（推荐） |

---

## 4. 训练命令详解

### 4.1 统一训练脚本 (scripts/train_lnn.py)

```bash
python scripts/train_lnn.py [OPTIONS]
```

#### 完整参数列表

```bash
# 模型参数
--model_type {life,sparse,unified}  # 进化策略类型 (默认: unified)
--num_classes INT                    # 分类数量 (默认: 自动检测)
--in_channels INT                    # 输入通道数 (默认: 3)

# 训练参数
--epochs INT                         # 训练轮数 (默认: 100)
--batch_size INT                     # 批大小 (默认: 32)
--lr FLOAT                           # 学习率 (默认: 0.001)
--weight_decay FLOAT                 # 权重衰减 (默认: 1e-4)

# 进化调度参数
--warmup_epochs INT                  # 预热轮数 (默认: 5)
--exploration_ratio FLOAT            # 探索期占比 (默认: 0.3)
--convergence_ratio FLOAT            # 收敛期占比 (默认: 0.5)
--exploration_prune FLOAT            # 探索期剪枝率 (默认: 0.15)
--exploration_grow FLOAT             # 探索期生长率 (默认: 0.08)
--evolution_freq INT                 # 进化频率 (默认: 1)

# 数据参数
--data_dir PATH                      # 数据目录 (默认: ./data)
--num_workers INT                    # 数据加载线程 (默认: 4)

# 保存参数
--save_dir PATH                      # 实验保存目录 (默认: ./experiments)
--experiment_name NAME               # 实验名称 (默认: 自动生成)
--save_every INT                     # 保存间隔 (默认: 10)

# 其他
--early_stopping INT                 # 早停耐心值 (默认: 0禁用)
--device {cuda,cpu}                  # 计算设备 (默认: cuda)
--seed INT                           # 随机种子 (默认: 42)
--visualize                          # 训练后生成可视化
```

#### 示例命令

```bash
# 基础训练
python scripts/train_lnn.py --model_type unified --epochs 100

# 高剪枝率实验
python scripts/train_lnn.py \
    --model_type unified \
    --epochs 150 \
    --exploration_prune 0.20 \
    --exploration_grow 0.10 \
    --experiment_name high_prune_exp

# 小批量训练（显存不足时）
python scripts/train_lnn.py \
    --model_type sparse \
    --batch_size 16 \
    --num_workers 0

# 带早停的训练
python scripts/train_lnn.py \
    --model_type life \
    --epochs 200 \
    --early_stopping 20 \
    --visualize
```

### 4.2 独立训练脚本

#### 神经元级进化 (src/train_life_resnet.py)

```bash
cd src
python train_life_resnet.py [OPTIONS]
```

```bash
--epochs INT          # 训练轮数 (默认: 100)
--lr FLOAT            # 学习率 (默认: 0.001)
--batch-size INT      # 批次大小 (默认: 32)
--name NAME           # 实验名称
--save-dir PATH       # 保存目录 (默认: ./experiments/life)
--num-classes INT     # 分类数 (默认: 2)
--prune-ratio FLOAT   # 剪枝比例 (默认: 0.1)
--grow-ratio FLOAT    # 生长比例 (默认: 0.05)
```

**示例**：
```bash
python train_life_resnet.py --epochs 100 --prune-ratio 0.15 --name my_life_exp
```

#### 连接级进化 (src/train_sparse_life_resnet.py)

```bash
cd src
python train_sparse_life_resnet.py [OPTIONS]
```

```bash
--epochs INT          # 训练轮数 (默认: 100)
--lr FLOAT            # 学习率 (默认: 0.001)
--batch-size INT      # 批次大小 (默认: 32)
--name NAME           # 实验名称
--save-dir PATH       # 保存目录 (默认: ./experiments/sparse)
--num-classes INT     # 分类数 (默认: 2)
--prune-ratio FLOAT   # 连接剪枝比例 (默认: 0.1)
--grow-ratio FLOAT    # 连接生长比例 (默认: 0.05)
```

**示例**：
```bash
python train_sparse_life_resnet.py --epochs 100 --prune-ratio 0.2 --name my_sparse_exp
```

#### 统一融合进化 (src/train_unified_life_resnet.py)

```bash
cd src
python train_unified_life_resnet.py [OPTIONS]
```

```bash
--epochs INT                   # 训练轮数 (默认: 100)
--lr FLOAT                     # 学习率 (默认: 0.001)
--batch-size INT               # 批次大小 (默认: 32)
--name NAME                    # 实验名称
--save-dir PATH                # 保存目录 (默认: ./experiments/unified)
--num-classes INT              # 分类数 (默认: 2)
--filter-prune-ratio FLOAT     # Filter剪枝比例 (默认: 0.1)
--connection-prune-ratio FLOAT # 连接剪枝比例 (默认: 0.1)
--filter-grow-ratio FLOAT      # Filter生长比例 (默认: 0.05)
--connection-grow-ratio FLOAT  # 连接生长比例 (默认: 0.05)
```

**示例**：
```bash
python train_unified_life_resnet.py \
    --epochs 150 \
    --filter-prune-ratio 0.15 \
    --connection-prune-ratio 0.15 \
    --name my_unified_exp
```

---

## 5. 测试与验证

### 5.1 模块功能测试

```bash
# 完整模块测试
python scripts/test_lnn.py
```

测试内容包括：
- ✅ 模块导入
- ✅ LifeResNet50 前向传播与进化
- ✅ SparseLifeResNet50 连接级稀疏化
- ✅ UnifiedLifeResNet50 双粒度进化
- ✅ AdaptiveEvolutionScheduler 调度器
- ✅ EvolutionDataCollector 数据收集器

### 5.2 单模型快速验证

```python
# 在 Python 中快速验证模型
import torch
from src.models.lnn import UnifiedLifeResNet50

# 创建模型
model = UnifiedLifeResNet50(num_classes=3, in_channels=3)

# 测试前向传播
x = torch.randn(4, 3, 224, 224)
with torch.no_grad():
    y = model(x)
print(f"输入: {x.shape} -> 输出: {y.shape}")  # 输出: torch.Size([4, 3])

# 测试进化
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
model.attach_importance_hooks()
y = model(x)
y.sum().backward()
stats = model.evolve(optimizer, filter_prune_ratio=0.1, connection_prune_ratio=0.1)
model.detach_importance_hooks()
print(f"连接稀疏度: {model.connection_sparsity:.1%}")
print(f"Filter稀疏度: {model.filter_sparsity:.1%}")
```

---

## 6. 实验对比

### 6.1 三策略自动对比

```bash
python scripts/compare_strategies.py [OPTIONS]
```

```bash
--epochs INT                       # 每种策略的训练轮数 (默认: 50)
--batch_size INT                   # 批大小 (默认: 32)
--lr FLOAT                         # 学习率 (默认: 0.001)
--data_dir PATH                    # 数据目录 (默认: ./data)
--save_dir PATH                    # 保存目录 (默认: ./experiments/comparison)
--device {cuda,cpu}                # 计算设备 (默认: cuda)
--strategies LIST                  # 策略列表 (默认: life sparse unified)
```

**示例**：
```bash
# 完整对比
python scripts/compare_strategies.py --epochs 100

# 仅对比两种策略
python scripts/compare_strategies.py \
    --strategies sparse unified \
    --epochs 50 \
    --save_dir ./experiments/sparse_vs_unified

# 快速对比测试
python scripts/compare_strategies.py --epochs 20
```

**输出**：
```
============================================================
策略对比结果
============================================================

LIFE:
  最佳验证准确率: 0.9234
  最终Filter稀疏度: 35.2%

SPARSE:
  最佳验证准确率: 0.9178
  最终连接稀疏度: 42.8%

UNIFIED:
  最佳验证准确率: 0.9312
  最终连接稀疏度: 38.5%
  最终Filter稀疏度: 28.7%

对比图已保存至: ./experiments/comparison/strategy_comparison.png
```

---

## 7. 常用参数说明

### 7.1 进化调度参数

| 参数 | 说明 | 推荐值 |
|------|------|--------|
| `warmup_epochs` | 预热期（禁止进化） | 3-10 |
| `exploration_ratio` | 探索期占比 | 0.2-0.4 |
| `convergence_ratio` | 收敛期占比 | 0.4-0.6 |
| `exploration_prune` | 探索期剪枝率 | 0.10-0.20 |
| `exploration_grow` | 探索期生长率 | 0.05-0.10 |
| `evolution_freq` | 进化频率（每N轮） | 1-3 |

### 7.2 三阶段进化策略

```
┌─────────────┬──────────────┬──────────────┬────────────┐
│   Warmup    │  Exploration │  Convergence │ Finetuning │
├─────────────┼──────────────┼──────────────┼────────────┤
│ 无进化      │ 高剪枝+生长   │ 逐渐降低      │ 仅权重微调  │
│ 0-5%       │ 5-30%        │ 30-80%       │ 80-100%    │
└─────────────┴──────────────┴──────────────┴────────────┘
```

### 7.3 显存优化建议

| 显存 | 推荐配置 |
|------|----------|
| 4GB | `--batch_size 8 --num_workers 0` |
| 8GB | `--batch_size 16 --num_workers 2` |
| 12GB+ | `--batch_size 32 --num_workers 4` |

---

## 8. 实验结果查看

### 8.1 实验目录结构

```
experiments/
├── unified_20251225_172904/     # 实验目录
│   ├── config.json              # 训练配置
│   ├── epochs.json              # 每轮训练记录
│   ├── evolution_events.json    # 进化事件记录
│   ├── checkpoints.json         # 检查点信息
│   ├── summary.json             # 训练摘要
│   ├── best.pth                 # 最佳模型
│   └── final.pth                # 最终模型
```

### 8.2 查看训练摘要

```python
import json

with open('experiments/unified_20251225_172904/summary.json', 'r') as f:
    summary = json.load(f)

print(f"最佳验证准确率: {summary['best_val_acc']:.4f}")
print(f"最终连接稀疏度: {summary['final_sparsity']['connection_sparsity']:.1%}")
print(f"最终Filter稀疏度: {summary['final_sparsity']['filter_sparsity']:.1%}")
```

### 8.3 生成可视化

```python
from src.models.lnn import LNNVisualizer

# 单实验可视化
visualizer = LNNVisualizer('experiments/unified_20251225_172904')
visualizer.save_all_plots()

# 多实验对比
visualizer = LNNVisualizer()
visualizer.compare_experiments(
    ['experiments/life_xxx', 'experiments/sparse_xxx', 'experiments/unified_xxx'],
    labels=['Life', 'Sparse', 'Unified'],
    save_path='comparison.png'
)
```

### 8.4 加载已训练模型

```python
import torch
from src.models.lnn import UnifiedLifeResNet50

# 加载模型
model = UnifiedLifeResNet50(num_classes=3, in_channels=3)
checkpoint = torch.load('experiments/unified_xxx/best.pth')
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

# 推理
x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    pred = model(x)
    class_id = pred.argmax(dim=1).item()
print(f"预测类别: {class_id}")
```

---

## 9. 故障排除

### 9.1 常见错误

#### CUDA 内存不足

```
RuntimeError: CUDA out of memory
```

**解决方案**：
```bash
# 减小批大小
python scripts/train_lnn.py --batch_size 8

# 使用 CPU
python scripts/train_lnn.py --device cpu
```

#### 模块导入错误

```
ModuleNotFoundError: No module named 'src.models.lnn'
```

**解决方案**：
```bash
# 确保在项目根目录运行
cd 基于ResNet的肺炎CT影像识别
python scripts/train_lnn.py
```

#### 数据集未找到

```
警告：未找到数据集，使用随机数据进行测试
```

**解决方案**：
1. 检查 `data/input_data/` 目录是否存在
2. 如有 `input_data.zip`，脚本会自动解压
3. 手动指定数据目录：`--data_dir /path/to/data`

#### Windows 多进程错误

```
RuntimeError: An attempt has been made to start a new process before...
```

**解决方案**：
```bash
# 禁用多进程数据加载
python scripts/train_lnn.py --num_workers 0
```

### 9.2 性能优化建议

1. **启用 CUDA 加速**：确保 PyTorch 正确检测 GPU
2. **使用混合精度**：`torch.cuda.amp` 可减少显存占用
3. **调整进化频率**：`--evolution_freq 2` 降低进化开销
4. **预加载数据**：使用 SSD 存储数据集

### 9.3 获取帮助

```bash
# 查看完整帮助
python scripts/train_lnn.py --help

# 查看配置摘要
python src/configs/lnn_config.py
```

---

## 附录：命令速查表

```bash
# 快速测试
python scripts/test_lnn.py

# 基础训练
python scripts/train_lnn.py --model_type unified --epochs 100

# 高压缩训练
python scripts/train_lnn.py --model_type unified --epochs 150 \
    --exploration_prune 0.20 --exploration_grow 0.10

# 策略对比
python scripts/compare_strategies.py --epochs 100

# 低显存训练
python scripts/train_lnn.py --model_type sparse --batch_size 8 --num_workers 0

# 独立脚本（在 src/ 目录）
python src/train_life_resnet.py --epochs 50
python src/train_sparse_life_resnet.py --epochs 50
python src/train_unified_life_resnet.py --epochs 50

# 轻量化模型对比实验
python src/train_mobilenet.py --epochs 50
python src/compare_pruning_vs_lightweight.py --report-only

# 预训练知识保留验证（ImageNet子集）
python src/download_imagenet_subset.py --dataset imagenette
python src/download_imagenet_subset.py --evaluate --model-path experiments/sparse_xxx/best.pth
```

---

**文档结束** | 如有问题，请检查 `docs/问题记录与解决方案.md`


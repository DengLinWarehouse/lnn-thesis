# LNN 肺炎CT影像识别 - 命令运行手册

> **版本**: v2.5  
> **更新日期**: 2026-02-28  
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
9. [辅助工具](#9-辅助工具)
10. [故障排除](#10-故障排除)

---

## 1. 环境准备

### 1.1 依赖安装

```bash
# 进入项目目录
cd 基于ResNet的肺炎CT影像识别

# 安装依赖（推荐使用 conda 环境）
pip install torch torchvision tqdm pillow matplotlib numpy pyyaml optuna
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

> 命名说明：命令行输出沿用类名 `LifeResNet50`，其对应的论文/文档名为 **FilterResNet-50**。

---

## 2. 数据集配置

### 2.1 数据集结构

项目使用 **肺炎影像三分类数据集**（本课题标题为 CT 影像识别；工程侧仅要求按 `ImageFolder` 组织），支持以下目录结构：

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

### 4.2 YAML 配置文件训练（推荐）

使用 YAML 配置文件进行训练，支持配置继承和命令行覆盖：

```bash
# 使用配置文件训练
python src/train.py --config src/configs/experiments/unified_baseline.yaml

# 配置文件 + 命令行覆盖
python src/train.py --config src/configs/experiments/unified_budget_targeted.yaml \
    training.epochs=50 \
    evolution.budget_targeted.target_filter_ratio=0.05

# 验证配置（不实际训练）
python src/train.py --config src/configs/experiments/unified_baseline.yaml --validate-only

# Dry run（显示配置）
python src/train.py --config src/configs/experiments/unified_baseline.yaml --dry-run
```

#### 可用配置文件

| 配置文件 | 说明 |
|---------|------|
| `unified_baseline.yaml` | 统一进化基线（纯连接重要性剪枝） |
| `unified_budget_targeted.yaml` | 预算化定向灭活 |
| `connection_evolution.yaml` | 纯连接级进化 |
| `budget_targeted_ablation_r02.yaml` | 消融实验 (r=0.02) |
| `budget_targeted_ablation_r10.yaml` | 消融实验 (r=0.10) |
| `budget_targeted_ablation_i10.yaml` | 消融实验 (intensity=1.0) |

> **路径提示**：`ConfigLoader` 默认根目录为 `src/configs/`，因此推荐写成  
> `--config experiments/unified_budget_targeted.yaml`（不含前缀 `src/`），即可解析为 `src/configs/experiments/...`。若填写 `src/configs/...` 也能解析成功，但 **不要写成 `configs/...`**，否则会被拼成不存在的路径。

### 4.3 自动超参数优化 (AutoHPO)

使用 Optuna 贝叶斯优化自动搜索最优超参数。

> **重要**：`tools` 模块位于 `src/` 目录下，所有 `python -m tools.xxx` 命令需要在 `src/` 目录中执行。

```bash
# 首先进入 src 目录
cd src

# 快速测试（3 次 trial，每次 5 epoch）
python -m tools.auto_hpo \
    --search-space configs/hpo/unified_search_space.yaml \
    --n-trials 3 --epochs-per-trial 5

# 统一进化策略优化（30 次 trial，输出自动保存到 experiments/hpo_unified_时间戳/）
python -m tools.auto_hpo \
    --search-space configs/hpo/unified_search_space.yaml \
    --n-trials 30

# 指定 GPU 和自定义输出目录
python -m tools.auto_hpo \
    --search-space configs/hpo/unified_search_space.yaml \
    --n-trials 30 --gpu-id 0 \
    --output-dir ../experiments/hpo_unified_custom

# 三种策略串行排队（单卡无人值守）
python -m tools.auto_hpo --search-space configs/hpo/neuron_search_space.yaml --n-trials 20 && \
python -m tools.auto_hpo --search-space configs/hpo/connection_search_space.yaml --n-trials 20 && \
python -m tools.auto_hpo --search-space configs/hpo/unified_search_space.yaml --n-trials 30

# 断点续跑（自动恢复之前的进度，Study DB 会自动复用）
python -m tools.auto_hpo \
    --search-space configs/hpo/unified_search_space.yaml \
    --n-trials 30

# 重置搜索历史（搜索空间调整后首次运行时推荐）
python -m tools.auto_hpo \
    --search-space configs/hpo/neuron_search_space.yaml \
    --n-trials 30 --reset-study

python -m tools.auto_hpo \
    --search-space configs/hpo/connection_search_space.yaml \
    --n-trials 30 --reset-study

python -m tools.auto_hpo \
    --search-space configs/hpo/unified_search_space.yaml \
    --n-trials 30 --reset-study
```

> **输出目录说明**：如果不指定 `--output-dir`，结果会自动保存到 `<项目根>/experiments/hpo_{策略名}_{时间戳}/`。断点续跑时无需手动指定相同的输出目录，Study DB（在 `experiments/hpo_studies/` 下）会自动复用历史数据。

#### 搜索空间配置文件

> **路径说明**：配置文件位于 `src/configs/hpo/`。由于 `tools` 模块从 `src/` 目录运行，命令中使用相对路径 `configs/hpo/xxx.yaml`。

| 配置文件 | 版本 | 说明 |
|---------|------|------|
| `src/configs/hpo/unified_search_space.yaml` | v2 | 统一进化策略（推荐），6 维搜索空间 |
| `src/configs/hpo/connection_search_space.yaml` | v2 | 连接级进化策略，3 维搜索空间 |
| `src/configs/hpo/neuron_search_space.yaml` | v2 | 神经元级进化策略，4 维搜索空间 |

> **v2 搜索空间** (2026-02-25): 根据 27 次实验数据的相关性分析，所有搜索空间已从原始的宽范围**收窄到实验验证的有效区间**。例如统一进化的 `target_prune_intensity` 从 [0.7, 1.0] 收窄到 [0.65, 0.85]（高强度 0.96+ 导致崩溃）。首次使用 v2 搜索空间时建议加 `--reset-study` 重置旧的 Optuna 历史。

#### AutoHPO 输出

```
experiments/hpo_unified_20260213_150000/
├── hpo_report.md           # 全部 trial 排名报告
├── best_params.yaml        # 最优参数（可直接用于训练）
├── hpo_summary.json        # 结构化汇总数据（供 AI 分析）
├── hpo_summary.csv         # 表格汇总（供快速查看）
├── plot_optimization_history.png  # 优化历史图
├── plot_param_accuracy.png        # 参数-准确率关系图
├── plot_trial_comparison.png      # Trial 对比图
├── search_space.yaml       # 搜索空间备份
└── hpo_trial_0000/         # 每个 trial 的独立实验目录
    ├── config.yaml         # 该 trial 的完整配置
    ├── summary.json        # 训练结果摘要
    └── best_model.pth      # 最佳模型权重
```

持久化数据库存放在 `experiments/hpo_studies/` 下（跨运行复用）：
```
experiments/hpo_studies/
├── unified.db              # 统一进化 Optuna Study
├── connection.db           # 连接级进化 Optuna Study
└── neuron.db               # 神经元级进化 Optuna Study
```

### 4.4 多 GPU 并行与全量实验批处理

> **重要**：所有 `python -m tools.xxx` 命令需要在 `src/` 目录中执行。

```bash
# 首先进入 src 目录
cd src
```

#### 多 GPU 并行 HPO（三种策略同时跑）

如果服务器有多张 GPU，可以让三种进化策略各占一张卡**同时**进行 HPO：

```bash
# 3 卡并行：GPU 0/1/2 各跑一种策略
python -m tools.run_all_experiments --phase hpo --gpus 0,1,2 --hpo-trials 30

# 2 卡并行：自动调度（先完成的 GPU 接手下一个任务）
python -m tools.run_all_experiments --phase hpo --gpus 0,1 --hpo-trials 30
```

也可以手动在不同终端里分别启动（效果等价）：

```bash
# 终端 1 (GPU 0) - 先 cd src
python -m tools.auto_hpo --search-space configs/hpo/unified_search_space.yaml --n-trials 30 --gpu-id 0

# 终端 2 (GPU 1) - 先 cd src
python -m tools.auto_hpo --search-space configs/hpo/connection_search_space.yaml --n-trials 30 --gpu-id 1

# 终端 3 (GPU 2) - 先 cd src
python -m tools.auto_hpo --search-space configs/hpo/neuron_search_space.yaml --n-trials 30 --gpu-id 2
```

#### 一键全量实验（推荐）
后台运行：nohup + 命令

`run_all_experiments` 脚本可以**一键依次执行**所有实验阶段：

```bash
# 快速测试
python -m tools.run_all_experiments --gpus 0,1,2 \
    --hpo-trials 3 --train-epochs 5

# 全部跑（HPO + 正式训练 + 轻量化对比 + 知识验证）
python -m tools.run_all_experiments --gpus 0,1,2 \
    --hpo-trials 30 --train-epochs 100

# 单 GPU 全部串行（适合单卡服务器）
python -m tools.run_all_experiments --hpo-trials 20 --train-epochs 100
```

#### 分阶段执行

```bash
# 阶段1：只跑 HPO 超参数搜索
python -m tools.run_all_experiments --phase hpo --gpus 0,1,2 --hpo-trials 30

# 阶段2：只跑正式训练（核心策略 + 消融实验，共 7 个）
python -m tools.run_all_experiments --phase train --gpus 0,1 --train-epochs 100

# 阶段3：只跑辅助实验（轻量化对比 + 预训练知识验证）
python -m tools.run_all_experiments --phase auxiliary
```

#### 查看任务计划（不执行）

```bash
python -m tools.run_all_experiments --dry-run
```

输出示例：
```
============================================================
  全量实验批处理
============================================================
  执行阶段: all
  总任务数: 13
  GPU: [0, 1, 2] (并行)

  任务列表:
     1. [hpo   ] HPO-统一进化
     2. [hpo   ] HPO-连接级进化
     3. [hpo   ] HPO-神经元级进化
     4. [train ] 训练-统一进化(HPO最优参数)
     5. [train ] 训练-统一进化(基线,无定向灭活)
     6. [train ] 训练-连接级进化(HPO最优参数)
     7. [train ] 训练-神经元级进化(HPO最优参数)
     8. [train ] 消融-定向灭活r=0.02
     9. [train ] 消融-定向灭活r=0.10
    10. [train ] 消融-定向灭活i=1.0
    11. [script] 对比-MobileNetV3训练
    12. [script] 对比-剪枝vs轻量化报告
    13. [script] 验证-下载ImageNette
```

#### 全量实验的执行流程

```
Phase 1: HPO 搜索最优超参数 → 结果保存到 experiments/hpo_studies/*.db
                ↓
Phase 2: 正式训练自动加载 HPO 最优参数 → 核心策略使用最优参数，消融实验使用固定参数
                ↓
Phase 3: 辅助实验（轻量化对比 + 知识验证）
```

> **HPO 参数自动注入**: Phase 2 开始前，脚本会从 `experiments/hpo_studies/` 读取 HPO 找到的最优参数，自动注入到对应策略的正式训练中。无需手动复制参数。如果 HPO 尚未运行或无历史数据，则使用默认配置。

#### 全量实验的任务说明

| 阶段 | 任务 | 参数来源 | 说明 |
|------|------|---------|------|
| HPO | 统一进化 HPO | 搜索空间 YAML | 搜索最优超参数（6 维空间） |
| HPO | 连接级进化 HPO | 搜索空间 YAML | 搜索连接剪枝/生长参数 |
| HPO | 神经元级进化 HPO | 搜索空间 YAML | 搜索 Filter 定向灭活参数 |
| 训练 | 统一进化 | **HPO 最优参数** | 核心策略正式训练 |
| 训练 | 统一进化(基线) | 默认配置 | 无定向灭活对照组 |
| 训练 | 连接级进化 | **HPO 最优参数** | 纯连接级进化 |
| 训练 | 神经元级进化 | **HPO 最优参数** | 纯 Filter 级进化 |
| 训练 | 消融实验 (3 组) | 固定参数 | 定向灭活超参数消融 |
| 辅助 | MobileNetV3 训练 | 默认 | 轻量化原生模型对比 |
| 辅助 | 剪枝 vs 轻量化报告 | - | 生成对比分析报告 |
| 辅助 | ImageNette 下载 | - | 预训练知识验证数据集 |

---

## 5. 测试与验证

### 5.1 模块功能测试

```bash
# 完整模块测试
python scripts/test_lnn.py
```

测试内容包括：
- ✅ 模块导入
- ✅ FilterResNet50（类 `LifeResNet50`）前向传播与进化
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
stats = model.evolve(optimizer, connection_prune_ratio=0.1)
model.detach_importance_hooks()
print(f"连接稀疏度: {model.connection_sparsity:.1%}")
print(f"Filter稀疏度: {model.filter_sparsity:.1%}")
```

---

## 6. 实验对比

### 6.1 实验分析工具（v3.0）

`tools/analyze_experiments.py` 提供 7 种分析命令，自动搜索 `experiments/` 和 `experiments_archive/` 目录：

```bash
# 列出所有实验（含数据完整性标记）
python src/tools/analyze_experiments.py list

# 多实验横向对比（含训练曲线 + 逐类精度 + 柱状图）
python src/tools/analyze_experiments.py compare exp1 exp2 exp3 -o ./analysis_output

# 单实验详细报告（含混淆矩阵 + 架构快照 + 训练历史概要）
python src/tools/analyze_experiments.py report exp_name

# 训练曲线可视化（6 子图：loss / acc / sparsity / lr / passive_deaths / per-class）
python src/tools/analyze_experiments.py curves exp1 exp2 -o ./analysis_output

# 混淆矩阵可视化（绝对值 + 归一化热力图）
python src/tools/analyze_experiments.py confusion exp1 -o ./analysis_output

# HPO 调优结果分析（试验排名 + 超参数相关性）
python src/tools/analyze_experiments.py hpo --hpo-dir experiments_archive/hpo_xxx -o ./analysis_output

# 全量分析（自动扫描所有实验，一键生成全部图表和 JSON）
python src/tools/analyze_experiments.py full -o ./analysis_output
```

**数据文件说明**（由 `train.py` v2.4+ 自动生成）：

| 文件 | 内容 | 用途 |
|------|------|------|
| `summary.json` | 最终摘要（best/final acc、稀疏度、逐类精度） | 所有分析命令 |
| `training_history.json` | 逐 epoch 记录（loss/acc/sparsity/lr/per-class） | curves、compare |
| `final_detail.json` | 混淆矩阵 + 架构快照 | confusion、report |

### 6.2 手动多策略对比

分别运行不同配置文件进行训练，然后使用分析工具对比：

```bash
# 步骤1：分别训练
python src/train.py --config src/configs/experiments/unified_baseline.yaml
python src/train.py --config src/configs/experiments/connection_evolution.yaml

# 步骤2：对比结果（附带训练曲线图表）
python src/tools/analyze_experiments.py compare unified_baseline_xxx connection_evolution_xxx -o ./analysis_output
```

**输出内容**：
- 控制台：对比表格（含逐类准确率）
- `analysis_output/compare_curves.png`：4 子图训练曲线对比
- `analysis_output/compare_bar.png`：Best vs Final 准确率柱状图
- `analysis_output/compare_data.json`：机器可读对比数据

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

### 7.2 进化安全保护参数

| 参数 | 位置 | 默认值 | 说明 |
|------|------|--------|------|
| `max_connection_sparsity` | `evolution.protection` | 0.80 | 连接稀疏度硬上限，超过自动停止进化 |
| `max_filter_sparsity` | `evolution.protection` | 0.50 | Filter 稀疏度硬上限 |
| `sparsity_cooldown_factor` | `evolution.protection` | true | 接近上限时自动降低进化力度 |
| `acc_drop_threshold` | `evolution.protection` | 0.10 | 准确率下降超此比例暂停进化 |
| `acc_drop_pause_epochs` | `evolution.protection` | 5 | 暂停进化的 epoch 数 |
| `nan_early_stop` | `evolution.protection` | true | 检测到 NaN 时立即终止训练 |
| `evolution_patience` | `evolution.protection` | 20 | val_acc 连续 N 轮不提升则**永久**停止进化（0=禁用） |

> **为什么需要保护机制？** 实验数据显示，持续进化会导致模型后期退化（best_val_acc 与 final_val_acc 差距可达 26%）。保护机制通过多层防线阻止这一问题：
> - **稀疏度硬上限 + NaN 检测**：防止模型崩溃
> - **准确率骤降暂停**：防止瞬间大幅退化
> - **进化停滞检测（v2.4 新增）**：当 val_acc 连续 20 轮不提升时永久停止进化，让模型在当前最优架构上稳定收敛，防止后期退化

### 7.3 三阶段进化策略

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
└── unified_budget_targeted_20260308_183420/
    ├── config.yaml             # 最终合并配置
    ├── environment.json        # 软件/硬件信息
    ├── summary.json            # 指标摘要（含 batch_scale / salvage_test）
    ├── training_history.json   # 逐 epoch 记录（loss/acc/sparsity/per-class）
    ├── final_detail.json       # 混淆矩阵 + 架构快照 + analytics 索引
    ├── analytics/
    │   ├── metadata.json
    │   ├── class_metrics.csv   # precision/recall (epoch,stage)
    │   ├── prune_events.jsonl  # 每次进化的 Δloss/被动死亡（有进化才生成）
    │   └── importance_snapshots/epoch_xxx.json
    ├── best_model.pth          # 验证最优模型
    └── last_model.pth          # 最后一个 epoch
```

### 8.2 查看训练摘要

```python
import json

with open('experiments/unified_budget_targeted_20260308_183420/summary.json', 'r', encoding='utf-8') as f:
    summary = json.load(f)

print(f"最佳验证准确率: {summary['best_val_acc']:.2f}% @ epoch {summary['best_epoch']}")
print(f"最终验证准确率: {summary['final_val_acc']:.2f}%")
print(f"连接稀疏度: {summary['final_connection_sparsity']:.3f}")
print(f"Filter 稀疏度: {summary['final_filter_sparsity']:.3f}")
salvage = summary.get('salvage_test', {})
print(f"剪枝预览 Δloss 均值: {salvage.get('mean_delta_loss', 0.0):.4f}")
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

## 9. 辅助工具

### 9.1 清理模型权重文件 (clean_pth)

实验产生的 `.pth` 文件通常每个约 600MB，大量文件会导致从服务器下载数据非常慢。使用此工具可以在下载前批量删除：

```bash
# 首先进入 src 目录
cd src

# 预览（只列出文件，不删除）
python -m tools.clean_pth

# 确认删除
python -m tools.clean_pth --confirm

# 也清理 .pt 和 .ckpt 文件
python -m tools.clean_pth --confirm --ext pth pt ckpt

# 指定扫描目录
python -m tools.clean_pth --confirm --dirs ../experiments ../experiments_archive
```

> **注意**: 删除后无法恢复，请确认已不需要模型权重（summary.json 和配置文件会保留）。

### 9.2 实验数据归档

`run_all_experiments` 执行完毕后会自动将 `experiments/` 下的实验数据迁移到 `experiments_archive/`，避免下次实验污染数据。持久化 Study DB 不会被归档。

如需手动控制归档行为：

```bash
# 不自动归档（需先 cd src）
cd src
python -m tools.run_all_experiments --no-archive

# 归档后的目录结构
experiments_archive/
├── hpo_unified_20260213_162705/
├── hpo_connection_20260214_093344/
└── ...
```

---

### 9.3 实验数据分析（两阶段）

1. **增量汇总（自动跳过已处理目录、清洗脏数据）**

   ```bash
   python tools/analyze_experiments.py ingest
   ```

   - 扫描 `./experiments`、`./experiments_archive` 以及所有 `服务器训练实验数据/**`。
   - 汇总时将 `summary.json` 中的关键指标裁剪到合法范围，并写入 `analysis_cache/experiments_cache.db`；异常记录会被标记为脏数据，默认不参与统计。
   - 若需重建缓存，删除 `analysis_cache/` 后重新执行 `ingest` 即可。

2. **全量分析（默认使用缓存）**

   ```bash
   python tools/analyze_experiments.py full -o ./analysis_output
   ```

   - 控制台会提示自动包含的服务器目录；如需禁用可附加 `--no-auto-server-roots`，或用 `--extra-roots <path>` 精确指定。
   - 对比表仅展示 `best_val_acc` 前 12 名；详细曲线/混淆矩阵只生成前 8 名，避免一次输出数百张图。
   - `list`、`compare`、`report`、`curves`、`confusion`、`hpo` 等命令同样读缓存，必要时会按需回读原始目录。

> 详见 `docs/实验数据分析方案.md`。

---

## 10. 故障排除

### 10.1 常见错误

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

#### MKL 兼容性错误（Linux 服务器）

```
Error: mkl-service + Intel(R) MKL: MKL_THREADING_LAYER=INTEL is incompatible with libgomp.so.1
```

**解决方案**：
```bash
cd src  # 先进入 src 目录
export MKL_THREADING_LAYER=GNU
python -m tools.auto_hpo --search-space configs/hpo/unified_search_space.yaml --n-trials 3
```

> `auto_hpo.py` 和 `run_all_experiments.py` 已内置此修复，通常无需手动设置。

#### 训练崩溃（loss=NaN）

```
[FATAL] ⛔ 训练 loss 出现 NaN/Inf！
[STOP] 检测到数值爆炸，提前终止训练。
```

**说明**: NaN 早停保护已自动终止训练并保留了崩溃前的最佳模型。检查以下可能原因：
1. 学习率过高 → 降低 `training.optimizer.lr`
2. 进化过于激进 → 降低 `evolution.pruning.connection_ratio`
3. 稀疏度上限过高 → 降低 `evolution.protection.max_connection_sparsity`

#### 训练后期退化（best_val_acc >> final_val_acc）

```
[进化] ⛔ 最佳 val_acc 已 20 轮未提升 (patience=20)，永久停止进化
```

**说明**: 这是 v2.4 新增的进化停滞检测。当 val_acc 持续不提升时，系统会永久停止进化操作，让模型在当前架构上稳定收敛。如果观察到 best_val_acc 与 final_val_acc 差距过大（>5%），可调整以下参数：
1. 减小 patience → `evolution.protection.evolution_patience=15`（更早停止进化）
2. 降低进化强度 → 减小 `connection_ratio`、`target_filter_ratio`
3. 使用更保守的搜索空间 → 参考 HPO 最优参数

#### AutoHPO 报告异常（大量 trial 被标记为 PRUNED）

**说明**: v2.4 之前存在一个 bug：MedianPruner 已配置但未实际上报 epoch 级别数据（`trial.report()` 未调用），导致训练失败被错误标记为 PRUNED 而非 FAIL，且 Optuna 无法利用这些 trial 的结果进行贝叶斯优化。

**解决方案**: 升级至 v2.4 后，此问题已修复。建议使用 `--reset-study` 重新开始 HPO：
```bash
cd src
python -m tools.auto_hpo \
    --search-space configs/hpo/unified_search_space.yaml \
    --n-trials 30 --reset-study
```

### 10.2 性能优化建议

1. **启用 CUDA 加速**：确保 PyTorch 正确检测 GPU
2. **使用混合精度**：`torch.cuda.amp` 可减少显存占用
3. **调整进化频率**：`--evolution_freq 2` 降低进化开销
4. **预加载数据**：使用 SSD 存储数据集

### 10.3 获取帮助

```bash
# 查看完整帮助
python scripts/train_lnn.py --help

# 查看配置摘要
python src/configs/lnn_config.py
```

---

## 附录：命令速查表

```bash
# 快速测试（项目根目录执行）
python scripts/test_lnn.py

# ========== 推荐方式：YAML 配置文件（项目根目录执行） ==========

# 基础训练（统一进化）
python src/train.py --config src/configs/experiments/unified_baseline.yaml

# 预算化定向灭活
python src/train.py --config src/configs/experiments/unified_budget_targeted.yaml

# 临时覆盖参数
python src/train.py --config src/configs/experiments/unified_baseline.yaml \
    training.epochs=50 training.optimizer.lr=0.0005

# ========== 兼容方式：CLI 脚本（项目根目录执行） ==========

# 基础训练
python scripts/train_lnn.py --model_type unified --epochs 100

# 高压缩训练
python scripts/train_lnn.py --model_type unified --epochs 150 \
    --exploration_prune 0.20 --exploration_grow 0.10

# 低显存训练
python scripts/train_lnn.py --model_type sparse --batch_size 8 --num_workers 0

# ========== 自动超参数优化（需先 cd src） ==========

cd src  # 重要：tools 模块在 src/ 目录下

# 快速测试
python -m tools.auto_hpo --search-space configs/hpo/unified_search_space.yaml --n-trials 3 --epochs-per-trial 5

# 统一进化 HPO（推荐）
python -m tools.auto_hpo --search-space configs/hpo/unified_search_space.yaml --n-trials 30

# 重置搜索历史（搜索空间更新后首次运行）
python -m tools.auto_hpo --search-space configs/hpo/unified_search_space.yaml --n-trials 30 --reset-study

# 三策略串行（无人值守）
python -m tools.auto_hpo --search-space configs/hpo/neuron_search_space.yaml --n-trials 20 && \
python -m tools.auto_hpo --search-space configs/hpo/connection_search_space.yaml --n-trials 20 && \
python -m tools.auto_hpo --search-space configs/hpo/unified_search_space.yaml --n-trials 30

# ========== 实验分析 v3.0（项目根目录执行） ==========

# 列出所有实验
python src/tools/analyze_experiments.py list

# 对比实验（含训练曲线图表）
python src/tools/analyze_experiments.py compare exp1 exp2 -o ./analysis_output

# 训练曲线可视化
python src/tools/analyze_experiments.py curves exp_name -o ./analysis_output

# 混淆矩阵可视化
python src/tools/analyze_experiments.py confusion exp_name -o ./analysis_output

# 全量分析（扫描所有实验 + 全部图表）
python src/tools/analyze_experiments.py full -o ./analysis_output

# HPO 调优结果分析
python src/tools/analyze_experiments.py hpo --hpo-dir experiments_archive/hpo_xxx -o ./analysis_output

# ========== 多 GPU 并行 / 全量实验（需先 cd src） ==========

cd src  # 重要：tools 模块在 src/ 目录下

# 查看任务计划
python -m tools.run_all_experiments --dry-run

# 三卡并行全量实验（HPO + 训练 + 对比 + 验证）
python -m tools.run_all_experiments --gpus 0,1,2 --hpo-trials 30 --train-epochs 100

# 单卡串行全量
python -m tools.run_all_experiments --hpo-trials 20 --train-epochs 100

# 只跑 HPO（三策略并行）
python -m tools.run_all_experiments --phase hpo --gpus 0,1,2 --hpo-trials 30

# 只跑正式训练（双卡并行）
python -m tools.run_all_experiments --phase train --gpus 0,1 --train-epochs 100

# 手动多终端并行 HPO（每个终端先 cd src）
python -m tools.auto_hpo --search-space configs/hpo/unified_search_space.yaml --n-trials 30 --gpu-id 0
python -m tools.auto_hpo --search-space configs/hpo/connection_search_space.yaml --n-trials 20 --gpu-id 1
python -m tools.auto_hpo --search-space configs/hpo/neuron_search_space.yaml --n-trials 20 --gpu-id 2

# ========== 辅助工具 ==========

# 清理 .pth 权重文件（需先 cd src）
cd src
python -m tools.clean_pth                    # 预览
python -m tools.clean_pth --confirm --ext pth          # 确认删除
python -m tools.clean_pth --confirm --ext pth pt ckpt  # 也清理 .pt/.ckpt

# 轻量化模型对比实验（项目根目录执行）
python src/train_mobilenet.py --epochs 50
python src/compare_pruning_vs_lightweight.py --report-only

# 预训练知识保留验证（ImageNet子集，项目根目录执行）
python src/download_imagenet_subset.py --dataset imagenette
python src/download_imagenet_subset.py --evaluate --model-path experiments/sparse_xxx/best.pth

### 9.4 剪枝热力图聚合（新）

`scripts/aggregate_prune_heatmap.py` 可以把 `analytics/importance_snapshots` 与 `prune_events.jsonl` 聚合成 CSV/JSON，直接用于绘制“多 trial 剪枝集中度”热力图：

```bash
# 单个实验
python scripts/aggregate_prune_heatmap.py ^
    --exp-dirs experiments/debug_analytics ^
    --output analytics/heatmap_debug ^
    --consistency-threshold 0.7

# 多个 trial
python scripts/aggregate_prune_heatmap.py ^
    --exp-dirs experiments/hpo_unified_20260304_093439/hpo_trial_0024 `
               experiments/hpo_connection_20260305_092526/hpo_trial_0010 ^
    --output analytics/heatmap_multi ^
    --consistency-threshold 0.7
```

输出内容：

| 文件 | 说明 |
|------|------|
| `heatmap_report.json` | 汇总所有层的均值重要性、命中率、事件数 |
| `importance_matrices/*.csv` | `(filter_index, mean_importance, samples)` |
| `prune_matrices/*.csv` | `(filter_index, hit_count, hit_ratio, connection_pruned)`（有进化时生成） |
| `prune_consistency_summary.csv` | 每层的 `event_total / max_hit_ratio / 高频索引` |

> **提示**：若实验处于 warmup/cooldown 未触发进化，则只会有 `importance_matrices/`；需要延长到进化启用的 epoch 才能得到 `prune_matrices/`。
```

---

**文档结束** | 如有问题，请检查 `docs/问题记录与解决方案.md`

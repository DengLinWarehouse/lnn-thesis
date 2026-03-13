> **公开研究快照**　原始实验输出已删除。未附数据或权重，配置已关闭影像下载。下文保留历史说明，实际模态待核，不得用作医疗判断。

## 项目简介

本项目将 **LNN（Life Neural Network，生命神经网络）/ Dynamic Physical Sparsity** 的动态物理剪枝与生长机制，应用到 **ResNet-based 肺炎影像识别**（3 类：`COVID` / `NORMAL` / `Viral_Pneumonia`）任务中，目标是在保持诊断准确率的同时，实现**真实的参数压缩**与可解释的结构演化过程。

> 重要澄清（避免论文表述失真）：
> - **Filter/通道级物理剪枝（Life/Unified 中的 Filter 死亡）**：当层的通道维度真实变小（例如 `out_channels` 下降）时，参数量与后续稠密卷积 FLOPs 才会同步下降；导出为更小的稠密模型后，推理端通常能获得更直接的速度/显存收益。
> - **连接级稀疏（Sparse/Unified）**：本工程当前实现通常会在 `forward()` 时重建稠密权重并调用稠密算子，因此训练阶段不必然带来显存/速度下降；其主要价值在于“可追踪的稀疏结构演化 + 最终可压缩/可导出的结构”。如需训练/推理端的稀疏加速，需要稀疏算子或结构化稀疏路径支持。

本工程由原型项目 `DynamicPhysicalSparsity/` 演化而来：该原型用于验证 LNN 的核心原子层（`Life* / SparseLife* / UnifiedLife*`）、优化器状态迁移（`OptimizerPatcher`）与三阶段进化调度；本仓库则进一步工程化为可复现实验工程（CLI + YAML 配置系统 + 实验记录与可视化）。

---

## 目录导航（你应该从这里开始）

- **快速上手（推荐）**：阅读 `LNN_命令运行手册.md` 与 `LNN_实验指南.md`
- **YAML 配置训练入口（论文复现实验更推荐）**：`src/train.py` + `src/configs/experiments/*.yaml`
- **统一 CLI 入口（适合演示与对比）**：`src/main.py`（`train/predict/compare/visualize`）
- **LNN 核心实现（工程化模块）**：`src/models/lnn/`
- **常见问题与修复记录**：`docs/问题记录与解决方案.md`

---

## 数据集准备

项目默认使用 `torchvision.datasets.ImageFolder` 结构，推荐放置为：

```
data/
└── input_data/
    ├── COVID/
    ├── NORMAL/
    └── Viral_Pneumonia/
```

> [注意] 远程/服务器批处理：
> - `tools.run_all_experiments` 以及 `src/train.py` 始终在服务器端仓库根目录下解析 `data_root`，它们无法访问你本地 `D:` 盘文件。
> - 请在目标服务器上直接放置 `data/input_data/` 或 `data/input_data.zip`，并在那里执行 `python scripts/download_data.py --output /abs/path/to/data/input_data --keep-zip` 以验证 `COVID/NORMAL/Viral_Pneumonia` 三个子目录是否存在。
> - 若服务器无外网或需要自管数据，务必在 YAML 或命令行覆写 `data.auto_download=false` 与 `data.data_root=/abs/path/to/data/input_data`，否则 `prepare_data()` 会返回空目录而导致 `torchvision.datasets.ImageFolder` 在训练启动时立即报错。

---

## 运行方式（两套入口）

### 方式 A：统一 CLI（适合快速验证）

在 `src/` 目录运行：

```bash
python main.py train --mode unified
python main.py predict --image path/to/image.png
```

### 方式 B：YAML 配置训练（推荐用于实验复现/消融）

在 `src/` 目录运行：

```bash
python train.py --config configs/experiments/unified_budget_targeted.yaml
```

你也可以用命令行覆盖配置（不改 yaml 文件）：

```bash
python train.py --config configs/experiments/unified_budget_targeted.yaml training.epochs=50
```

---

## 项目结构（核心）

```
基于ResNet的肺炎CT影像识别/
├── src/
│   ├── main.py                     # 统一 CLI（train/predict/compare/visualize）
│   ├── train.py                     # YAML 配置训练入口（推荐复现）
│   ├── configs/                     # 配置系统（base + experiments）
│   ├── data/                        # 数据加载与预处理
│   ├── models/
│   │   └── lnn/                     # LNN 工程化实现（核心）
│   │       ├── core/                # Life/Sparse/Unified 原子层 + OptimizerPatcher
│   │       ├── blocks/              # ResNet Bottleneck Blocks
│   │       ├── networks/            # Life/Sparse/Unified ResNet-50/101
│   │       ├── schedulers/          # 进化调度器
│   │       ├── training/            # 训练器/数据收集
│   │       ├── monitoring/          # 监控：RCC/梯度流/拓扑指标/分裂追踪（从原型迁移）
│   │       └── visualization/       # 可视化工具
│   └── utils/                       # 日志、指标、可视化
└── docs/                            # 文档（问题记录、配置系统等）
```

---

## 与 AI 协同开发（Working with AI Assistants）

如果你要把本项目交给 AI 工具协助重构/写文档/排错，推荐这样提供上下文：

- **先读这些文件**
  - `README.md`
  - `LNN_实验指南.md`
  - `LNN_命令运行手册.md`
  - `docs/问题记录与解决方案.md`
- **最适合打包给 AI 的目录**
  - `src/models/lnn/`（核心算法与实现）
  - `src/configs/`（实验配置与可复现入口）
- **典型提问示例**
  - “`UnifiedLifeConv2d` 的被动死亡机制如何避免雪崩？目前实现在哪里做了限额？”
  - “请基于 `configs/experiments/*.yaml` 生成论文消融实验表格与复现命令。”
  - “请把 `src/main.py` 与 `src/train.py` 两套入口的差异整理成一页文档，并给出推荐使用场景。”


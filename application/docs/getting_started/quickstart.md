## Quickstart：用 YAML 跑通第一个可复现实验

本指南的目标是：**用最少步骤跑通一次训练**，并在 `experiments/` 下生成可追溯的实验输出（配置快照 + 指标记录 + 可视化图）。

---

## 1. 环境准备

建议使用 Conda：

- 环境说明：`../..//env/README.md`

最小检查：

```bash
python -c "import torch; print(torch.__version__); print('cuda:', torch.cuda.is_available())"
python -c "import yaml; print('pyyaml ok')"
```

---

## 2. 数据集准备（ImageFolder）

推荐目录结构：

```
data/
└── input_data/
    ├── COVID/
    ├── NORMAL/
    └── Viral_Pneumonia/
```

说明：
- 类别名以目录名为准（`ImageFolder` 会按字母序映射 class_id）
- 若你论文中固定了 label 映射，建议在实验输出里记录 class_to_idx（见教程的“实验记录”章节）

---

## 3. 启动训练（YAML 配置入口，推荐）

进入 `src/` 运行：

```bash
cd src
python train.py --config configs/experiments/unified_budget_targeted.yaml
```

你也可以临时覆盖参数（不改 yaml 文件）：

```bash
python train.py --config configs/experiments/unified_budget_targeted.yaml training.epochs=30
```

---

## 4. 输出你应该看到什么

训练完成后，通常会在 `output.save_dir`（默认 `./experiments`）下生成：

- **配置快照**：用于实验复现与审计
- **epoch 指标记录**：`train_loss/train_acc/val_loss/val_acc/lr/...`
- **进化记录**：连接稀疏度、Filter 稀疏度、被动死亡数量等（若启用）
- **可视化图**：loss/acc 曲线、稀疏度曲线等（若启用）

如果你要做论文实验，建议把“每次实验的 config + summary + 图表”一起归档。


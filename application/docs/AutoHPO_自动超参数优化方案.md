# AutoHPO：自动超参数优化方案

> 状态：**已实施**
> 创建日期：2026-02-13

---

## 1. 问题背景

当前项目中，三种进化策略（神经元级、连接级、统一级）各有多个超参数需要通过实验确定最优值。现有工作流程为：

```
手动修改配置 → 启动训练 → 等待完成（数小时）→ 查看结果 → 再次手动修改 → ...
```

**核心痛点**：
- 人工反复等待和调参，耗时巨大
- 凭经验调参，缺乏系统性，可能遗漏更优组合
- 论文需要消融实验的完整证据链，手动跑 N 组实验非常繁琐

**期望效果**：
```
定义搜索空间 + 设定实验次数 → 系统自动运行 → 自动分析 → 自动推荐下一组参数 → 循环
→ 最终输出最优参数 + 全部实验对比报告
```

---

## 2. 方案选型：基于 Optuna 的贝叶斯优化

### 2.1 为什么选 Optuna

| 对比维度 | 网格搜索 | 随机搜索 | Optuna (TPE) |
|---------|---------|---------|-------------|
| 效率 | 极低（指数爆炸） | 中等 | **高**（用历史结果指导采样） |
| 20次实验能覆盖的空间 | 极小 | 随机 | **集中在高潜力区域** |
| 提前终止差实验 | ❌ | ❌ | **✅ MedianPruner** |
| 多目标优化 | ❌ | ❌ | **✅ Pareto 前沿** |
| 断点续跑 | 需自行实现 | 需自行实现 | **✅ SQLite 原生支持** |
| 条件搜索空间 | 不支持 | 不支持 | **✅ 支持** |
| 外部依赖 | 无 | 无 | `pip install optuna`（轻量） |

### 2.2 与现有基建的契合度

| 现有能力 | AutoHPO 如何复用 |
|---------|----------------|
| `ConfigLoader.load()` + `_apply_overrides()` | Optuna 推荐的参数直接作为 overrides 注入 |
| `train.py` 的 `main()` 训练流程 | 提取为 `run_single_trial()` 函数，在子进程中调用 |
| `summary.json` + `training_log.csv` | 训练完成后自动读取作为 trial 结果 |
| `experiments/` 目录结构 | 每个 trial 自动生成独立实验目录 |
| 配置快照 `config.json` | 完整记录每个 trial 的参数组合，可复现 |

---

## 3. 总体架构

```
┌────────────────────────────────────────────────────┐
│                  auto_hpo.py (调度器)               │
│                                                    │
│  ┌──────────┐    ┌──────────┐    ┌──────────────┐  │
│  │ 搜索空间  │───▶│  Optuna  │───▶│ 参数推荐     │  │
│  │ 定义      │    │  Study   │    │ (TPE采样)    │  │
│  └──────────┘    └────┬─────┘    └──────┬───────┘  │
│                       │                 │          │
│                       ▼                 ▼          │
│               ┌──────────────────────────────┐     │
│               │    run_single_trial()         │     │
│               │    (子进程执行训练)            │     │
│               │                              │     │
│               │  1. ConfigLoader.load(base)   │     │
│               │  2. apply_overrides(params)   │     │
│               │  3. train.main(config)        │     │
│               │  4. 读取 summary.json         │     │
│               │  5. 返回目标指标              │     │
│               └──────────────┬───────────────┘     │
│                              │                     │
│                              ▼                     │
│               ┌──────────────────────────────┐     │
│               │   结果收集 + 历史更新          │     │
│               │   → Optuna 更新代理模型       │     │
│               │   → 推荐下一组参数            │     │
│               └──────────────────────────────┘     │
│                                                    │
│  ┌──────────────────────────────────────────────┐  │
│  │  最终输出：                                    │  │
│  │  - best_params.yaml （最优参数配置）           │  │
│  │  - hpo_report.md   （全部 trial 对比报告）     │  │
│  │  - study.db        （Optuna 数据库，可续跑）   │  │
│  └──────────────────────────────────────────────┘  │
└────────────────────────────────────────────────────┘
```

---

## 4. 搜索空间设计

### 4.1 统一进化策略（主要关注）

```yaml
# 搜索空间定义文件：configs/hpo/unified_search_space.yaml

search_space:
  # 定向灭活核心参数
  evolution.budget_targeted.target_filter_ratio:
    type: float
    low: 0.0        # 0 = 消融对照组（纯连接剪枝）
    high: 0.15
    step: 0.01       # 可选：离散步长

  evolution.budget_targeted.target_prune_intensity:
    type: float
    low: 0.7
    high: 1.0

  # 连接级进化参数
  evolution.pruning.connection_ratio:
    type: float
    low: 0.05
    high: 0.20

  evolution.growth.connection_ratio:
    type: float
    low: 0.02
    high: 0.10

  # Filter 生长参数
  evolution.growth.filter_ratio:
    type: float
    low: 0.02
    high: 0.10

  # 学习率
  training.optimizer.lr:
    type: log_float   # 对数均匀采样
    low: 0.0001
    high: 0.01

# 条件搜索空间（当 target_filter_ratio=0 时不搜索 intensity）
conditions:
  evolution.budget_targeted.target_prune_intensity:
    depends_on: evolution.budget_targeted.target_filter_ratio
    condition: "> 0"
```

#### 批次自适应搜索空间

`tools/auto_hpo.py` 会在加载搜索空间时读取 `base_config`（加上 `fixed_overrides`），计算

```
batch_scale = (batch_size × grad_accum_steps) / reference_batch
lr_scale = batch_scale ** batch_scaling.lr_power
```

随后把 `training.optimizer.lr` 的 `low/high/step` 乘以 `lr_scale`，从而保证在大 batch 或梯度累积场景下仍可沿用针对 `reference_batch` 拟合出的学习率区间。若要使用手动区间，只需在基配置中将 `training.batch_scaling.enabled` 设为 `false`。

### 4.2 连接级进化策略

```yaml
search_space:
  evolution.pruning.connection_ratio:
    type: float
    low: 0.05
    high: 0.25

  evolution.growth.connection_ratio:
    type: float
    low: 0.01
    high: 0.15

  training.optimizer.lr:
    type: log_float
    low: 0.0001
    high: 0.01
```

### 4.3 神经元级进化策略

```yaml
search_space:
  evolution.pruning.filter_ratio:
    type: float
    low: 0.01
    high: 0.10

  evolution.growth.filter_ratio:
    type: float
    low: 0.02
    high: 0.10

  training.optimizer.lr:
    type: log_float
    low: 0.0001
    high: 0.01
```

---

## 5. 优化目标

### 5.1 单目标模式（默认）

```python
# 最大化验证集准确率
objective = "maximize val_acc"
```

### 5.2 多目标模式（可选）

```python
# 同时优化准确率和压缩率（Pareto 前沿）
objectives = [
    "maximize val_acc",            # 准确率越高越好
    "maximize filter_sparsity",    # Filter 稀疏度越高 = 压缩越好
]
```

多目标模式输出 Pareto 前沿上的所有非支配解，用户自行选择平衡点。

### 5.3 提前终止策略

```python
# 使用 Optuna 的 MedianPruner
# 如果当前 trial 在 epoch 30 时的 val_acc 低于已完成 trial 中位数
# → 提前终止该 trial，节省时间
pruner = optuna.pruners.MedianPruner(
    n_startup_trials=3,    # 前 3 次不剪枝（收集基线）
    n_warmup_steps=20,     # 前 20 epoch 不剪枝（等 warmup 结束）
    interval_steps=5,      # 每 5 个 epoch 检查一次
)
```

---

## 6. 核心实现计划

### 6.1 新增文件

```
src/
├── tools/
│   └── auto_hpo.py            # 主脚本（约 300 行）
├── configs/
│   └── hpo/                   # HPO 搜索空间配置目录
│       ├── unified_search_space.yaml
│       ├── connection_search_space.yaml
│       └── neuron_search_space.yaml
```

### 6.2 需要改动的现有文件

| 文件 | 改动内容 | 改动量 |
|-----|---------|-------|
| `src/train.py` | 提取 `main()` 中的核心逻辑为 `run_training(config) -> dict`，使其可被外部调用。`main()` 改为调用 `run_training()`。 | ~30行 |
| `requirements.txt` | 添加 `optuna>=3.0` | 1行 |

**关键设计**：`train.py` 的改动是纯重构（提取函数），不改变任何训练逻辑。

### 6.3 `auto_hpo.py` 关键伪代码

```python
"""
自动超参数优化 (AutoHPO)

使用方式:
  # 基本用法：30 次自动调参
  python -m tools.auto_hpo \
      --base-config configs/experiments/unified_budget_targeted.yaml \
      --search-space configs/hpo/unified_search_space.yaml \
      --n-trials 30

  # 多目标优化
  python -m tools.auto_hpo \
      --base-config configs/experiments/unified_budget_targeted.yaml \
      --search-space configs/hpo/unified_search_space.yaml \
      --n-trials 30 \
      --objectives val_acc filter_sparsity

  # 续跑之前的 study
  python -m tools.auto_hpo \
      --resume experiments/hpo_study_20260213/study.db \
      --n-trials 20
"""

import optuna
import subprocess
import json
import yaml
from pathlib import Path


def load_search_space(path: str) -> dict:
    """从 YAML 加载搜索空间定义"""
    with open(path) as f:
        return yaml.safe_load(f)


def suggest_params(trial: optuna.Trial, search_space: dict) -> dict:
    """根据搜索空间定义，让 Optuna 推荐一组参数"""
    params = {}
    for key, spec in search_space['search_space'].items():
        if spec['type'] == 'float':
            params[key] = trial.suggest_float(key, spec['low'], spec['high'])
        elif spec['type'] == 'log_float':
            params[key] = trial.suggest_float(key, spec['low'], spec['high'], log=True)
        elif spec['type'] == 'int':
            params[key] = trial.suggest_int(key, spec['low'], spec['high'])
        elif spec['type'] == 'categorical':
            params[key] = trial.suggest_categorical(key, spec['choices'])

    # 处理条件搜索空间
    conditions = search_space.get('conditions', {})
    for key, cond in conditions.items():
        dep_key = cond['depends_on']
        dep_val = params.get(dep_key, 0)
        if cond['condition'] == '> 0' and dep_val <= 0:
            # 依赖参数为 0，跳过该参数（使用默认值）
            params.pop(key, None)

    return params


def run_single_trial(base_config_path: str, overrides: dict,
                     trial_name: str, output_dir: str) -> dict:
    """
    在独立子进程中运行一次训练

    使用子进程的原因：
    1. GPU 显存隔离——训练完成后彻底释放
    2. 异常隔离——单次训练崩溃不影响整体 HPO
    3. 可准确测量每次训练的独立耗时
    """
    # 构建命令行参数
    cmd = [
        'python', 'src/train.py',
        '--config', base_config_path,
        '--name', trial_name,
        '--output-dir', output_dir,
    ]

    # 将 Optuna 推荐的参数转为覆盖参数
    for key, value in overrides.items():
        cmd.append(f'{key}={value}')

    # 执行训练
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_ROOT)

    if result.returncode != 0:
        raise RuntimeError(f"Training failed: {result.stderr[-500:]}")

    # 读取实验结果
    exp_dir = Path(output_dir) / trial_name
    summary_path = exp_dir / 'summary.json'
    if summary_path.exists():
        with open(summary_path) as f:
            return json.load(f)

    # 如果没有 summary.json，尝试从其他来源获取结果
    # ...（回退逻辑）
    return {}


def objective(trial: optuna.Trial) -> float:
    """Optuna 目标函数"""
    # 1. 推荐参数
    params = suggest_params(trial, SEARCH_SPACE)

    # 2. 生成唯一实验名
    trial_name = f"hpo_trial_{trial.number:03d}"

    # 3. 执行训练
    try:
        result = run_single_trial(
            BASE_CONFIG, params, trial_name, HPO_OUTPUT_DIR
        )
    except RuntimeError as e:
        print(f"  [FAILED] Trial {trial.number}: {e}")
        return float('-inf')  # 失败的 trial

    # 4. 提取目标指标
    val_acc = result.get('best_val_acc', 0.0)

    # 5.（可选）向 Optuna 报告中间结果，支持提前终止
    # 需要修改 train.py 支持 epoch-level 回调
    # trial.report(val_acc, epoch)
    # if trial.should_prune():
    #     raise optuna.TrialPruned()

    print(f"  [DONE] Trial {trial.number}: val_acc={val_acc:.2f}%, params={params}")
    return val_acc


def generate_report(study: optuna.Study, output_dir: str):
    """生成 HPO 报告"""
    report_path = Path(output_dir) / 'hpo_report.md'

    lines = [
        "# AutoHPO 实验报告",
        f"\n总 Trial 数: {len(study.trials)}",
        f"最优 val_acc: {study.best_value:.2f}%",
        f"\n## 最优参数\n",
    ]

    for key, value in study.best_params.items():
        lines.append(f"- `{key}`: {value}")

    lines.append("\n## 全部 Trial 排名\n")
    lines.append("| Rank | Trial | val_acc | 关键参数 |")
    lines.append("|------|-------|---------|---------|")

    sorted_trials = sorted(study.trials, key=lambda t: t.value or 0, reverse=True)
    for rank, trial in enumerate(sorted_trials, 1):
        if trial.value is not None:
            params_str = ", ".join(f"{k.split('.')[-1]}={v:.3f}"
                                   for k, v in trial.params.items())
            lines.append(f"| {rank} | #{trial.number} | {trial.value:.2f}% | {params_str} |")

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))

    # 保存最优参数为可直接使用的 YAML 配置
    best_config_path = Path(output_dir) / 'best_params.yaml'
    # ... 将 study.best_params 写为 YAML 覆盖文件


def main():
    """主函数"""
    args = parse_args()

    # 加载搜索空间
    search_space = load_search_space(args.search_space)

    # 创建/恢复 Study
    storage = f"sqlite:///{args.output_dir}/study.db"
    study = optuna.create_study(
        study_name=args.study_name or "lnn_hpo",
        direction="maximize",         # 最大化 val_acc
        storage=storage,
        load_if_exists=True,           # 支持断点续跑
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=3,
            n_warmup_steps=20,
        ),
    )

    print(f"[AutoHPO] 开始自动超参数优化")
    print(f"  搜索空间: {args.search_space}")
    print(f"  基础配置: {args.base_config}")
    print(f"  总 Trial 数: {args.n_trials}")
    print(f"  已完成: {len(study.trials)} trials")
    print(f"  Study 存储: {storage}")

    # 执行优化
    study.optimize(objective, n_trials=args.n_trials)

    # 生成报告
    generate_report(study, args.output_dir)

    print(f"\n{'='*60}")
    print(f"  AutoHPO 完成！")
    print(f"  最优 val_acc: {study.best_value:.2f}%")
    print(f"  最优参数: {study.best_params}")
    print(f"  报告: {args.output_dir}/hpo_report.md")
    print(f"  最优配置: {args.output_dir}/best_params.yaml")
    print(f"{'='*60}")
```

---

## 7. 使用流程

### 7.1 基本用法

```bash
# 第一步：确认搜索空间（查看/修改 YAML）
cat configs/hpo/unified_search_space.yaml

# 第二步：启动自动优化（30 次实验）
python -m tools.auto_hpo \
    --base-config configs/experiments/unified_budget_targeted.yaml \
    --search-space configs/hpo/unified_search_space.yaml \
    --n-trials 30 \
    --output-dir experiments/hpo_unified

# 第三步：（可选）中途查看进度
#   - 实验结果实时写入 experiments/hpo_unified/study.db
#   - 可用 optuna-dashboard（可视化工具）实时查看

# 第四步：查看最终结果
cat experiments/hpo_unified/hpo_report.md
cat experiments/hpo_unified/best_params.yaml
```

### 7.2 断点续跑

```bash
# 中途中断后，重新运行会自动恢复之前的进度
python -m tools.auto_hpo \
    --base-config configs/experiments/unified_budget_targeted.yaml \
    --search-space configs/hpo/unified_search_space.yaml \
    --n-trials 20 \                    # 在已有基础上再跑 20 次
    --output-dir experiments/hpo_unified  # 同一目录
```

### 7.3 多目标优化

```bash
# 同时优化准确率和压缩率
python -m tools.auto_hpo \
    --base-config configs/experiments/unified_budget_targeted.yaml \
    --search-space configs/hpo/unified_search_space.yaml \
    --n-trials 30 \
    --objectives val_acc filter_sparsity \
    --output-dir experiments/hpo_pareto
```

### 7.4 使用最优配置跑正式训练

```bash
# AutoHPO 输出的 best_params.yaml 可直接作为配置覆盖
python src/train.py \
    --config configs/experiments/unified_budget_targeted.yaml \
    $(cat experiments/hpo_unified/best_params.yaml | python -c "
import sys, yaml
d = yaml.safe_load(sys.stdin)
for k, v in d.items():
    print(f'{k}={v}')
")
```

---

## 8. 对现有代码的改动（最小化）

### 8.1 train.py 重构

**目标**：将 `main()` 中的训练逻辑提取为可复用的 `run_training(config) -> dict`。

**改动要点**：

```python
# 改动前（当前）
def main():
    args = parse_args()
    config = build_config(args)
    # ... 100+ 行训练逻辑 ...

# 改动后
def run_training(config: dict) -> dict:
    """
    执行一次完整训练，返回结果摘要。
    
    可被 main() 调用，也可被 auto_hpo.py 调用。
    
    Returns:
        {
            'best_val_acc': float,
            'final_val_acc': float,
            'best_epoch': int,
            'final_connection_sparsity': float,
            'final_filter_sparsity': float,
            'total_passive_deaths': int,
            'training_time_seconds': float,
        }
    """
    # ... 从 main() 提取的训练逻辑（不变） ...

def main():
    args = parse_args()
    config = build_config(args)
    # ... 验证、dry-run 等不变 ...
    result = run_training(config)
    # ... 输出不变 ...
```

这是**纯重构**——将已有代码移入一个新函数，不改变任何行为。

### 8.2 summary.json 写入

确保训练结束时写入 `summary.json`（如果现有 `ExperimentLogger` 已经写入，则无需改动）。AutoHPO 只需要从中读取：

```json
{
  "best_val_acc": 92.5,
  "final_val_acc": 91.8,
  "best_epoch": 85,
  "final_connection_sparsity": 0.45,
  "final_filter_sparsity": 0.12,
  "total_passive_deaths": 37,
  "training_time_seconds": 3600
}
```

### 8.3 依赖添加

```
# requirements.txt 新增
optuna>=3.0
```

---

## 9. 关键设计决策

### 9.1 为什么用子进程而不是直接函数调用

| 维度 | 函数调用 | 子进程 |
|------|---------|-------|
| GPU 显存释放 | ❌ PyTorch 不保证释放 | ✅ 进程结束后 OS 回收 |
| 异常隔离 | ❌ 一次 OOM 整体崩溃 | ✅ 单次失败不影响调度器 |
| 代码侵入性 | 高（需 import train 模块） | **低（只调用 CLI）** |
| 开销 | 低 | 中等（启动进程约 2-3 秒） |

对于每次训练数十分钟的场景，2-3 秒的进程启动开销可忽略。

### 9.2 为什么搜索空间用 YAML 而不是硬编码

- **灵活性**：用户可以根据实验阶段随时修改搜索范围
- **复用性**：不同策略各自有独立的搜索空间文件
- **可读性**：YAML 比 Python 代码更直观

### 9.3 MedianPruner 的节省效果估算

假设 30 次 trial、每次 100 epoch（约 60 分钟）：
- 无剪枝：30 × 60 = **1800 分钟**（30 小时）
- 有 MedianPruner（约 40% 的 trial 在 30 epoch 被终止）：
  - 18 次完成 × 60 分 + 12 次终止 × 18 分 ≈ **1296 分钟**（21.6 小时）
  - **节省约 8.4 小时**

---

## 10. 并行执行支持

### 10.1 跨策略并行（多 GPU）

三种进化策略的 HPO 完全独立，天然适合多卡并行：

```bash
# GPU 0：神经元级进化
python -m tools.auto_hpo --search-space configs/hpo/neuron_search_space.yaml --gpu-id 0 --n-trials 20
# GPU 1：连接级进化
python -m tools.auto_hpo --search-space configs/hpo/connection_search_space.yaml --gpu-id 1 --n-trials 20
# GPU 2：统一进化
python -m tools.auto_hpo --search-space configs/hpo/unified_search_space.yaml --gpu-id 2 --n-trials 30
```

### 10.2 单卡自动排队

单卡场景下，三种策略串行排队，全程无人值守：

```bash
python -m tools.auto_hpo --search-space configs/hpo/neuron_search_space.yaml --n-trials 20 && \
python -m tools.auto_hpo --search-space configs/hpo/connection_search_space.yaml --n-trials 20 && \
python -m tools.auto_hpo --search-space configs/hpo/unified_search_space.yaml --n-trials 30
```

### 10.3 策略内多 Worker 并行（大显存 / 多卡）

同一个 Study 可由多个 worker 并发处理不同 trial（Optuna SQLite 自动协调）：

```bash
python -m tools.auto_hpo --study-name unified --gpu-id 0 --n-trials 15 &
python -m tools.auto_hpo --study-name unified --gpu-id 1 --n-trials 15 &
```

---

## 11. 风险与缓解

| 风险 | 缓解措施 |
|------|---------|
| 长时间运行中断（停电、系统重启） | Optuna SQLite 自动持久化，断点续跑 |
| GPU 显存泄漏导致后续 trial OOM | 子进程隔离，每次训练独立进程 |
| 搜索空间设置不合理（范围太大/太小） | 先跑 5 次随机 trial 观察分布，再调整 |
| 训练数据划分不一致导致结果不可比 | 固定 seed，所有 trial 使用相同的数据划分 |
| Optuna 推荐的参数组合不合法 | `ConfigValidator` 在训练前验证配置 |

---

## 12. 实施计划（已完成 ✅）

| 步骤 | 内容 | 预计工作量 |
|------|------|-----------|
| 1 | `pip install optuna`，验证兼容性 | 5 分钟 |
| 2 | 重构 `train.py`：提取 `run_training()` + 确保写入 `summary.json` | 30 分钟 |
| 3 | 编写 `auto_hpo.py` 主脚本 | 2-3 小时 |
| 4 | 编写 3 个搜索空间 YAML | 30 分钟 |
| 5 | 端到端测试（2-3 次快速 trial） | 1 小时 |
| 6 | 编写使用文档 | 30 分钟 |
| **合计** | | **约 5 小时** |

---

## 13. 审阅检查清单

请确认以下事项后决定是否实施：

- [ ] 是否同意使用 Optuna 作为外部依赖？
- [ ] 搜索空间设计是否覆盖了你关心的超参数？是否有遗漏或需要删减的参数？
- [ ] 优化目标是只关注 `val_acc`（单目标），还是需要同时考虑压缩率（多目标）？
- [ ] 提前终止策略（MedianPruner）是否可接受？（可能会让一些"慢热型"配置被过早淘汰）
- [ ] `train.py` 的重构（提取 `run_training()` 函数）是否可接受？
- [ ] 默认搜索 30 次 trial，这个数量是否合适？

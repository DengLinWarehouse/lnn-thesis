# 自动超参数优化 AutoHPO

动态物理剪枝的超参数强耦合：剪枝率、生长率、warmup、学习率、目标 Filter 比例会共同影响准确率、压缩率和稳定性。因此本仓库保留 AutoHPO 作为核心能力。

## 为什么需要 AutoHPO

手工调参的问题：

- 剪枝和生长之间存在动态平衡；
- 不同模型和数据集的安全剪枝率差异很大；
- DPPHybrid 的预算化定向灭活有多个互相影响的参数；
- 失败 trial 也有研究价值，需要可追溯记录。

## 搜索目标

默认目标是最大化验证准确率：

```yaml
study:
  direction: maximize
  metric: best_val_acc
```

但正式研究中建议同时记录：

- best / final accuracy；
- connection sparsity；
- filter sparsity；
- passive deaths；
- latency / FPS；
- model size / effective connections。

## 搜索空间设计

### Filter 级

重点搜索：

- `evolution.pruning.filter_ratio`
- `evolution.growth.filter_ratio`
- `training.optimizer.lr`

### Connection 级

重点搜索：

- `evolution.pruning.connection_ratio`
- `evolution.growth.connection_ratio`
- `training.optimizer.lr`

### DPPHybrid + Budget-targeted

重点搜索：

- `evolution.budget_targeted.target_filter_ratio`
- `evolution.budget_targeted.target_prune_intensity`
- `evolution.pruning.connection_ratio`
- `evolution.growth.connection_ratio`
- `evolution.growth.filter_ratio`
- `training.optimizer.lr`

## 核心 API

```python
from dynamic_physical_pruning.hpo import run_hpo


def objective(overrides, trial):
    # 这里由使用方接入自己的训练入口。
    # overrides 是形如 {'training.optimizer.lr': 0.001} 的扁平覆盖字典。
    score = train_once(overrides)
    return score

study = run_hpo(
    search_space="configs/hpo/dpp_hybrid_search_space.yaml",
    objective_fn=objective,
    n_trials=30,
)
```

`run_hpo` 默认保持旧版 `objective(overrides, trial)` 兼容。需要完整配置时可使用：

```python
run_hpo(..., objective_input="effective_config")  # objective(effective_config, trial)
run_hpo(..., objective_input="context")           # objective(HPOTrialContext, trial)
```

当 objective 返回字典时，`study.metric` 指定的字段会作为 Optuna 优化值，其余指标会写入 trial 审计产物。

## base_config 与 trial 配置

搜索空间中的 `base_config` 会被核心库消费：

1. 先通过 `ConfigLoader` 加载基础配置，并处理 `_base_` 继承；
2. 再应用 Optuna 采样出的点路径 overrides；
3. 如果配置了 `trial.epochs_per_trial`，则覆盖 `training.epochs`；
4. 最终得到 `effective_config.yaml`，并写入每个 trial 的审计目录。

如果 `parameters` 同时搜索 `training.epochs`，又配置了 `trial.epochs_per_trial`，会被视为冲突。这样做是为了避免一个 trial 的训练轮数有两个来源，导致结果无法审计。

`trial.timeout_per_trial` 当前是协作式字段：它会写入 `HPOTrialContext` 和报告，但不会默认强制 kill 训练进程。强制中断 GPU 训练容易留下不一致资源状态，应由调用方训练循环或后续子进程执行模式处理。

## 断点续跑

搜索空间可以配置 Optuna storage：

```yaml
study:
  storage: sqlite:///experiments/hpo_dpp_hybrid/study.db
```

注意：`n_trials=30` 表示本次新增 30 个 trial，不是总 trial 数跑到 30。

## 报告产物

`run_hpo` 会写出：

- `hpo_summary.json`：study 总览、最佳 trial、trial 状态统计和搜索空间；
- `hpo_report.md`：面向阅读的 Markdown 报告；
- `trials.jsonl`：每行一个 trial 摘要，便于脚本二次处理；
- `trials/trial_0000/overrides.json`：采样出的点路径参数；
- `trials/trial_0000/effective_config.yaml`：合并后的完整 trial 配置；
- `trials/trial_0000/config_diff.json`：相对 base config 的差异；
- `trials/trial_0000/validation.json`：ConfigValidator 的 errors/warnings/infos；
- `trials/trial_0000/result.json`：trial value、metrics、状态、失败原因和产物路径。

完整配置默认保存为文件路径，不直接塞进 Optuna user_attrs，避免长期 SQLite storage 膨胀。

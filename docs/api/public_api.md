# Public API

## 核心层

```python
from dynamic_physical_pruning import (
    DPPUnitConv2d,
    DPPConnectionConv2d,
    DPPHybridConv2d,
    DPPUnitLinear,
    DPPConnectionLinear,
    DPPHybridLinear,
)
```

## 参考网络

```python
from dynamic_physical_pruning import (
    DPPUnitResNet50,
    DPPConnectionResNet50,
    DPPHybridResNet50,
)
```

## 调度与训练

```python
from dynamic_physical_pruning import (
    AdaptiveEvolutionScheduler,
    EvolutionManager,
    EvolutionRates,
    DynamicPruningTrainer,
    EvolutionDataCollector,
)
```

## 配置

```python
from dynamic_physical_pruning import ConfigLoader, ConfigValidator, get_default_config, parse_overrides

# ConfigLoader() 默认定位仓库内置 configs/base/default.yaml；外部项目也可显式传入自己的配置目录。
default_config = get_default_config()
loader = ConfigLoader(config_dir="configs")
config = loader.load("experiments/dpp_hybrid_budget_targeted.yaml")
ConfigValidator().validate(config)
```

## AutoHPO

```python
from dynamic_physical_pruning import (
    HPOTrialContext,
    HPOSchemaIssue,
    load_search_space,
    validate_search_space,
    suggest_parameters,
    run_hpo,
    write_hpo_report,
)
```

推荐普通用户直接使用 `run_hpo()`：

```python
def objective(overrides, trial):
    return train_once(overrides)

study = run_hpo(
    search_space="configs/hpo/dpp_hybrid_search_space.yaml",
    objective_fn=objective,
    n_trials=30,
)
```

高级用法：

- `validate_search_space()`：正式启动 HPO 前预检 YAML schema。
- `objective_input="effective_config"`：让 objective 接收合并后的完整配置。
- `objective_input="context"`：让 objective 接收 `HPOTrialContext`，可访问 trial 审计目录、metric、timeout 等信息。
- `write_hpo_report()`：自定义流程结束后复用 JSON/Markdown 报告生成。

`run_hpo()` 会写出 `hpo_summary.json`、`hpo_report.md`、`trials.jsonl` 以及每个 trial 的 `overrides.json`、`effective_config.yaml`、`validation.json` 和 `result.json`。

参见 `docs/concepts/auto_hpo.md`。

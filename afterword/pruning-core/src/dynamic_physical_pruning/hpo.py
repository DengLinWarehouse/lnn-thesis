# -*- coding: utf-8 -*-
"""AutoHPO：动态物理剪枝的模型无关超参数搜索工具。

该模块只负责解析搜索空间、建议参数和生成可审计报告；实际训练函数由调用方
注入，避免把核心库绑定到某个数据集、训练入口或论文工程目录。
"""

from __future__ import annotations

import copy
import json
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

from .config_loader import ConfigLoader
from .config_utils import config_diff, flatten_config, get_key_hyperparameters
from .config_validator import ConfigValidator, ValidationLevel, ValidationResult

try:
    import optuna
    from optuna.pruners import MedianPruner
except ImportError:  # pragma: no cover - 由运行环境决定
    optuna = None
    MedianPruner = None

ObjectiveFn = Callable[[Any, "optuna.Trial"], Any]


@dataclass(frozen=True)
class HPOSchemaIssue:
    """HPO 搜索空间校验结果。

    使用结构化 issue 而不是直接拼接文本，是为了让报告和测试能稳定定位
    哪个字段破坏了搜索空间语义。
    """

    level: str
    path: str
    message: str
    suggestion: str = ""


@dataclass(frozen=True)
class HPOTrialContext:
    """传给高级 objective 的完整 trial 上下文。

    旧版 objective 只需要 overrides；复杂训练入口通常还需要完整配置、审计目录
    和 trial 级控制字段，因此用独立 context 避免继续扩大回调参数数量。
    """

    overrides: Dict[str, Any]
    effective_config: Optional[Dict[str, Any]]
    trial_dir: Path
    metric: Optional[str]
    epochs_per_trial: Optional[int]
    timeout_per_trial: Optional[float]
    validation_results: List[ValidationResult]


class HPOValidationError(ValueError):
    """HPO trial 配置无效。"""


class HPOObjectiveError(RuntimeError):
    """objective 返回值无法转换为 Optuna 目标值。"""


def load_search_space(path: str | Path) -> Dict[str, Any]:
    """加载 HPO 搜索空间 YAML。"""
    with open(path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f) or {}
    if "parameters" not in config:
        raise ValueError("搜索空间缺少 parameters 字段")
    return config


def validate_search_space(
    search_space: Dict[str, Any],
    *,
    strict: bool = True,
    base_config: Optional[Dict[str, Any]] = None,
) -> List[HPOSchemaIssue]:
    """校验 HPO 搜索空间结构。

    HPO 往往一次运行多个 trial，YAML 拼写错误如果等到训练中途才暴露，会浪费
    大量计算资源；因此在创建 study 前先做轻量 schema 校验。
    """
    issues: List[HPOSchemaIssue] = []
    allowed_top = {"study", "base_config", "output_dir", "trial", "parameters"}

    if not isinstance(search_space, dict):
        return [HPOSchemaIssue("error", "", "搜索空间必须是字典")]

    for key in search_space:
        if key not in allowed_top:
            level = "error" if strict else "warning"
            issues.append(HPOSchemaIssue(level, key, "未知的顶层字段", "请检查字段名或关闭 strict_search_space"))

    parameters = search_space.get("parameters")
    if not isinstance(parameters, dict) or not parameters:
        issues.append(HPOSchemaIssue("error", "parameters", "parameters 必须是非空字典"))
    else:
        issues.extend(_validate_parameter_specs(parameters))

    study_cfg = search_space.get("study", {})
    if study_cfg is not None and not isinstance(study_cfg, dict):
        issues.append(HPOSchemaIssue("error", "study", "study 必须是字典"))
    elif isinstance(study_cfg, dict):
        direction = study_cfg.get("direction")
        if direction is not None and direction not in {"maximize", "minimize"}:
            issues.append(HPOSchemaIssue("error", "study.direction", "direction 只能是 maximize 或 minimize"))
        for key in ["name", "metric", "storage"]:
            value = study_cfg.get(key)
            if value is not None and not isinstance(value, str):
                issues.append(HPOSchemaIssue("error", f"study.{key}", f"{key} 必须是字符串或 null"))
        metric = study_cfg.get("metric")
        if isinstance(metric, str) and not metric.strip():
            issues.append(HPOSchemaIssue("error", "study.metric", "metric 不能为空字符串"))

    for key in ["base_config", "output_dir"]:
        value = search_space.get(key)
        if value is not None and not isinstance(value, str):
            issues.append(HPOSchemaIssue("error", key, f"{key} 必须是字符串"))

    trial_cfg = search_space.get("trial", {})
    if trial_cfg is not None and not isinstance(trial_cfg, dict):
        issues.append(HPOSchemaIssue("error", "trial", "trial 必须是字典"))
    elif isinstance(trial_cfg, dict):
        issues.extend(_validate_trial_config(trial_cfg, parameters if isinstance(parameters, dict) else {}))

    if base_config is not None and isinstance(parameters, dict):
        issues.extend(_validate_parameter_paths(parameters, base_config, strict=strict))

    return issues


def suggest_parameters(trial: "optuna.Trial", parameters: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """根据 YAML 参数定义生成一组 trial 参数。"""
    suggested: Dict[str, Any] = {}
    for name, spec in parameters.items():
        param_type = spec.get("type", "float")
        if param_type == "float":
            suggested[name] = trial.suggest_float(name, spec["low"], spec["high"], step=spec.get("step"))
        elif param_type == "log_float":
            suggested[name] = trial.suggest_float(name, spec["low"], spec["high"], log=True)
        elif param_type == "int":
            suggested[name] = trial.suggest_int(name, spec["low"], spec["high"], step=spec.get("step", 1))
        elif param_type == "categorical":
            suggested[name] = trial.suggest_categorical(name, spec["choices"])
        else:
            raise ValueError(f"不支持的参数类型: {param_type} ({name})")
    return suggested


def run_hpo(
    search_space: str | Path | Dict[str, Any],
    objective_fn: ObjectiveFn,
    n_trials: int = 30,
    output_dir: str | Path | None = None,
    study_name: Optional[str] = None,
    storage: Optional[str] = None,
    load_if_exists: bool = True,
    objective_input: str = "overrides",
    validate_config: bool = True,
    strict_config_validation: bool = False,
    strict_search_space: bool = True,
    config_dir: str | Path | None = None,
    store_effective_config_in_attrs: bool = False,
    catch: tuple[type[Exception], ...] = (),
) -> "optuna.Study":
    """运行 Optuna 搜索。

    Args:
        search_space: YAML 路径或已解析字典。
        objective_fn: 训练回调。默认输入为 suggested overrides 与 trial，返回目标指标。
        n_trials: 本次新增 trial 数量，不是 study 总 trial 数。
        output_dir: 报告输出目录。
        study_name: 覆盖 YAML 中的 study.name。
        storage: 覆盖 YAML 中的 study.storage。
        load_if_exists: 是否复用已有 study。
        objective_input: `overrides`、`effective_config` 或 `context`。
        validate_config: 是否在 trial 前校验 effective_config。
        strict_config_validation: 是否把 warning 也视为 trial 失败。
        strict_search_space: 是否把未知路径/字段作为搜索空间错误。
        config_dir: search_space 为字典时用于解析 base_config 的配置目录。
        store_effective_config_in_attrs: 是否把完整配置写入 Optuna user_attrs。
        catch: 传给 Optuna 的异常捕获类型，用于允许失败 trial 后继续搜索。

    Returns:
        Optuna Study 对象。
    """
    if optuna is None:
        raise ImportError("AutoHPO 需要安装 optuna：pip install optuna")
    if objective_input not in {"overrides", "effective_config", "context"}:
        raise ValueError("objective_input 只能是 overrides、effective_config 或 context")

    config, search_space_path = _load_search_space_with_source(search_space)
    study_cfg = config.get("study", {}) or {}
    trial_cfg = config.get("trial", {}) or {}
    out_dir = Path(output_dir or config.get("output_dir", "experiments/hpo"))
    out_dir.mkdir(parents=True, exist_ok=True)

    loader = ConfigLoader(config_dir=str(config_dir) if config_dir is not None else None)
    base_config_path = _resolve_base_config_path(config.get("base_config"), search_space_path, loader)
    base_config = loader.load(str(base_config_path)) if base_config_path else None
    schema_issues = validate_search_space(config, strict=strict_search_space, base_config=base_config)
    _raise_schema_errors(schema_issues)
    if base_config_path is None and objective_input in {"effective_config", "context"}:
        raise ValueError("objective_input 使用 effective_config/context 时必须在搜索空间中提供 base_config")

    pruner = MedianPruner(
        n_startup_trials=trial_cfg.get("n_startup_trials", 5),
        n_warmup_steps=trial_cfg.get("n_warmup_steps", 3),
    )
    study = optuna.create_study(
        study_name=study_name or study_cfg.get("name", "dynamic_physical_pruning"),
        direction=study_cfg.get("direction", "maximize"),
        storage=storage if storage is not None else study_cfg.get("storage"),
        load_if_exists=load_if_exists,
        pruner=pruner,
    )

    run_meta = {
        "metric": study_cfg.get("metric"),
        "base_config": str(base_config_path) if base_config_path else None,
        "search_space": str(search_space_path) if search_space_path else None,
        "schema_issues": [_schema_issue_to_dict(issue) for issue in schema_issues],
    }

    def objective(trial: "optuna.Trial") -> float:
        overrides = suggest_parameters(trial, config["parameters"])
        trial_dir = out_dir / "trials" / f"trial_{trial.number:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)
        result_payload: Dict[str, Any] = {}

        try:
            prepared = _prepare_trial_config(
                loader=loader,
                base_config_path=base_config_path,
                base_config=base_config,
                overrides=overrides,
                trial_cfg=trial_cfg,
                study_name=study.study_name,
                trial_number=trial.number,
                metric=study_cfg.get("metric"),
                search_space_path=search_space_path,
            )
            effective_config = prepared["effective_config"]
            validation_results = _validate_effective_config(effective_config, validate_config)
            validation_payload = _split_validation_results(validation_results)
            audit_paths = _write_trial_audit_inputs(
                trial_dir=trial_dir,
                overrides=overrides,
                base_config=base_config,
                effective_config=effective_config,
                validation_payload=validation_payload,
            )
            _set_trial_attrs(
                trial,
                overrides=overrides,
                audit_paths=audit_paths,
                validation_payload=validation_payload,
                metric=study_cfg.get("metric"),
                trial_cfg=trial_cfg,
                base_config_path=base_config_path,
                effective_config=effective_config,
                store_effective_config_in_attrs=store_effective_config_in_attrs,
            )
            _fail_on_validation_errors(validation_payload, strict_config_validation)

            context = HPOTrialContext(
                overrides=overrides,
                effective_config=effective_config,
                trial_dir=trial_dir,
                metric=study_cfg.get("metric"),
                epochs_per_trial=trial_cfg.get("epochs_per_trial"),
                timeout_per_trial=trial_cfg.get("timeout_per_trial"),
                validation_results=validation_results,
            )
            objective_arg = _select_objective_arg(objective_input, context)
            raw_value = objective_fn(objective_arg, trial)
            value, metrics = _extract_objective_value(raw_value, study_cfg.get("metric"))
            trial.set_user_attr("metrics", metrics)

            result_payload = _trial_result_payload(
                trial=trial,
                state="COMPLETE",
                value=value,
                metric=study_cfg.get("metric"),
                metrics=metrics,
                overrides=overrides,
                audit_paths=audit_paths,
            )
            _write_json(trial_dir / "result.json", result_payload)
            _append_jsonl(out_dir / "trials.jsonl", result_payload)
            return value
        except Exception as exc:
            result_payload = _trial_result_payload(
                trial=trial,
                state="FAIL",
                value=None,
                metric=study_cfg.get("metric"),
                metrics={},
                overrides=overrides,
                audit_paths={"trial_dir": str(trial_dir)},
                fail_reason=f"{type(exc).__name__}: {exc}",
            )
            result_payload["traceback"] = traceback.format_exc()
            _write_json(trial_dir / "result.json", result_payload)
            _append_jsonl(out_dir / "trials.jsonl", result_payload)
            trial.set_user_attr("fail_reason", result_payload["fail_reason"])
            raise

    try:
        study.optimize(objective, n_trials=n_trials, catch=catch)
    finally:
        write_hpo_report(study, out_dir, config, audit_summary=run_meta)
    return study


def write_hpo_report(
    study: "optuna.Study",
    output_dir: str | Path,
    search_space: Dict[str, Any],
    audit_summary: Optional[Dict[str, Any]] = None,
) -> None:
    """写出 JSON 与 Markdown 报告，便于论文或实验台账审计。"""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    best_trial = _safe_best_trial(study)
    trial_summaries = [_frozen_trial_summary(trial) for trial in study.trials]
    state_counts = _trial_state_counts(study.trials)
    audit_summary = audit_summary or {}

    payload = {
        "study_name": study.study_name,
        "direction": study.direction.name,
        "metric": audit_summary.get("metric") or search_space.get("study", {}).get("metric"),
        "best_value": best_trial.value if best_trial else None,
        "best_params": best_trial.params if best_trial else {},
        "best_trial_number": best_trial.number if best_trial else None,
        "best_trial_audit_dir": best_trial.user_attrs.get("trial_dir") if best_trial else None,
        "n_trials": len(study.trials),
        "completed_trials": state_counts.get("COMPLETE", 0),
        "failed_trials": state_counts.get("FAIL", 0),
        "pruned_trials": state_counts.get("PRUNED", 0),
        "base_config": audit_summary.get("base_config"),
        "search_space_source": audit_summary.get("search_space"),
        "schema_issues": audit_summary.get("schema_issues", []),
        "trials": trial_summaries,
        "search_space": search_space,
    }
    _write_json(output / "hpo_summary.json", payload)

    lines = [
        f"# AutoHPO Report: {study.study_name}",
        "",
        "## Study",
        "",
        f"- Direction: `{payload['direction']}`",
        f"- Metric: `{payload['metric']}`",
        f"- Trials: `{payload['n_trials']}`",
        f"- Completed: `{payload['completed_trials']}`",
        f"- Failed: `{payload['failed_trials']}`",
        f"- Pruned: `{payload['pruned_trials']}`",
        f"- Base config: `{payload['base_config']}`",
        "",
        "## Best trial",
        "",
        f"- Number: `{payload['best_trial_number']}`",
        f"- Best value: `{payload['best_value']}`",
        f"- Audit dir: `{payload['best_trial_audit_dir']}`",
        "",
        "### Best parameters",
        "",
    ]
    if payload["best_params"]:
        for key, value in payload["best_params"].items():
            lines.append(f"- `{key}`: `{value}`")
    else:
        lines.append("- 无 COMPLETE trial。")

    lines.extend([
        "",
        "## Trial summary",
        "",
        "| Trial | State | Value | Audit path | Failure |",
        "| --- | --- | --- | --- | --- |",
    ])
    for item in trial_summaries:
        lines.append(
            f"| {item['number']} | {item['state']} | {item.get('value')} | "
            f"`{item.get('trial_dir')}` | {item.get('fail_reason') or ''} |"
        )

    lines.extend([
        "",
        "## Audit artifacts",
        "",
        "每个 trial 的审计目录包含 `overrides.json`、`effective_config.yaml`、",
        "`config_diff.json`、`validation.json` 和 `result.json`。",
    ])
    (output / "hpo_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _validate_parameter_specs(parameters: Dict[str, Any]) -> List[HPOSchemaIssue]:
    issues: List[HPOSchemaIssue] = []
    for name, spec in parameters.items():
        path = f"parameters.{name}"
        if not isinstance(name, str) or not name.strip():
            issues.append(HPOSchemaIssue("error", "parameters", "参数名必须是非空字符串"))
            continue
        if name.startswith(("study.", "trial.", "_meta.")) or name in {"parameters", "base_config", "output_dir"}:
            issues.append(HPOSchemaIssue("error", path, "参数路径不能覆盖 HPO 控制字段"))
        if not isinstance(spec, dict):
            issues.append(HPOSchemaIssue("error", path, "参数 spec 必须是字典"))
            continue

        param_type = spec.get("type", "float")
        if param_type not in {"float", "log_float", "int", "categorical"}:
            issues.append(HPOSchemaIssue("error", f"{path}.type", f"不支持的参数类型: {param_type}"))
            continue

        if param_type in {"float", "log_float"}:
            low, high = spec.get("low"), spec.get("high")
            if not _is_number(low) or not _is_number(high):
                issues.append(HPOSchemaIssue("error", path, "float/log_float 必须提供数值 low/high"))
            elif low > high:
                # 固定值搜索空间常用于 smoke test 或锁定已知最优参数，Optuna 允许 low == high。
                issues.append(HPOSchemaIssue("error", path, "low 必须小于或等于 high"))
            if param_type == "log_float" and _is_number(low) and low <= 0:
                issues.append(HPOSchemaIssue("error", f"{path}.low", "log_float.low 必须大于 0"))
            if param_type == "log_float" and "step" in spec:
                issues.append(HPOSchemaIssue("warning", f"{path}.step", "log_float 不建议同时使用 step"))
            if "step" in spec and (not _is_number(spec["step"]) or spec["step"] <= 0):
                issues.append(HPOSchemaIssue("error", f"{path}.step", "step 必须是正数"))

        if param_type == "int":
            low, high = spec.get("low"), spec.get("high")
            if not _is_int(low) or not _is_int(high):
                issues.append(HPOSchemaIssue("error", path, "int 必须提供整数 low/high"))
            elif low > high:
                issues.append(HPOSchemaIssue("error", path, "low 必须小于或等于 high"))
            if "step" in spec and (not _is_int(spec["step"]) or spec["step"] <= 0):
                issues.append(HPOSchemaIssue("error", f"{path}.step", "step 必须是正整数"))

        if param_type == "categorical":
            choices = spec.get("choices")
            if not isinstance(choices, list) or not choices:
                issues.append(HPOSchemaIssue("error", f"{path}.choices", "choices 必须是非空列表"))
            elif any(isinstance(choice, (dict, list)) for choice in choices):
                issues.append(HPOSchemaIssue("error", f"{path}.choices", "choices 只应包含可稳定序列化的标量"))
    return issues


def _validate_trial_config(trial_cfg: Dict[str, Any], parameters: Dict[str, Any]) -> List[HPOSchemaIssue]:
    issues: List[HPOSchemaIssue] = []
    epochs = trial_cfg.get("epochs_per_trial")
    timeout = trial_cfg.get("timeout_per_trial")
    if epochs is not None and (not _is_int(epochs) or epochs <= 0):
        issues.append(HPOSchemaIssue("error", "trial.epochs_per_trial", "epochs_per_trial 必须是正整数"))
    if timeout is not None and (not _is_number(timeout) or timeout <= 0):
        issues.append(HPOSchemaIssue("error", "trial.timeout_per_trial", "timeout_per_trial 必须是正数或 null"))
    for key in ["n_startup_trials", "n_warmup_steps"]:
        value = trial_cfg.get(key)
        if value is not None and (not _is_int(value) or value < 0):
            issues.append(HPOSchemaIssue("error", f"trial.{key}", f"{key} 必须是非负整数"))
    if epochs is not None and "training.epochs" in parameters:
        issues.append(HPOSchemaIssue(
            "error",
            "trial.epochs_per_trial",
            "epochs_per_trial 与 parameters.training.epochs 不能同时控制训练轮数",
            "请只保留一个来源，避免 trial 审计语义冲突",
        ))
    return issues


def _validate_parameter_paths(parameters: Dict[str, Any], base_config: Dict[str, Any], *, strict: bool) -> List[HPOSchemaIssue]:
    flat = flatten_config(_strip_meta(base_config))
    issues: List[HPOSchemaIssue] = []
    for name in parameters:
        if name not in flat:
            issues.append(HPOSchemaIssue(
                "error" if strict else "warning",
                f"parameters.{name}",
                "搜索参数路径在 base_config 中不存在",
                "请检查拼写，或关闭 strict_search_space 允许自定义字段",
            ))
    return issues


def _load_search_space_with_source(search_space: str | Path | Dict[str, Any]) -> tuple[Dict[str, Any], Optional[Path]]:
    if isinstance(search_space, (str, Path)):
        path = Path(search_space).resolve()
        return load_search_space(path), path
    return search_space, None


def _resolve_base_config_path(base_config: Optional[str], search_space_path: Optional[Path], loader: ConfigLoader) -> Optional[Path]:
    if not base_config:
        return None
    raw = Path(base_config)
    if raw.is_absolute():
        return raw
    if search_space_path is not None:
        candidate = (search_space_path.parent / raw).resolve()
        if candidate.exists():
            return candidate
    # 复用 ConfigLoader 的解析约定，保证 dict search_space 也能使用仓库内置 configs。
    return loader._resolve_path(base_config)  # noqa: SLF001 - 这里复用已有配置路径解析规则


def _prepare_trial_config(
    *,
    loader: ConfigLoader,
    base_config_path: Optional[Path],
    base_config: Optional[Dict[str, Any]],
    overrides: Dict[str, Any],
    trial_cfg: Dict[str, Any],
    study_name: str,
    trial_number: int,
    metric: Optional[str],
    search_space_path: Optional[Path],
) -> Dict[str, Any]:
    if base_config_path is None:
        return {"base_config": None, "effective_config": None}

    effective_config = loader.load(str(base_config_path), overrides=overrides)
    epochs_per_trial = trial_cfg.get("epochs_per_trial")
    if epochs_per_trial is not None:
        _set_nested(effective_config, "training.epochs", epochs_per_trial)

    meta = effective_config.setdefault("_meta", {})
    meta["hpo"] = {
        "study_name": study_name,
        "trial_number": trial_number,
        "metric": metric,
        "base_config": str(base_config_path),
        "search_space": str(search_space_path) if search_space_path else None,
        "overrides": overrides,
        "epochs_per_trial": epochs_per_trial,
        "timeout_per_trial": trial_cfg.get("timeout_per_trial"),
    }
    return {"base_config": base_config, "effective_config": effective_config}


def _validate_effective_config(effective_config: Optional[Dict[str, Any]], enabled: bool) -> List[ValidationResult]:
    if not enabled or effective_config is None:
        return []
    return ConfigValidator(strict=False).validate(effective_config)


def _split_validation_results(results: List[ValidationResult]) -> Dict[str, List[Dict[str, Any]]]:
    payload = {"errors": [], "warnings": [], "infos": []}
    for result in results:
        item = {
            "level": result.level.value,
            "path": result.path,
            "message": result.message,
            "suggestion": result.suggestion,
        }
        if result.level == ValidationLevel.ERROR:
            payload["errors"].append(item)
        elif result.level == ValidationLevel.WARNING:
            payload["warnings"].append(item)
        else:
            payload["infos"].append(item)
    return payload


def _write_trial_audit_inputs(
    *,
    trial_dir: Path,
    overrides: Dict[str, Any],
    base_config: Optional[Dict[str, Any]],
    effective_config: Optional[Dict[str, Any]],
    validation_payload: Dict[str, Any],
) -> Dict[str, str]:
    paths = {"trial_dir": str(trial_dir)}
    overrides_path = trial_dir / "overrides.json"
    validation_path = trial_dir / "validation.json"
    _write_json(overrides_path, overrides)
    _write_json(validation_path, validation_payload)
    paths["overrides"] = str(overrides_path)
    paths["validation"] = str(validation_path)

    if effective_config is not None:
        effective_path = trial_dir / "effective_config.yaml"
        effective_path.write_text(yaml.dump(effective_config, allow_unicode=True, sort_keys=False), encoding="utf-8")
        paths["effective_config"] = str(effective_path)

    if base_config is not None and effective_config is not None:
        diff_path = trial_dir / "config_diff.json"
        _write_json(diff_path, config_diff(_strip_meta(base_config), _strip_meta(effective_config), "base", "trial"))
        paths["config_diff"] = str(diff_path)
    return paths


def _set_trial_attrs(
    trial: "optuna.Trial",
    *,
    overrides: Dict[str, Any],
    audit_paths: Dict[str, str],
    validation_payload: Dict[str, Any],
    metric: Optional[str],
    trial_cfg: Dict[str, Any],
    base_config_path: Optional[Path],
    effective_config: Optional[Dict[str, Any]],
    store_effective_config_in_attrs: bool,
) -> None:
    # 失败 trial 也有诊断价值，所以 objective 前先写 user_attrs，避免异常时丢失采样参数。
    trial.set_user_attr("overrides", overrides)
    trial.set_user_attr("trial_dir", audit_paths.get("trial_dir"))
    trial.set_user_attr("base_config", str(base_config_path) if base_config_path else None)
    trial.set_user_attr("effective_config_path", audit_paths.get("effective_config"))
    trial.set_user_attr("validation_errors", validation_payload["errors"])
    trial.set_user_attr("validation_warnings", validation_payload["warnings"])
    trial.set_user_attr("metric", metric)
    trial.set_user_attr("epochs_per_trial", trial_cfg.get("epochs_per_trial"))
    trial.set_user_attr("timeout_per_trial", trial_cfg.get("timeout_per_trial"))
    if effective_config is not None:
        trial.set_user_attr("key_hyperparameters", get_key_hyperparameters(effective_config))
    # 完整配置默认只写文件，避免把大型配置塞进 Optuna storage 导致 SQLite 膨胀。
    if store_effective_config_in_attrs and effective_config is not None:
        trial.set_user_attr("effective_config", effective_config)


def _fail_on_validation_errors(validation_payload: Dict[str, Any], strict_config_validation: bool) -> None:
    errors = validation_payload["errors"]
    warnings = validation_payload["warnings"]
    if errors or (strict_config_validation and warnings):
        invalid = errors + warnings if strict_config_validation else errors
        details = "; ".join(f"{item['path']}: {item['message']}" for item in invalid)
        raise HPOValidationError(f"trial 配置验证失败: {details}")


def _select_objective_arg(objective_input: str, context: HPOTrialContext) -> Any:
    if objective_input == "overrides":
        return context.overrides
    if objective_input == "effective_config":
        return context.effective_config
    return context


def _extract_objective_value(raw_value: Any, metric: Optional[str]) -> tuple[float, Dict[str, Any]]:
    if isinstance(raw_value, dict):
        if not metric:
            raise HPOObjectiveError("objective 返回 dict 时必须在 study.metric 中指定目标指标")
        if metric not in raw_value:
            raise HPOObjectiveError(f"objective 返回值缺少 study.metric 指定的指标: {metric}")
        value = raw_value[metric]
        metrics = raw_value
    else:
        value = raw_value
        metrics = {metric or "objective_value": raw_value}
    if not _is_number(value):
        raise HPOObjectiveError(f"objective 目标值必须是数值，实际为 {type(value).__name__}")
    return float(value), metrics


def _trial_result_payload(
    *,
    trial: "optuna.Trial",
    state: str,
    value: Optional[float],
    metric: Optional[str],
    metrics: Dict[str, Any],
    overrides: Dict[str, Any],
    audit_paths: Dict[str, str],
    fail_reason: Optional[str] = None,
) -> Dict[str, Any]:
    return {
        "number": trial.number,
        "state": state,
        "value": value,
        "params": dict(getattr(trial, "params", {})),
        "overrides": overrides,
        "metric": metric,
        "metrics": metrics,
        "fail_reason": fail_reason,
        "trial_dir": audit_paths.get("trial_dir"),
        "artifact_paths": audit_paths,
    }


def _safe_best_trial(study: "optuna.Study") -> Optional[Any]:
    try:
        return study.best_trial
    except ValueError:
        return None


def _frozen_trial_summary(trial: Any) -> Dict[str, Any]:
    return {
        "number": trial.number,
        "state": trial.state.name,
        "value": trial.value,
        "params": trial.params,
        "trial_dir": trial.user_attrs.get("trial_dir"),
        "effective_config_path": trial.user_attrs.get("effective_config_path"),
        "validation_errors": trial.user_attrs.get("validation_errors", []),
        "validation_warnings": trial.user_attrs.get("validation_warnings", []),
        "fail_reason": trial.user_attrs.get("fail_reason"),
    }


def _trial_state_counts(trials: List[Any]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for trial in trials:
        counts[trial.state.name] = counts.get(trial.state.name, 0) + 1
    return counts


def _raise_schema_errors(issues: List[HPOSchemaIssue]) -> None:
    errors = [issue for issue in issues if issue.level == "error"]
    if errors:
        msg = "\n".join(f"[{issue.path}] {issue.message}" for issue in errors)
        raise ValueError("HPO 搜索空间校验失败:\n" + msg)


def _schema_issue_to_dict(issue: HPOSchemaIssue) -> Dict[str, str]:
    return {
        "level": issue.level,
        "path": issue.path,
        "message": issue.message,
        "suggestion": issue.suggestion,
    }


def _strip_meta(config: Dict[str, Any]) -> Dict[str, Any]:
    result = copy.deepcopy(config)
    result.pop("_meta", None)
    return result


def _set_nested(config: Dict[str, Any], path: str, value: Any) -> None:
    current = config
    keys = path.split(".")
    for key in keys[:-1]:
        current = current.setdefault(key, {})
    current[keys[-1]] = value


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default), encoding="utf-8")


def _append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False, default=_json_default) + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, ValidationResult):
        return {
            "level": value.level.value,
            "path": value.path,
            "message": value.message,
            "suggestion": value.suggestion,
        }
    if isinstance(value, HPOSchemaIssue):
        return _schema_issue_to_dict(value)
    return str(value)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)

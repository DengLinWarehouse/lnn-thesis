import json
from pathlib import Path

import pytest
import yaml

optuna = pytest.importorskip("optuna")

from dynamic_physical_pruning import ConfigLoader, load_search_space, run_hpo, validate_search_space


def write_yaml(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.dump(payload, allow_unicode=True, sort_keys=False), encoding="utf-8")


def base_config_payload(**overrides):
    config = {
        "experiment": {"name": "hpo_test"},
        "training": {"epochs": 5, "optimizer": {"lr": 0.001}},
        "model": {"type": "DPPHybridResNet50"},
        "data": {"batch_size": 4, "num_classes": 2},
        "evolution": {
            "enabled": True,
            "pruning": {"connection_ratio": 0.1, "filter_ratio": 0.0},
            "growth": {"connection_ratio": 0.05, "filter_ratio": 0.05},
            "budget_targeted": {"target_filter_ratio": 0.05, "target_prune_intensity": 0.9},
            "passive_death": {"enabled": True},
            "protection": {"min_filters": 1},
        },
    }
    config.update(overrides)
    return config


def make_search_space(tmp_path: Path, *, parameters=None, trial=None, metric="best_val_acc"):
    base_path = tmp_path / "base.yaml"
    write_yaml(base_path, base_config_payload())
    search_space = {
        "study": {"name": "hpo_test", "direction": "maximize", "metric": metric},
        "base_config": str(base_path),
        "output_dir": str(tmp_path / "hpo_out"),
        "trial": trial or {"epochs_per_trial": 2},
        "parameters": parameters or {
            "training.optimizer.lr": {"type": "float", "low": 0.001, "high": 0.001},
        },
    }
    search_path = tmp_path / "search.yaml"
    write_yaml(search_path, search_space)
    return search_path, search_space


def test_load_search_space_requires_parameters(tmp_path):
    path = tmp_path / "bad.yaml"
    write_yaml(path, {"study": {"name": "bad"}})

    with pytest.raises(ValueError, match="parameters"):
        load_search_space(path)


def test_validate_search_space_rejects_invalid_specs():
    issues = validate_search_space(
        {
            "study": {"direction": "sideways"},
            "trial": {"epochs_per_trial": 0},
            "parameters": {
                "training.optimizer.lr": {"type": "log_float", "low": 0, "high": 1},
                "bad.choice": {"type": "categorical", "choices": []},
                "bad.int": {"type": "int", "low": 5, "high": 1},
            },
        }
    )

    error_paths = {issue.path for issue in issues if issue.level == "error"}
    assert "study.direction" in error_paths
    assert "trial.epochs_per_trial" in error_paths
    assert "parameters.training.optimizer.lr.low" in error_paths
    assert "parameters.bad.choice.choices" in error_paths
    assert "parameters.bad.int" in error_paths


def test_builtin_hpo_search_spaces_resolve_base_configs():
    config_root = Path(__file__).resolve().parents[1] / "configs"
    loader = ConfigLoader(config_dir=str(config_root))

    for search_path in sorted((config_root / "hpo").glob("*_search_space.yaml")):
        search_space = load_search_space(search_path)
        base_config = search_space.get("base_config")
        assert base_config, f"{search_path.name} must declare base_config"
        resolved_base = (search_path.parent / base_config).resolve()
        assert resolved_base.exists(), f"{search_path.name} references missing base_config: {base_config}"

        effective_config = loader.load(str(resolved_base))
        issues = validate_search_space(search_space, base_config=effective_config)
        assert not [issue for issue in issues if issue.level == "error"], search_path.name


def test_run_hpo_keeps_overrides_objective_compatibility(tmp_path):
    search_path, _ = make_search_space(tmp_path)
    seen = []

    def objective(overrides, trial):
        seen.append(overrides)
        assert "training.optimizer.lr" in overrides
        return 0.8

    study = run_hpo(search_path, objective, n_trials=1, storage=None, catch=(Exception,))

    assert len(seen) == 1
    assert study.trials[0].value == 0.8
    out_dir = tmp_path / "hpo_out"
    assert (out_dir / "trials" / "trial_0000" / "overrides.json").exists()
    assert (out_dir / "trials" / "trial_0000" / "effective_config.yaml").exists()


def test_run_hpo_builds_effective_config_and_applies_epochs_per_trial(tmp_path):
    search_path, _ = make_search_space(tmp_path, trial={"epochs_per_trial": 3})

    def objective(config, trial):
        assert config["training"]["epochs"] == 3
        assert config["training"]["optimizer"]["lr"] == 0.001
        return {"best_val_acc": 0.9, "final_val_acc": 0.88}

    study = run_hpo(search_path, objective, n_trials=1, objective_input="effective_config", storage=None)

    assert study.best_value == 0.9
    result = json.loads((tmp_path / "hpo_out" / "trials" / "trial_0000" / "result.json").read_text(encoding="utf-8"))
    assert result["metrics"]["final_val_acc"] == 0.88


def test_config_validation_error_blocks_objective_and_writes_audit(tmp_path):
    parameters = {
        "evolution.protection.min_filters": {"type": "int", "low": 0, "high": 0},
    }
    search_path, _ = make_search_space(tmp_path, parameters=parameters)
    called = False

    def objective(overrides, trial):
        nonlocal called
        called = True
        return 0.1

    study = run_hpo(search_path, objective, n_trials=1, storage=None, catch=(Exception,))

    assert called is False
    assert study.trials[0].state.name == "FAIL"
    validation = json.loads((tmp_path / "hpo_out" / "trials" / "trial_0000" / "validation.json").read_text(encoding="utf-8"))
    assert any(item["path"] == "evolution.protection.min_filters" for item in validation["errors"])


def test_objective_exception_still_writes_result(tmp_path):
    search_path, _ = make_search_space(tmp_path)

    def objective(overrides, trial):
        raise RuntimeError("boom")

    study = run_hpo(search_path, objective, n_trials=1, storage=None, catch=(RuntimeError,))

    assert study.trials[0].state.name == "FAIL"
    result = json.loads((tmp_path / "hpo_out" / "trials" / "trial_0000" / "result.json").read_text(encoding="utf-8"))
    assert "boom" in result["fail_reason"]
    assert (tmp_path / "hpo_out" / "hpo_summary.json").exists()


def test_write_report_handles_all_failed_trials(tmp_path):
    parameters = {
        "evolution.protection.min_filters": {"type": "int", "low": 0, "high": 0},
    }
    search_path, _ = make_search_space(tmp_path, parameters=parameters)

    def objective(overrides, trial):
        return 0.1

    run_hpo(search_path, objective, n_trials=1, storage=None, catch=(Exception,))

    summary = json.loads((tmp_path / "hpo_out" / "hpo_summary.json").read_text(encoding="utf-8"))
    assert summary["best_value"] is None
    assert summary["failed_trials"] == 1
    assert summary["trials"][0]["state"] == "FAIL"

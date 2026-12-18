from pathlib import Path

from dynamic_physical_pruning import (
    ConfigLoader,
    ConfigValidator,
    DPPUnitConv2d,
    DPPConnectionConv2d,
    DPPHybridConv2d,
    get_default_config,
    parse_overrides,
)


def test_core_imports():
    assert DPPUnitConv2d is not None
    assert DPPConnectionConv2d is not None
    assert DPPHybridConv2d is not None


def test_config_loader_and_validator():
    repo = Path(__file__).resolve().parents[1]
    loader = ConfigLoader(config_dir=str(repo / "configs"))
    config = loader.load(
        "experiments/dpp_hybrid_budget_targeted.yaml",
        overrides=parse_overrides(["training.epochs=3", "data.num_classes=3"]),
    )
    assert config["training"]["epochs"] == 3
    assert config["evolution"]["budget_targeted"]["target_filter_ratio"] == 0.05
    results = ConfigValidator().validate(config)
    assert all(result.level.value != "error" for result in results)


def test_default_config_loader_uses_repo_config_dir():
    config = get_default_config()
    assert config["model"]["type"] == "DPPHybridResNet50"
    assert config["evolution"]["scheduler"]["type"] == "adaptive"

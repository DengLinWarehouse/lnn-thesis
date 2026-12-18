import math

import pytest

pytest.importorskip("torch")

import torch

from dynamic_physical_pruning import AdaptiveEvolutionScheduler, ConfigValidator, DPPHybridConv2d
from dynamic_physical_pruning.schedulers.evolution_scheduler import EvolutionManager


class DummyHybrid(torch.nn.Module):
    def __init__(self, connection_sparsity=0.0, filter_sparsity=0.0):
        super().__init__()
        self.calls = []
        self.connection_sparsity = connection_sparsity
        self.filter_sparsity = filter_sparsity

    def evolve(self, optimizer, **kwargs):
        self.calls.append(kwargs)
        return {"after_connections": 1, "after_filter_sparsity": self.filter_sparsity}

    def get_sparsity_stats(self):
        return {
            "connection_sparsity": self.connection_sparsity,
            "filter_sparsity": self.filter_sparsity,
        }


def make_manager(model, evolution_config):
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(()))], lr=0.1)
    scheduler = AdaptiveEvolutionScheduler(total_epochs=5, warmup_epochs=0, cooldown_epochs=0)
    return EvolutionManager(model, optimizer, scheduler, model_type="dpp_hybrid", evolution_config=evolution_config)


def test_evolution_disabled_skips_model_evolve():
    model = DummyHybrid()
    manager = make_manager(model, {"enabled": False})

    stats = manager.evolve(entropy=0.8, val_acc=0.8)

    assert stats["evolved"] is False
    assert stats["skip_reason"] == "evolution_disabled"
    assert model.calls == []


def test_connection_sparsity_limit_disables_targeted_deactivation():
    model = DummyHybrid(connection_sparsity=0.6)
    manager = make_manager(
        model,
        {
            "enabled": True,
            "budget_targeted": {"target_filter_ratio": 0.1, "target_prune_intensity": 0.9},
            "protection": {"max_connection_sparsity": 0.5},
        },
    )

    stats = manager.evolve(entropy=0.8, val_acc=0.8)

    assert stats["evolved"] is True
    assert model.calls[0]["connection_prune_ratio"] == 0.0
    assert model.calls[0]["target_filter_ratio"] == 0.0
    assert any(event["type"] == "max_connection_sparsity" for event in stats["protection_events"])


def test_filter_sparsity_limit_disables_passive_death_and_targeting():
    model = DummyHybrid(filter_sparsity=0.4)
    manager = make_manager(
        model,
        {
            "enabled": True,
            "budget_targeted": {"target_filter_ratio": 0.1, "target_prune_intensity": 0.9},
            "passive_death": {"enabled": True},
            "protection": {"max_filter_sparsity": 0.35},
        },
    )

    stats = manager.evolve(entropy=0.8, val_acc=0.8)

    assert stats["evolved"] is True
    assert model.calls[0]["enable_passive_death"] is False
    assert model.calls[0]["target_filter_ratio"] == 0.0


def test_sparsity_cooldown_scales_prune_ratio():
    model = DummyHybrid(connection_sparsity=0.25)
    manager = make_manager(
        model,
        {
            "enabled": True,
            "protection": {"max_connection_sparsity": 0.5, "sparsity_cooldown_factor": True},
        },
    )

    stats = manager.evolve(entropy=0.8, val_acc=0.8)

    before = stats["rates_before_protection"]["connection_prune"]
    after = stats["rates"]["connection_prune"]
    assert 0 < after < before
    assert math.isclose(after, before * 0.5, rel_tol=1e-6)


def test_accuracy_drop_pause_skips_following_epochs():
    model = DummyHybrid()
    manager = make_manager(
        model,
        {"enabled": True, "protection": {"acc_drop_threshold": 0.05, "acc_drop_pause_epochs": 2}},
    )

    first = manager.evolve(entropy=0.8, val_acc=0.9)
    second = manager.evolve(entropy=0.8, val_acc=0.8)
    third = manager.evolve(entropy=0.8, val_acc=0.81)

    assert first["evolved"] is True
    assert second["skip_reason"] == "accuracy_drop_pause"
    assert third["skip_reason"] == "accuracy_drop_pause"


def test_evolution_patience_stops_structure_search():
    model = DummyHybrid()
    manager = make_manager(model, {"enabled": True, "protection": {"evolution_patience": 1}})

    manager.evolve(entropy=0.8, val_acc=0.9)
    stats = manager.evolve(entropy=0.8, val_acc=0.89)

    assert stats["evolved"] is False
    assert stats["skip_reason"] == "evolution_patience_exceeded"


def test_hybrid_conv_respects_min_filters_in_passive_death():
    layer = DPPHybridConv2d(1, 3, kernel_size=1, bias=False)
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.1)

    keep_mask = layer.connection_indices[0] == 0
    layer._prune_connections_by_mask(optimizer, keep_mask)
    dead_count, _ = layer.prune_dead_filters(optimizer, min_filters=2)

    assert dead_count == 1
    assert layer.out_channels == 2


def test_config_validator_checks_protection_fields():
    config = {
        "experiment": {"name": "bad_protection"},
        "training": {"epochs": 1, "optimizer": {"lr": 0.001}},
        "model": {"type": "DPPHybridResNet50"},
        "data": {"batch_size": 4, "num_classes": 2},
        "evolution": {
            "enabled": True,
            "protection": {
                "max_connection_sparsity": 1.2,
                "nan_early_stop": "yes",
                "min_filters": 0,
            },
        },
    }

    results = ConfigValidator().validate(config)
    errors = {result.path for result in results if result.level.value == "error"}

    assert "evolution.protection.max_connection_sparsity" in errors
    assert "evolution.protection.nan_early_stop" in errors
    assert "evolution.protection.min_filters" in errors

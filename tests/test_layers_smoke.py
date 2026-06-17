import pytest

pytest.importorskip("torch")

import torch

from dynamic_physical_pruning import AdaptiveEvolutionScheduler, DPPConnectionConv2d, DPPHybridConv2d, DPPHybridLinear
from dynamic_physical_pruning.schedulers.evolution_scheduler import EvolutionManager


def test_unified_conv_forward_and_evolve_smoke():
    layer = DPPHybridConv2d(3, 4, kernel_size=3, padding=1)
    optimizer = torch.optim.Adam(layer.parameters(), lr=1e-3)
    layer.attach_importance_hooks()

    x = torch.randn(2, 3, 8, 8)
    y = layer(x)
    assert y.shape == (2, 4, 8, 8)
    y.mean().backward()
    optimizer.step()
    optimizer.zero_grad()

    old_param_id = id(layer.connection_weights)
    stats = layer.evolve(
        optimizer,
        connection_prune_ratio=0.05,
        connection_grow_ratio=0.2,
        filter_grow_ratio=0.0,
        target_filter_ratio=0.0,
    )
    assert stats["after_connections"] > 0
    assert id(layer.connection_weights) != old_param_id
    assert any(param is layer.connection_weights for group in optimizer.param_groups for param in group["params"])
    layer.detach_importance_hooks()


def test_hybrid_conv_filter_growth_updates_optimizer_param_groups():
    layer = DPPHybridConv2d(3, 2, kernel_size=3, padding=1)
    optimizer = torch.optim.Adam(layer.parameters(), lr=1e-3)
    layer(torch.randn(2, 3, 8, 8)).mean().backward()
    optimizer.step()
    optimizer.zero_grad()

    grown = layer.grow_filters(optimizer, 1, strategy="random")

    assert grown == 1
    assert any(param is layer.connection_weights for group in optimizer.param_groups for param in group["params"])
    assert layer.connection_weights in optimizer.state


def test_hybrid_linear_growth_updates_optimizer_param_groups():
    layer = DPPHybridLinear(4, 3)
    optimizer = torch.optim.Adam(layer.parameters(), lr=1e-3)
    layer(torch.randn(2, 4)).mean().backward()
    optimizer.step()
    optimizer.zero_grad()

    layer.prune_connections(optimizer, 0.25)
    old_param = layer.weight_values
    grown_connections = layer.grow_connections(optimizer, 2)
    assert grown_connections > 0
    assert layer.weight_values is not old_param
    assert any(param is layer.weight_values for group in optimizer.param_groups for param in group["params"])
    assert layer.weight_values in optimizer.state

    old_param = layer.weight_values
    grown_neurons = layer.grow_neurons(optimizer, 1, strategy="random")
    assert grown_neurons == 1
    assert layer.weight_values is not old_param
    assert any(param is layer.weight_values for group in optimizer.param_groups for param in group["params"])
    assert layer.weight_values in optimizer.state


def test_connection_and_hybrid_conv_support_dilation_and_reject_groups():
    x = torch.randn(2, 3, 9, 9)
    connection = DPPConnectionConv2d(3, 4, kernel_size=3, padding=2, dilation=2)
    hybrid = DPPHybridConv2d(3, 4, kernel_size=3, padding=2, dilation=2)
    assert connection(x).shape == (2, 4, 9, 9)
    assert hybrid(x).shape == (2, 4, 9, 9)

    with pytest.raises(NotImplementedError):
        DPPConnectionConv2d(4, 4, kernel_size=3, groups=2)
    with pytest.raises(NotImplementedError):
        DPPHybridConv2d(4, 4, kernel_size=3, groups=2)


def test_scheduler_returns_rates_and_cooldown_freezes_evolution():
    scheduler = AdaptiveEvolutionScheduler(total_epochs=10, warmup_epochs=2, cooldown_epochs=2)
    rates = scheduler.get_rates(epoch=3, entropy=0.8)
    assert hasattr(rates, "connection_prune_ratio")
    assert rates.phase in {"warmup", "exploration", "convergence", "finetuning", "cooldown"}

    cooldown_rates = scheduler.get_rates(epoch=9, entropy=0.8)
    assert cooldown_rates.phase == "cooldown"
    assert not cooldown_rates.enable_evolution


def test_evolution_manager_passes_hybrid_budget_config():
    class DummyHybrid(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def evolve(self, optimizer, **kwargs):
            self.calls.append(kwargs)
            return {"ok": True}

    model = DummyHybrid()
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(()))], lr=0.1)
    scheduler = AdaptiveEvolutionScheduler(total_epochs=5, warmup_epochs=0, cooldown_epochs=0)
    manager = EvolutionManager(
        model,
        optimizer,
        scheduler,
        model_type="unified",
        evolution_config={
            "passive_death": {"enabled": False},
            "budget_targeted": {
                "target_filter_ratio": 0.07,
                "target_prune_intensity": 0.8,
                "max_deaths": 3,
            },
            "protection": {"evolve_stem": True, "evolve_fc": False},
        },
    )

    stats = manager.evolve(entropy=0.8)

    assert stats["evolved"] is True
    assert model.calls[0]["target_filter_ratio"] == 0.07
    assert model.calls[0]["target_prune_intensity"] == 0.8
    assert model.calls[0]["max_deaths"] == 3
    assert model.calls[0]["enable_passive_death"] is False
    assert model.calls[0]["evolve_stem"] is True
    assert model.calls[0]["evolve_fc"] is False

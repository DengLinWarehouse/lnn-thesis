"""
Unit Tests for OptimizerPatcher
===============================

Tests for optimizer state migration during pruning and growth.
"""

import pytest
import torch
import torch.nn as nn
import torch.optim as optim

from lnn.core.optimizer_patch import OptimizerPatcher


class TestOptimizerPatcherPruning:
    """Tests for pruning state migration."""
    
    def test_patch_optimizer_shape(self):
        """Test that state shapes are correctly updated."""
        old_param = nn.Parameter(torch.randn(10, 5))
        optimizer = optim.Adam([old_param])
        
        # Build state
        for _ in range(3):
            grad = torch.randn_like(old_param)
            old_param.grad = grad
            optimizer.step()
            optimizer.zero_grad()
        
        # Verify state exists
        assert 'exp_avg' in optimizer.state[old_param]
        assert optimizer.state[old_param]['exp_avg'].shape == (10, 5)
        
        # Create pruned parameter
        keep_indices = torch.tensor([0, 2, 4, 6, 8])
        new_param = nn.Parameter(old_param.data.index_select(0, keep_indices).clone())
        
        # Patch
        OptimizerPatcher.patch_optimizer(optimizer, old_param, new_param, keep_indices, dim=0)
        
        # Verify
        assert old_param not in optimizer.state
        assert new_param in optimizer.state
        assert optimizer.state[new_param]['exp_avg'].shape == (5, 5)
    
    def test_patch_optimizer_column_pruning(self):
        """Test column (dim=1) pruning."""
        old_param = nn.Parameter(torch.randn(5, 10))
        optimizer = optim.Adam([old_param])
        
        # Build state
        old_param.grad = torch.randn_like(old_param)
        optimizer.step()
        
        # Prune columns
        keep_indices = torch.tensor([0, 2, 4])
        new_param = nn.Parameter(old_param.data.index_select(1, keep_indices).clone())
        
        OptimizerPatcher.patch_optimizer(optimizer, old_param, new_param, keep_indices, dim=1)
        
        assert optimizer.state[new_param]['exp_avg'].shape == (5, 3)
    
    def test_patch_preserves_step_count(self):
        """Test that step counter is preserved."""
        old_param = nn.Parameter(torch.randn(10, 5))
        optimizer = optim.Adam([old_param])
        
        # Run 5 steps
        for _ in range(5):
            old_param.grad = torch.randn_like(old_param)
            optimizer.step()
        
        step_before = optimizer.state[old_param]['step'].item()
        
        # Prune
        keep_indices = torch.tensor([0, 2, 4])
        new_param = nn.Parameter(old_param.data.index_select(0, keep_indices).clone())
        OptimizerPatcher.patch_optimizer(optimizer, old_param, new_param, keep_indices, dim=0)
        
        step_after = optimizer.state[new_param]['step'].item()
        assert step_before == step_after


class TestOptimizerPatcherGrowth:
    """Tests for growth state migration."""
    
    def test_patch_growth_shape(self):
        """Test that state shapes are correctly extended."""
        old_param = nn.Parameter(torch.randn(5, 10))
        optimizer = optim.Adam([old_param])
        
        # Build state
        old_param.grad = torch.randn_like(old_param)
        optimizer.step()
        
        # Create grown parameter
        n_new = 3
        extension = torch.randn(n_new, 10)
        new_param = nn.Parameter(torch.cat([old_param.data, extension], dim=0))
        
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_param, new_param, n_new, dim=0)
        
        assert optimizer.state[new_param]['exp_avg'].shape == (8, 10)
        assert optimizer.state[new_param]['exp_avg_sq'].shape == (8, 10)
    
    def test_patch_growth_variance_init(self):
        """Test that variance is initialized with layer mean (not zero)."""
        old_param = nn.Parameter(torch.randn(5, 10))
        optimizer = optim.Adam([old_param])
        
        # Build state with non-zero variance
        for _ in range(10):
            old_param.grad = torch.randn_like(old_param) * 0.1
            optimizer.step()
        
        old_exp_avg_sq = optimizer.state[old_param]['exp_avg_sq'].clone()
        layer_mean_var = old_exp_avg_sq.mean()
        
        # Grow
        n_new = 3
        extension = torch.randn(n_new, 10)
        new_param = nn.Parameter(torch.cat([old_param.data, extension], dim=0))
        
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_param, new_param, n_new, dim=0)
        
        # Check new rows have reasonable variance (not zero)
        new_rows_var = optimizer.state[new_param]['exp_avg_sq'][-n_new:]
        assert new_rows_var.mean() > 0  # Should not be zero
    
    def test_patch_growth_momentum_zero(self):
        """Test that momentum for new neurons starts at zero."""
        old_param = nn.Parameter(torch.randn(5, 10))
        optimizer = optim.Adam([old_param])
        
        # Build state
        old_param.grad = torch.randn_like(old_param)
        optimizer.step()
        
        # Grow
        n_new = 3
        extension = torch.randn(n_new, 10)
        new_param = nn.Parameter(torch.cat([old_param.data, extension], dim=0))
        
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_param, new_param, n_new, dim=0)
        
        # New momentum should be zero
        new_rows_momentum = optimizer.state[new_param]['exp_avg'][-n_new:]
        assert torch.allclose(new_rows_momentum, torch.zeros_like(new_rows_momentum))


class TestOptimizerPatcherParamGroups:
    """Tests for param_groups management."""
    
    def test_param_groups_updated(self):
        """Test that param_groups reference is updated."""
        old_param = nn.Parameter(torch.randn(10, 5))
        optimizer = optim.Adam([old_param])
        
        # Verify old param is in groups (use 'is' check)
        assert any(p is old_param for p in optimizer.param_groups[0]['params'])
        
        # Prune
        keep_indices = torch.tensor([0, 2, 4])
        new_param = nn.Parameter(old_param.data.index_select(0, keep_indices).clone())
        OptimizerPatcher.patch_optimizer(optimizer, old_param, new_param, keep_indices, dim=0)
        
        # Verify update (use 'is' check to avoid tensor comparison issues)
        assert not any(p is old_param for p in optimizer.param_groups[0]['params'])
        assert any(p is new_param for p in optimizer.param_groups[0]['params'])
    
    def test_multiple_param_groups(self):
        """Test with multiple parameter groups."""
        param1 = nn.Parameter(torch.randn(10, 5))
        param2 = nn.Parameter(torch.randn(8, 10))
        
        optimizer = optim.Adam([
            {'params': [param1], 'lr': 0.01},
            {'params': [param2], 'lr': 0.001}
        ])
        
        # Build state
        param1.grad = torch.randn_like(param1)
        param2.grad = torch.randn_like(param2)
        optimizer.step()
        
        # Prune param1
        keep_indices = torch.tensor([0, 2, 4])
        new_param1 = nn.Parameter(param1.data.index_select(0, keep_indices).clone())
        OptimizerPatcher.patch_optimizer(optimizer, param1, new_param1, keep_indices, dim=0)
        
        # Verify groups
        assert new_param1 in optimizer.param_groups[0]['params']
        assert param2 in optimizer.param_groups[1]['params']


class TestOptimizerPatcherSGD:
    """Tests specific to SGD optimizer."""
    
    def test_sgd_momentum(self):
        """Test momentum buffer migration for SGD."""
        old_param = nn.Parameter(torch.randn(10, 5))
        optimizer = optim.SGD([old_param], lr=0.01, momentum=0.9)
        
        # Build momentum buffer
        for _ in range(3):
            old_param.grad = torch.randn_like(old_param)
            optimizer.step()
        
        assert 'momentum_buffer' in optimizer.state[old_param]
        
        # Prune
        keep_indices = torch.tensor([0, 2, 4, 6, 8])
        new_param = nn.Parameter(old_param.data.index_select(0, keep_indices).clone())
        OptimizerPatcher.patch_optimizer(optimizer, old_param, new_param, keep_indices, dim=0)
        
        assert optimizer.state[new_param]['momentum_buffer'].shape == (5, 5)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

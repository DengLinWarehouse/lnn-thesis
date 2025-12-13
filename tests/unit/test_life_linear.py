"""
Unit Tests for LifeLinear
=========================

Tests for the core LifeLinear module, covering:
- Forward pass correctness
- Pruning operations
- Growth operations
- Optimizer state migration
"""

import pytest
import torch
import torch.nn as nn
import torch.optim as optim

from lnn import LifeLinear


class TestLifeLinearBasic:
    """Basic functionality tests."""
    
    def test_initialization(self):
        """Test layer initialization."""
        layer = LifeLinear(10, 5)
        
        assert layer.in_features == 10
        assert layer.out_features == 5
        assert layer.weight.shape == (5, 10)
        assert layer.bias.shape == (5,)
    
    def test_initialization_no_bias(self):
        """Test layer without bias."""
        layer = LifeLinear(10, 5, bias=False)
        
        assert layer.bias is None
    
    def test_forward_shape(self):
        """Test forward pass output shape."""
        layer = LifeLinear(10, 5)
        x = torch.randn(32, 10)
        y = layer(x)
        
        assert y.shape == (32, 5)
    
    def test_forward_batched(self):
        """Test forward with different batch sizes."""
        layer = LifeLinear(10, 5)
        
        for batch_size in [1, 16, 64, 128]:
            x = torch.randn(batch_size, 10)
            y = layer(x)
            assert y.shape == (batch_size, 5)


class TestLifeLinearPruning:
    """Pruning operation tests."""
    
    def test_prune_out_dim_shape(self):
        """Test that pruning changes output dimension."""
        layer = LifeLinear(10, 8)
        optimizer = optim.Adam(layer.parameters())
        
        keep_indices = torch.tensor([0, 2, 4, 6])
        new_size = layer.prune_out_dim(optimizer, keep_indices)
        
        assert new_size == 4
        assert layer.out_features == 4
        assert layer.weight.shape == (4, 10)
        assert layer.bias.shape == (4,)
    
    def test_prune_out_dim_forward(self):
        """Test forward pass after pruning."""
        layer = LifeLinear(10, 8)
        optimizer = optim.Adam(layer.parameters())
        
        keep_indices = torch.tensor([0, 1, 2])
        layer.prune_out_dim(optimizer, keep_indices)
        
        x = torch.randn(16, 10)
        y = layer(x)
        
        assert y.shape == (16, 3)
    
    def test_prune_in_dim_shape(self):
        """Test input dimension pruning."""
        layer = LifeLinear(10, 5)
        optimizer = optim.Adam(layer.parameters())
        
        keep_indices = torch.tensor([0, 2, 4, 6, 8])
        layer.prune_in_dim(optimizer, keep_indices)
        
        assert layer.in_features == 5
        assert layer.weight.shape == (5, 5)
    
    def test_prune_optimizer_state(self):
        """Test that optimizer state is properly migrated."""
        layer = LifeLinear(10, 8)
        optimizer = optim.Adam(layer.parameters())
        
        # Run a few steps to build up optimizer state
        for _ in range(3):
            x = torch.randn(4, 10)
            y = layer(x)
            loss = y.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # Verify state exists
        assert layer.weight in optimizer.state
        old_state_shape = optimizer.state[layer.weight]['exp_avg'].shape
        assert old_state_shape == (8, 10)
        
        # Prune
        keep_indices = torch.tensor([0, 2, 4, 6])
        layer.prune_out_dim(optimizer, keep_indices)
        
        # Verify state was migrated
        assert layer.weight in optimizer.state
        new_state_shape = optimizer.state[layer.weight]['exp_avg'].shape
        assert new_state_shape == (4, 10)


class TestLifeLinearGrowth:
    """Growth operation tests."""
    
    def test_grow_out_dim_shape(self):
        """Test that growth increases output dimension."""
        layer = LifeLinear(10, 5)
        optimizer = optim.Adam(layer.parameters())
        
        new_size = layer.grow_out_dim(optimizer, n_new=3)
        
        assert new_size == 8
        assert layer.out_features == 8
        assert layer.weight.shape == (8, 10)
        assert layer.bias.shape == (8,)
    
    def test_grow_out_dim_forward(self):
        """Test forward pass after growth."""
        layer = LifeLinear(10, 5)
        optimizer = optim.Adam(layer.parameters())
        
        layer.grow_out_dim(optimizer, n_new=3)
        
        x = torch.randn(16, 10)
        y = layer(x)
        
        assert y.shape == (16, 8)
    
    def test_grow_mitosis(self):
        """Test growth with mitosis strategy."""
        layer = LifeLinear(10, 5)
        optimizer = optim.Adam(layer.parameters())
        
        parent_indices = torch.tensor([0, 2])
        new_size = layer.grow_out_dim(
            optimizer, 
            n_new=2, 
            strategy='mitosis',
            parent_indices=parent_indices
        )
        
        assert new_size == 7
        assert layer.out_features == 7
    
    def test_grow_in_dim_shape(self):
        """Test input dimension growth."""
        layer = LifeLinear(10, 5)
        optimizer = optim.Adam(layer.parameters())
        
        layer.grow_in_dim(optimizer, n_new=3)
        
        assert layer.in_features == 13
        assert layer.weight.shape == (5, 13)


class TestLifeLinearEdgeCases:
    """Edge case tests."""
    
    def test_prune_all_but_one(self):
        """Test pruning to minimum size."""
        layer = LifeLinear(10, 5)
        optimizer = optim.Adam(layer.parameters())
        
        keep_indices = torch.tensor([2])
        layer.prune_out_dim(optimizer, keep_indices)
        
        assert layer.out_features == 1
    
    def test_prune_nothing(self):
        """Test pruning with all indices kept."""
        layer = LifeLinear(10, 5)
        optimizer = optim.Adam(layer.parameters())
        
        keep_indices = torch.arange(5)
        old_weight = layer.weight.clone()
        
        layer.prune_out_dim(optimizer, keep_indices)
        
        assert layer.out_features == 5
        assert torch.allclose(layer.weight, old_weight)
    
    def test_grow_zero(self):
        """Test growth with n_new=0."""
        layer = LifeLinear(10, 5)
        optimizer = optim.Adam(layer.parameters())
        
        new_size = layer.grow_out_dim(optimizer, n_new=0)
        
        assert new_size == 5
        assert layer.out_features == 5
    
    def test_gradient_flow_after_surgery(self):
        """Test that gradients flow correctly after surgery."""
        layer = LifeLinear(10, 8)
        optimizer = optim.Adam(layer.parameters())
        
        # Prune
        keep_indices = torch.tensor([0, 2, 4, 6])
        layer.prune_out_dim(optimizer, keep_indices)
        
        # Forward and backward
        x = torch.randn(4, 10, requires_grad=True)
        y = layer(x)
        loss = y.sum()
        loss.backward()
        
        # Check gradients exist
        assert layer.weight.grad is not None
        assert layer.weight.grad.shape == (4, 10)
        assert x.grad is not None


class TestLifeLinearDevices:
    """Device placement tests."""
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_forward(self):
        """Test forward on CUDA."""
        layer = LifeLinear(10, 5).cuda()
        x = torch.randn(16, 10).cuda()
        y = layer(x)
        
        assert y.device.type == 'cuda'
        assert y.shape == (16, 5)
    
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
    def test_cuda_pruning(self):
        """Test pruning on CUDA."""
        layer = LifeLinear(10, 8).cuda()
        optimizer = optim.Adam(layer.parameters())
        
        keep_indices = torch.tensor([0, 2, 4, 6]).cuda()
        layer.prune_out_dim(optimizer, keep_indices)
        
        assert layer.weight.device.type == 'cuda'
        assert layer.out_features == 4


if __name__ == '__main__':
    pytest.main([__file__, '-v'])

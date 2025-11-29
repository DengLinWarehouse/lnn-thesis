import unittest
import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.core.layers import LifeLinear, LifeAdapter, LifeResidualBlock

class TestLifeLinear(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.in_features = 10
        self.out_features = 20
        self.layer = LifeLinear(self.in_features, self.out_features).to(self.device)
        # Use SGD with Momentum to test state migration
        self.optimizer = optim.SGD(self.layer.parameters(), lr=0.1, momentum=0.9)

    def test_gradient_protection_after_pruning(self):
        """Test if backward pass works after pruning."""
        # 1. Forward & Backward before pruning
        x = torch.randn(5, self.in_features).to(self.device)
        y = self.layer(x)
        loss = y.sum()
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()

        # 2. Prune indices [0, 1, 2]
        indices_to_remove = [0, 1, 2]
        self.layer.prune_out_channels(self.optimizer, indices_to_remove)

        # Check new shape
        expected_out = self.out_features - len(indices_to_remove)
        self.assertEqual(self.layer.weight.shape[0], expected_out)
        self.assertEqual(self.layer.out_features, expected_out)

        # 3. Forward & Backward after pruning
        y_new = self.layer(x)
        loss_new = y_new.sum()
        try:
            loss_new.backward()
            self.optimizer.step()
        except RuntimeError as e:
            self.fail(f"Backward pass failed after pruning: {e}")

    def test_momentum_consistency_after_pruning(self):
        """Test if momentum state is correctly sliced."""
        # 1. Generate some gradients to populate momentum buffer
        x = torch.randn(5, self.in_features).to(self.device)
        y = self.layer(x)
        loss = y.sum()
        loss.backward()
        self.optimizer.step()
        
        # Get old momentum
        old_momentum = self.optimizer.state[self.layer.weight]['momentum_buffer'].clone()
        
        # 2. Prune
        indices_to_remove = [5] # Remove index 5
        keep_indices = [i for i in range(self.out_features) if i not in indices_to_remove]
        self.layer.prune_out_channels(self.optimizer, indices_to_remove)
        
        # 3. Check new momentum
        new_momentum = self.optimizer.state[self.layer.weight]['momentum_buffer']
        expected_momentum = old_momentum.index_select(0, torch.tensor(keep_indices).to(self.device))
        
        self.assertTrue(torch.allclose(new_momentum, expected_momentum), "Momentum state mismatch after pruning")

    def test_growth_with_noise_init(self):
        """Test if growth works and initializes with noise correctly."""
        n_new = 5
        old_weight = self.layer.weight.clone()
        
        # Grow
        self.layer.grow_out_channels(self.optimizer, n_new, strategy='noise', noise_scale=1e-4)
        
        # Check shape
        self.assertEqual(self.layer.weight.shape[0], self.out_features + n_new)
        
        # Check old weights are preserved
        self.assertTrue(torch.allclose(self.layer.weight.data[:self.out_features], old_weight), "Old weights changed after growth")
        
        # Check new weights are small (noise init)
        new_part = self.layer.weight.data[self.out_features:]
        self.assertTrue(torch.abs(new_part).mean() < 1e-2, "New weights too large (not noise init?)")

    def test_optimizer_state_growth_zeros(self):
        """Test if momentum for new neurons is initialized to zero."""
        # 1. Populate momentum
        x = torch.randn(5, self.in_features).to(self.device)
        y = self.layer(x)
        loss = y.sum()
        loss.backward()
        self.optimizer.step()
        
        # 2. Grow
        n_new = 3
        self.layer.grow_out_channels(self.optimizer, n_new, strategy='noise')
        
        # 3. Check momentum
        momentum = self.optimizer.state[self.layer.weight]['momentum_buffer']
        new_momentum_part = momentum[self.out_features:self.out_features+n_new]
        
        self.assertTrue(torch.allclose(new_momentum_part, torch.zeros_like(new_momentum_part)), "New momentum should be zero")

    def test_input_dimension_pruning(self):
        """Test pruning of input dimensions (columns)."""
        # 1. Populate momentum
        x = torch.randn(5, self.in_features).to(self.device)
        y = self.layer(x)
        loss = y.sum()
        loss.backward()
        self.optimizer.step()
        
        old_momentum = self.optimizer.state[self.layer.weight]['momentum_buffer'].clone()
        
        # 2. Prune Input Dimension 0 and 2
        indices_to_remove = [0, 2]
        keep_indices = [i for i in range(self.in_features) if i not in indices_to_remove]
        
        self.layer.prune_in_channels(self.optimizer, indices_to_remove)
        
        # 3. Check shape
        self.assertEqual(self.layer.weight.shape[1], self.in_features - 2)
        
        # 4. Check momentum
        new_momentum = self.optimizer.state[self.layer.weight]['momentum_buffer']
        # Momentum shape for Linear is [Out, In] if it follows weight shape?
        # Actually SGD momentum buffer has same shape as parameter.
        expected_momentum = old_momentum.index_select(1, torch.tensor(keep_indices).to(self.device))
        
        self.assertTrue(torch.allclose(new_momentum, expected_momentum), "Input dimension momentum mismatch")

class TestLifeResidualBlock(unittest.TestCase):
    def setUp(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.block = LifeResidualBlock(10, 20, 10).to(self.device)
        
    def test_forward_pass(self):
        x = torch.randn(5, 10).to(self.device)
        y = self.block(x)
        self.assertEqual(y.shape, x.shape)
        
    def test_adapter_initialization(self):
        # Case 1: In != Out, Adapter should have projection
        block_mismatch = LifeResidualBlock(10, 20, 5).to(self.device)
        self.assertIsNotNone(block_mismatch.adapter.projection)
        
        # Case 2: In == Out, Adapter should be Identity (None projection)
        block_match = LifeResidualBlock(10, 20, 10).to(self.device)
        self.assertIsNone(block_match.adapter.projection)

if __name__ == '__main__':
    unittest.main()

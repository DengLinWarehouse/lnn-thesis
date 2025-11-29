import unittest
import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os

# Path Magic
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
src_path = os.path.join(project_root, 'src')
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from core.life_conv import LifeConv2d

class TestLifeConv2d(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def test_filter_pruning(self):
        """测试输出通道剪枝 (Filter Pruning)"""
        print("\n=== Test Conv: Filter Pruning (Dim 0) ===")
        # 3 in, 10 out, 3x3 kernel
        layer = LifeConv2d(3, 10, 3, padding=1).to(self.device)
        optimizer = optim.Adam(layer.parameters(), lr=0.1)
        
        # Train a bit
        x = torch.randn(8, 3, 32, 32).to(self.device)
        y = layer(x).mean()
        y.backward()
        optimizer.step()
        
        # Prune to 5 filters
        keep_idx = torch.arange(5, device=self.device)
        layer.prune_out_channels(keep_idx, optimizer)
        
        # Check
        self.assertEqual(layer.out_channels, 5)
        self.assertEqual(layer.weight.shape, (5, 3, 3, 3))
        # Check optimizer state
        state = optimizer.state[layer.weight]
        self.assertEqual(state['exp_avg'].shape, (5, 3, 3, 3))
        
        # Continue Forward
        y2 = layer(x)
        self.assertEqual(y2.shape, (8, 5, 32, 32))
        print("Filter Pruning OK")

    def test_channel_pruning(self):
        """测试输入通道剪枝 (Channel Pruning)"""
        print("\n=== Test Conv: Channel Pruning (Dim 1) ===")
        layer = LifeConv2d(10, 5, 3, padding=1).to(self.device)
        optimizer = optim.Adam(layer.parameters(), lr=0.1)
        
        x = torch.randn(8, 10, 32, 32).to(self.device)
        y = layer(x).mean()
        y.backward()
        optimizer.step()
        
        # Prune input to 6 channels
        keep_idx = torch.arange(6, device=self.device)
        layer.prune_in_channels(keep_idx, optimizer)
        
        self.assertEqual(layer.in_channels, 6)
        self.assertEqual(layer.weight.shape, (5, 6, 3, 3))
        # Optimizer check (dim 1)
        state = optimizer.state[layer.weight]
        self.assertEqual(state['exp_avg'].shape, (5, 6, 3, 3))
        
        # Verify forward with reduced input
        x_new = torch.randn(8, 6, 32, 32).to(self.device)
        y2 = layer(x_new)
        print("Channel Pruning OK")

    def test_cascade_system(self):
        """测试级联系统 (Conv -> Conv)"""
        print("\n=== Test Conv: Cascade System ===")
        conv1 = LifeConv2d(3, 10, 3, padding=1).to(self.device)
        conv2 = LifeConv2d(10, 5, 3, padding=1).to(self.device)
        params = list(conv1.parameters()) + list(conv2.parameters())
        optimizer = optim.Adam(params, lr=0.1)
        
        x = torch.randn(2, 3, 16, 16).to(self.device)
        
        # Forward
        out1 = conv1(x)
        out2 = conv2(out1)
        (out2.mean()).backward()
        optimizer.step()
        
        # Prune Conv1 Output -> Prune Conv2 Input
        keep_idx = torch.tensor([0, 2, 4, 6, 8], device=self.device) # Keep even indices
        
        print("Pruning Conv1 Out...")
        conv1.prune_out_channels(keep_idx, optimizer)
        print("Pruning Conv2 In...")
        conv2.prune_in_channels(keep_idx, optimizer)
        
        # Verify Dimension Match
        self.assertEqual(conv1.out_channels, 5)
        self.assertEqual(conv2.in_channels, 5)
        
        # Forward Again
        try:
            out1_new = conv1(x)
            out2_new = conv2(out1_new)
            loss = out2_new.mean()
            loss.backward()
            optimizer.step()
            print("Cascade Forward/Backward OK")
        except RuntimeError as e:
            self.fail(f"Cascade failed: {e}")

    def test_regrowth(self):
        """测试卷积生长"""
        print("\n=== Test Conv: Regrowth ===")
        layer = LifeConv2d(3, 5, 3).to(self.device)
        optimizer = optim.Adam(layer.parameters(), lr=0.1)
        
        # Pre-train to init optimizer state
        x = torch.randn(2, 3, 16, 16).to(self.device)
        (layer(x).mean()).backward()
        optimizer.step()
        
        # Grow Output
        layer.grow_out_channels(3, optimizer)
        self.assertEqual(layer.out_channels, 8)
        self.assertEqual(layer.weight.shape, (8, 3, 3, 3))
        
        # Grow Input
        layer.grow_in_channels(2, optimizer)
        self.assertEqual(layer.in_channels, 5)
        self.assertEqual(layer.weight.shape, (8, 5, 3, 3))
        
        state = optimizer.state[layer.weight]
        self.assertEqual(state['exp_avg'].shape, (8, 5, 3, 3))
        print("Regrowth OK")

if __name__ == '__main__':
    unittest.main()


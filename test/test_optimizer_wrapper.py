import unittest
import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.core.life_linear import LifeLinear
from src.core.optimizer_wrapper import EvolutionaryOptimizerWrapper

class SimpleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = LifeLinear(10, 20)
        self.fc2 = LifeLinear(20, 5) # Not LifeLinear for now, or maybe yes
        # Wrapper 只会管理 LifeLinear，如果fc2是普通Linear，它不会被prune
        # 为了测试 Global Pruning，我们放两个 LifeLinear
        
    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class TestOptimizerWrapper(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SimpleNet().to(self.device)
        self.optimizer = optim.SGD(self.model.parameters(), lr=0.01)
        self.wrapper = EvolutionaryOptimizerWrapper(self.optimizer, self.model)

    def test_auto_discovery(self):
        """测试是否找到了所有 LifeLinear 层"""
        self.assertEqual(len(self.wrapper.life_layers), 2)

    def test_fisher_accumulation(self):
        """测试 Fisher Score 是否被正确累积"""
        self.wrapper.attach_hooks()
        
        # Run some data
        x = torch.randn(5, 10).to(self.device)
        y = self.model(x)
        loss = y.sum()
        loss.backward()
        
        # Check if scores are computed
        for layer in self.wrapper.life_layers:
            score = self.wrapper.evaluators[layer].get_score()
            self.assertIsNotNone(score)
            self.assertEqual(score.shape[0], layer.out_features)
            self.assertFalse(torch.all(score == 0), "Score should not be all zero (unless gradients are zero)")
            
        self.wrapper.detach_hooks()

    def test_global_pruning_logic(self):
        """测试基于 Score 的全局剪枝"""
        self.wrapper.attach_hooks()
        
        # 1. 构造一个人为的梯度场景
        # 我们希望 fc1 的某些神经元梯度极大，某些极小
        x = torch.randn(5, 10).to(self.device)
        
        # Manually set gradients to control score
        # But we can't easily set gradients before backward.
        # We just run backward and trust random initialization to give different gradients.
        for _ in range(5):
            self.optimizer.zero_grad()
            y = self.model(x)
            loss = y.mean()
            loss.backward()
        
        self.wrapper.detach_hooks()
        
        # 2. 记录剪枝前的状态
        fc1_features_before = self.model.fc1.out_features
        fc2_features_before = self.model.fc2.out_features
        total_neurons_before = fc1_features_before + fc2_features_before
        
        # 3. 执行剪枝 (30%)
        stats = self.wrapper.prune_global(prune_ratio=0.3)
        
        # 4. 验证
        fc1_features_after = self.model.fc1.out_features
        fc2_features_after = self.model.fc2.out_features
        total_neurons_after = fc1_features_after + fc2_features_after
        
        # print(f"Pruned: {stats['total_pruned']}, Before: {total_neurons_before}, After: {total_neurons_after}")
        
        # 验证剪枝数量是否符合预期 (大约 30%)
        expected_pruned = int(total_neurons_before * 0.3)
        # 允许有 1-2 个误差 (由于取整或保留至少1个的保护逻辑)
        self.assertTrue(abs(stats['total_pruned'] - expected_pruned) <= 2)
        
        # 验证确实发生了物理变化
        self.assertTrue(total_neurons_after < total_neurons_before)

    def test_growth(self):
        """测试生长功能"""
        fc1_before = self.model.fc1.out_features
        
        # Grow 10%
        self.wrapper.grow_global(grow_ratio=0.1)
        
        fc1_after = self.model.fc1.out_features
        
        self.assertTrue(fc1_after >= fc1_before)

if __name__ == '__main__':
    unittest.main()


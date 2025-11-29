import unittest
import torch
import torch.nn as nn
import torch.optim as optim
import sys
import os

# 路径黑魔法：将 src 加入 sys.path
# 当前文件在 DynamicPhysicalSparsity/test/
# src 在 DynamicPhysicalSparsity/src/
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
src_path = os.path.join(project_root, 'src')

if src_path not in sys.path:
    sys.path.insert(0, src_path)

from core.life_linear import LifeLinear

class TestOptimizerStability(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
    def test_pruning_stability(self):
        """测试剪枝后优化器是否稳定"""
        print("\n=== Test 1: Pruning Stability ===")
        
        # 1. 初始化简单网络
        layer = LifeLinear(10, 20).to(self.device)
        optimizer = optim.Adam(layer.parameters(), lr=0.1)
        
        # 2. 模拟训练 (5步)
        input_data = torch.randn(32, 10).to(self.device)
        for i in range(5):
            optimizer.zero_grad()
            output = layer(input_data)
            loss = output.mean()
            loss.backward()
            optimizer.step()
            print(f"Step {i}: Loss {loss.item():.4f}")
            
        # 记录剪枝前的参数状态
        old_weight_id = id(layer.weight)
        # 获取第0个神经元的动量，以此作为标记
        # 注意：这里假设 optimizer.state 已经初始化
        param_state = optimizer.state[layer.weight]
        self.assertTrue('exp_avg' in param_state, "Optimizer state missing!")
        old_momentum_0 = param_state['exp_avg'][0].clone() # 记录第0行的动量
            
        # 3. 执行剪枝
        # 保留前 10 个神经元，删除后 10 个
        keep_indices = torch.arange(10, device=self.device)
        print("Pruning: 20 -> 10 neurons")
        layer.prune_out_dim(keep_indices, optimizer)
        
        # 4. 验证结构变化
        self.assertEqual(layer.out_features, 10)
        self.assertEqual(layer.weight.shape[0], 10)
        self.assertNotEqual(id(layer.weight), old_weight_id, "Parameter object must be replaced")
        
        # 5. 验证优化器状态迁移
        # 检查新参数是否在优化器中
        self.assertTrue(layer.weight in optimizer.state, "New parameter not in optimizer state")
        # 检查旧参数是否已移除
        # 注意：我们需要保存引用才能检查，但理论上 state 字典里不应该有旧对象了
        # 这里主要检查新状态的形状
        new_state = optimizer.state[layer.weight]
        self.assertEqual(new_state['exp_avg'].shape[0], 10, "Optimizer state shape mismatch")
        
        # 6. 验证数值一致性
        # 剪枝后的第0个神经元动量应该和之前一样
        diff = (new_state['exp_avg'][0] - old_momentum_0).abs().sum()
        self.assertLess(diff, 1e-6, "Momentum value corrupted during migration")
        print("Momentum Check: OK")
        
        # 7. 再次训练 (崩溃测试)
        print("Resuming training...")
        try:
            for i in range(5):
                optimizer.zero_grad()
                output = layer(input_data)
                loss = output.mean()
                loss.backward()
                optimizer.step()
                print(f"Post-Prune Step {i}: Loss {loss.item():.4f}")
        except RuntimeError as e:
            self.fail(f"Optimizer crashed after pruning: {e}")

    def test_regrowth_stability(self):
        """测试再生后优化器是否稳定"""
        print("\n=== Test 2: Regrowth Stability ===")
        
        layer = LifeLinear(10, 10).to(self.device)
        optimizer = optim.Adam(layer.parameters(), lr=0.1)
        
        # 预训练
        input_data = torch.randn(32, 10).to(self.device)
        output = layer(input_data)
        output.mean().backward()
        optimizer.step()
        
        # 记录旧动量
        old_state = optimizer.state[layer.weight]
        old_momentum_norm = old_state['exp_avg'].norm().item()
        
        # 再生
        print("Growing: 10 -> 15 neurons")
        layer.grow_out_dim(5, optimizer)
        
        self.assertEqual(layer.out_features, 15)
        
        # 检查新状态
        new_state = optimizer.state[layer.weight]
        self.assertEqual(new_state['exp_avg'].shape[0], 15)
        
        # 验证零初始化策略
        # 新增的最后5行，动量应该全为0
        new_part_momentum = new_state['exp_avg'][10:]
        self.assertEqual(new_part_momentum.abs().sum().item(), 0.0, "New neurons must have zero momentum")
        
        # 继续训练
        print("Resuming training...")
        try:
            optimizer.zero_grad()
            output = layer(input_data)
            loss = output.mean()
            loss.backward()
            optimizer.step()
            print("Training continued successfully")
        except RuntimeError as e:
            self.fail(f"Optimizer crashed after regrowth: {e}")

if __name__ == '__main__':
    unittest.main()


"""
统一进化层测试 - UnifiedLifeLinear & UnifiedLifeConv2d
======================================================

测试在同一个层上同时进行神经元级和连接级的剪枝/生长。

验证核心问题：神经元级进化和连接级进化是否可以在同一层协同工作？
答案：是的！统一进化层证明了这一点。

创建日期: 2025-12-21
"""

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import torch
import torch.nn as nn
import unittest


class TestUnifiedLifeLinear(unittest.TestCase):
    """测试 UnifiedLifeLinear"""
    
    def setUp(self):
        """测试前准备"""
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
    
    def test_basic_forward(self):
        """测试基本前向传播"""
        from src.core.unified_life_linear import UnifiedLifeLinear
        
        layer = UnifiedLifeLinear(64, 32, bias=True)
        x = torch.randn(4, 64)
        y = layer(x)
        
        self.assertEqual(y.shape, (4, 32))
        print("[PASS] UnifiedLifeLinear forward pass")
    
    def test_connection_prune(self):
        """测试连接级剪枝"""
        from src.core.unified_life_linear import UnifiedLifeLinear
        
        layer = UnifiedLifeLinear(64, 32, bias=True)
        optimizer = torch.optim.Adam(layer.parameters())
        
        # 模拟训练
        x = torch.randn(4, 64)
        layer.attach_importance_hooks()
        y = layer(x)
        loss = y.sum()
        loss.backward()
        layer.detach_importance_hooks()
        
        # 连接级剪枝
        before = layer.num_connections
        pruned = layer.prune_connections(optimizer, prune_ratio=0.3)
        after = layer.num_connections
        
        self.assertGreater(pruned, 0)
        self.assertEqual(after, before - pruned)
        print(f"[PASS] Connection prune: {before} -> {after} (-{pruned}), sparsity={layer.sparsity:.1%}")
    
    def test_neuron_prune(self):
        """测试神经元级剪枝"""
        from src.core.unified_life_linear import UnifiedLifeLinear
        
        layer = UnifiedLifeLinear(64, 32, bias=True)
        optimizer = torch.optim.Adam(layer.parameters())
        
        # 模拟训练
        x = torch.randn(4, 64)
        layer.attach_importance_hooks()
        y = layer(x)
        loss = y.sum()
        loss.backward()
        layer.detach_importance_hooks()
        
        # 神经元级剪枝
        before = layer.out_features
        pruned = layer.prune_neurons(optimizer, prune_ratio=0.2)
        after = layer.out_features
        
        self.assertGreater(pruned, 0)
        self.assertEqual(after, before - pruned)
        print(f"[PASS] Neuron prune: {before} -> {after} (-{pruned}), neuron_sparsity={layer.neuron_sparsity:.1%}")
    
    def test_connection_grow(self):
        """测试连接级生长"""
        from src.core.unified_life_linear import UnifiedLifeLinear
        
        layer = UnifiedLifeLinear(64, 32, bias=True)
        optimizer = torch.optim.Adam(layer.parameters())
        
        # 先剪枝以创造生长空间
        x = torch.randn(4, 64)
        layer.attach_importance_hooks()
        y = layer(x)
        loss = y.sum()
        loss.backward()
        layer.detach_importance_hooks()
        
        layer.prune_connections(optimizer, prune_ratio=0.3)
        
        # 连接级生长
        before = layer.num_connections
        grown = layer.grow_connections(optimizer, n_new=100)
        after = layer.num_connections
        
        self.assertGreater(grown, 0)
        self.assertEqual(after, before + grown)
        print(f"[PASS] Connection grow: {before} -> {after} (+{grown})")
    
    def test_neuron_grow_mitosis(self):
        """测试神经元级生长（Mitosis）"""
        from src.core.unified_life_linear import UnifiedLifeLinear
        
        layer = UnifiedLifeLinear(64, 32, bias=True)
        optimizer = torch.optim.Adam(layer.parameters())
        
        # 模拟训练
        x = torch.randn(4, 64)
        layer.attach_importance_hooks()
        y = layer(x)
        loss = y.sum()
        loss.backward()
        layer.detach_importance_hooks()
        
        # 神经元级生长（Mitosis）
        before = layer.out_features
        grown = layer.grow_neurons(optimizer, n_new=5, strategy='mitosis')
        after = layer.out_features
        
        self.assertGreater(grown, 0)
        self.assertEqual(after, before + grown)
        print(f"[PASS] Neuron grow (Mitosis): {before} -> {after} (+{grown})")
    
    def test_unified_evolve(self):
        """测试统一进化接口"""
        from src.core.unified_life_linear import UnifiedLifeLinear
        
        layer = UnifiedLifeLinear(64, 32, bias=True)
        optimizer = torch.optim.Adam(layer.parameters())
        
        # 模拟训练
        x = torch.randn(4, 64)
        layer.attach_importance_hooks()
        y = layer(x)
        loss = y.sum()
        loss.backward()
        layer.detach_importance_hooks()
        
        print("\n--- Unified Evolution Test ---")
        print(f"Before: neurons={layer.out_features}, connections={layer.num_connections}")
        
        # 统一进化
        stats = layer.evolve(
            optimizer,
            neuron_prune_ratio=0.1,
            connection_prune_ratio=0.2,
            neuron_grow_ratio=0.5,
            connection_grow_ratio=0.3,
        )
        
        print(f"After: neurons={layer.out_features}, connections={layer.num_connections}")
        print(f"Stats: {stats}")
        
        self.assertIn('pruned_connections', stats)
        self.assertIn('pruned_neurons_active', stats)
        self.assertIn('grown_connections', stats)
        self.assertIn('grown_neurons', stats)
        print("[PASS] Unified evolve interface works!")
    
    def test_forward_after_evolution(self):
        """测试进化后的前向传播"""
        from src.core.unified_life_linear import UnifiedLifeLinear
        
        layer = UnifiedLifeLinear(64, 32, bias=True)
        optimizer = torch.optim.Adam(layer.parameters())
        
        # 模拟训练
        x = torch.randn(4, 64)
        layer.attach_importance_hooks()
        y1 = layer(x)
        loss = y1.sum()
        loss.backward()
        layer.detach_importance_hooks()
        
        # 统一进化
        layer.evolve(
            optimizer,
            neuron_prune_ratio=0.2,
            connection_prune_ratio=0.3,
            neuron_grow_ratio=0.5,
            connection_grow_ratio=0.3,
        )
        
        # 再次前向传播
        y2 = layer(x)
        self.assertEqual(y2.shape[0], 4)
        self.assertEqual(y2.shape[1], layer.out_features)
        
        print(f"[PASS] Forward after evolution: output shape = {y2.shape}")


class TestUnifiedLifeConv2d(unittest.TestCase):
    """测试 UnifiedLifeConv2d"""
    
    def setUp(self):
        torch.manual_seed(42)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(42)
    
    def test_basic_forward(self):
        """测试基本前向传播"""
        from src.core.unified_life_conv import UnifiedLifeConv2d
        
        layer = UnifiedLifeConv2d(3, 16, kernel_size=3, padding=1)
        x = torch.randn(2, 3, 32, 32)
        y = layer(x)
        
        self.assertEqual(y.shape, (2, 16, 32, 32))
        print("[PASS] UnifiedLifeConv2d forward pass")
    
    def test_unified_evolve(self):
        """测试统一进化接口"""
        from src.core.unified_life_conv import UnifiedLifeConv2d
        
        layer = UnifiedLifeConv2d(3, 16, kernel_size=3, padding=1)
        optimizer = torch.optim.Adam(layer.parameters())
        
        # 模拟训练
        x = torch.randn(2, 3, 32, 32)
        layer.attach_importance_hooks()
        y = layer(x)
        loss = y.sum()
        loss.backward()
        layer.detach_importance_hooks()
        
        print("\n--- Unified Conv Evolution Test ---")
        print(f"Before: filters={layer.out_channels}, connections={layer.num_connections}")
        
        # 统一进化
        stats = layer.evolve(
            optimizer,
            filter_prune_ratio=0.1,
            connection_prune_ratio=0.2,
            filter_grow_ratio=0.5,
            connection_grow_ratio=0.3,
        )
        
        print(f"After: filters={layer.out_channels}, connections={layer.num_connections}")
        print(f"Stats: {stats}")
        
        self.assertIn('pruned_connections', stats)
        self.assertIn('pruned_filters_active', stats)
        print("[PASS] UnifiedLifeConv2d evolve works!")
    
    def test_forward_after_evolution(self):
        """测试进化后的前向传播"""
        from src.core.unified_life_conv import UnifiedLifeConv2d
        
        layer = UnifiedLifeConv2d(3, 16, kernel_size=3, padding=1)
        optimizer = torch.optim.Adam(layer.parameters())
        
        x = torch.randn(2, 3, 32, 32)
        layer.attach_importance_hooks()
        y1 = layer(x)
        loss = y1.sum()
        loss.backward()
        layer.detach_importance_hooks()
        
        # 进化
        layer.evolve(
            optimizer,
            filter_prune_ratio=0.2,
            connection_prune_ratio=0.3,
            filter_grow_ratio=0.5,
            connection_grow_ratio=0.3,
        )
        
        # 再次前向
        y2 = layer(x)
        self.assertEqual(y2.shape[0], 2)
        self.assertEqual(y2.shape[1], layer.out_channels)
        self.assertEqual(y2.shape[2], 32)
        self.assertEqual(y2.shape[3], 32)
        
        print(f"[PASS] Conv forward after evolution: {y2.shape}")


class TestHybridGranularity(unittest.TestCase):
    """测试真正的混合粒度：在同一层同时进行神经元级和连接级进化"""
    
    def test_same_layer_hybrid_evolution(self):
        """测试在同一层上同时进行神经元级和连接级进化"""
        from src.core.unified_life_linear import UnifiedLifeLinear
        
        print("\n" + "="*60)
        print("测试核心问题：神经元级 + 连接级能否在同一层协同工作？")
        print("="*60)
        
        layer = UnifiedLifeLinear(128, 64, bias=True)
        optimizer = torch.optim.Adam(layer.parameters())
        
        # 多轮进化测试
        for epoch in range(3):
            # 模拟训练
            x = torch.randn(8, 128)
            layer.attach_importance_hooks()
            y = layer(x)
            loss = y.sum()
            loss.backward()
            layer.detach_importance_hooks()
            
            print(f"\n--- Epoch {epoch + 1} ---")
            print(f"Before: neurons={layer.out_features}, connections={layer.num_connections}, "
                  f"sparsity={layer.sparsity:.1%}")
            
            # 统一进化：同时进行神经元级和连接级操作
            stats = layer.evolve(
                optimizer,
                neuron_prune_ratio=0.1,       # 10% 神经元剪枝
                connection_prune_ratio=0.2,    # 20% 连接剪枝
                neuron_grow_ratio=0.5,         # 50% 神经元再生
                connection_grow_ratio=0.3,     # 30% 连接再生
            )
            
            print(f"After: neurons={layer.out_features}, connections={layer.num_connections}, "
                  f"sparsity={layer.sparsity:.1%}")
            print(f"  - Pruned connections: {stats['pruned_connections']}")
            print(f"  - Pruned neurons (passive): {stats['pruned_neurons_passive']}")
            print(f"  - Pruned neurons (active): {stats['pruned_neurons_active']}")
            print(f"  - Grown connections: {stats['grown_connections']}")
            print(f"  - Grown neurons: {stats['grown_neurons']}")
            
            # 验证前向传播仍然正常
            y = layer(x)
            self.assertEqual(y.shape[0], 8)
            self.assertEqual(y.shape[1], layer.out_features)
        
        print("\n" + "="*60)
        print("结论：神经元级和连接级进化可以在同一层协同工作！")
        print("="*60)
        print("[PASS] Hybrid granularity evolution on same layer!")


class TestCUDASupport(unittest.TestCase):
    """测试 CUDA 支持"""
    
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_unified_layer_on_cuda(self):
        """测试统一进化层在 CUDA 上的运行"""
        from src.core.unified_life_linear import UnifiedLifeLinear
        from src.core.unified_life_conv import UnifiedLifeConv2d
        
        device = torch.device('cuda')
        
        # Linear
        linear = UnifiedLifeLinear(64, 32).to(device)
        x_lin = torch.randn(4, 64, device=device)
        y_lin = linear(x_lin)
        self.assertEqual(y_lin.device.type, 'cuda')
        
        # Conv2d
        conv = UnifiedLifeConv2d(3, 16, kernel_size=3, padding=1).to(device)
        x_conv = torch.randn(2, 3, 32, 32, device=device)
        y_conv = conv(x_conv)
        self.assertEqual(y_conv.device.type, 'cuda')
        
        print("[PASS] Unified layers work on CUDA!")


if __name__ == '__main__':
    print("=" * 60)
    print("统一进化层测试 - UnifiedLifeLinear & UnifiedLifeConv2d")
    print("=" * 60)
    print("\n核心问题：神经元级进化和连接级进化能否在同一层协同工作？")
    print("答案：是的！统一进化层实现了这一融合。\n")
    
    unittest.main(verbosity=2)


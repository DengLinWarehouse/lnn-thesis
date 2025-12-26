"""
LNNResNet 单元测试
==================

测试内容：
1. 模型创建和前向传播
2. 连接级进化
3. Filter 级进化（内部维度）
4. 级联同步
5. 统计信息

运行方式：
    python -m pytest test/test_lnn_resnet.py -v
    或
    python test/test_lnn_resnet.py

创建日期: 2025-12-23
"""

import unittest
import torch
import torch.nn as nn
import sys
import os

# 添加项目根目录到 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.unified_life_conv import UnifiedLifeConv2d
from src.core.unified_life_batchnorm import UnifiedLifeBatchNorm2d
from src.core.unified_life_adapter import UnifiedLifeAdapter
from src.models.lnn_bottleneck import LNNBottleneck
from src.models.lnn_basic_block import LNNBasicBlock
from src.models.lnn_resnet import (
    LNNResNet,
    LNNResNet18,
    LNNResNet34,
    LNNResNet50,
    LNNResNet18_CIFAR,
    LNNResNet50_CIFAR,
)


class TestUnifiedLifeBatchNorm2d(unittest.TestCase):
    """测试 UnifiedLifeBatchNorm2d"""
    
    def test_forward(self):
        """测试前向传播"""
        bn = UnifiedLifeBatchNorm2d(64)
        x = torch.randn(2, 64, 8, 8)
        
        bn.train()
        out = bn(x)
        self.assertEqual(out.shape, (2, 64, 8, 8))
        
        bn.eval()
        out = bn(x)
        self.assertEqual(out.shape, (2, 64, 8, 8))
    
    def test_sync_prune(self):
        """测试同步剪枝"""
        bn = UnifiedLifeBatchNorm2d(64)
        optimizer = torch.optim.Adam(bn.parameters())
        
        # 剪枝到 48 个通道
        keep_indices = torch.arange(48)
        n_pruned = bn.sync_prune(optimizer, keep_indices)
        
        self.assertEqual(n_pruned, 16)
        self.assertEqual(bn.num_features, 48)
        self.assertEqual(bn.weight.shape[0], 48)
        self.assertEqual(bn.bias.shape[0], 48)
        self.assertEqual(bn.running_mean.shape[0], 48)
        self.assertEqual(bn.running_var.shape[0], 48)
    
    def test_sync_grow(self):
        """测试同步生长"""
        bn = UnifiedLifeBatchNorm2d(64)
        optimizer = torch.optim.Adam(bn.parameters())
        
        n_grown = bn.sync_grow(optimizer, 16)
        
        self.assertEqual(n_grown, 16)
        self.assertEqual(bn.num_features, 80)
        self.assertEqual(bn.weight.shape[0], 80)


class TestUnifiedLifeAdapter(unittest.TestCase):
    """测试 UnifiedLifeAdapter"""
    
    def test_forward_same_dim(self):
        """测试同维度前向传播"""
        adapter = UnifiedLifeAdapter(64, 64, stride=1)
        x = torch.randn(2, 64, 8, 8)
        out = adapter(x)
        self.assertEqual(out.shape, (2, 64, 8, 8))
    
    def test_forward_diff_dim(self):
        """测试不同维度前向传播"""
        adapter = UnifiedLifeAdapter(64, 128, stride=2)
        x = torch.randn(2, 64, 16, 16)
        out = adapter(x)
        self.assertEqual(out.shape, (2, 128, 8, 8))
    
    def test_sync_output_prune(self):
        """测试输出同步剪枝"""
        adapter = UnifiedLifeAdapter(64, 128, stride=1)
        optimizer = torch.optim.Adam(adapter.parameters())
        
        keep_indices = torch.arange(100)
        n_pruned = adapter.sync_output_prune(optimizer, keep_indices)
        
        self.assertEqual(n_pruned, 28)
        self.assertEqual(adapter.out_channels, 100)


class TestLNNBottleneck(unittest.TestCase):
    """测试 LNNBottleneck"""
    
    def test_forward_same_dim(self):
        """测试同维度前向传播"""
        block = LNNBottleneck(256, 256)
        x = torch.randn(2, 256, 8, 8)
        out = block(x)
        self.assertEqual(out.shape, (2, 256, 8, 8))
    
    def test_forward_diff_dim(self):
        """测试不同维度前向传播"""
        block = LNNBottleneck(256, 512, stride=2)
        x = torch.randn(2, 256, 16, 16)
        out = block(x)
        self.assertEqual(out.shape, (2, 512, 8, 8))
    
    def test_evolve_connections(self):
        """测试连接级进化"""
        block = LNNBottleneck(256, 256)
        optimizer = torch.optim.Adam(block.parameters())
        
        # 执行进化前的稀疏度
        initial_sparsity = block.total_sparsity
        self.assertEqual(initial_sparsity, 0.0)
        
        # 挂载钩子并执行一次前向和反向
        block.attach_importance_hooks()
        x = torch.randn(2, 256, 8, 8)
        loss = block(x).sum()
        loss.backward()
        
        # 执行连接级进化
        stats = block.evolve(
            optimizer,
            connection_prune_ratio=0.1,
            connection_grow_ratio=0.5
        )
        
        # 验证稀疏度增加
        self.assertGreater(block.total_sparsity, 0)
        
        block.detach_importance_hooks()
    
    def test_internal_dimension_evolution(self):
        """测试内部维度进化"""
        block = LNNBottleneck(256, 256)
        optimizer = torch.optim.Adam(block.parameters())
        
        initial_mid = block.conv2.out_channels
        self.assertEqual(initial_mid, 64)  # 256 / 4 = 64
        
        # 挂载钩子
        block.attach_importance_hooks()
        
        # 执行前向和反向
        x = torch.randn(2, 256, 8, 8)
        loss = block(x).sum()
        loss.backward()
        
        # 执行 filter 级进化
        stats = block.evolve(
            optimizer,
            filter_prune_ratio=0.2,
            evolve_internal=True
        )
        
        # 验证内部维度变化
        if stats['internal_dim_changed']:
            self.assertLess(block.conv2.out_channels, initial_mid)
        
        block.detach_importance_hooks()


class TestLNNBasicBlock(unittest.TestCase):
    """测试 LNNBasicBlock"""
    
    def test_forward_same_dim(self):
        """测试同维度前向传播"""
        block = LNNBasicBlock(64, 64)
        x = torch.randn(2, 64, 8, 8)
        out = block(x)
        self.assertEqual(out.shape, (2, 64, 8, 8))
    
    def test_forward_diff_dim(self):
        """测试不同维度前向传播"""
        block = LNNBasicBlock(64, 128, stride=2)
        x = torch.randn(2, 64, 16, 16)
        out = block(x)
        self.assertEqual(out.shape, (2, 128, 8, 8))
    
    def test_evolve_connections(self):
        """测试连接级进化"""
        block = LNNBasicBlock(64, 64)
        optimizer = torch.optim.Adam(block.parameters())
        
        block.attach_importance_hooks()
        x = torch.randn(2, 64, 8, 8)
        loss = block(x).sum()
        loss.backward()
        
        stats = block.evolve(
            optimizer,
            connection_prune_ratio=0.1
        )
        
        self.assertGreater(block.total_sparsity, 0)
        block.detach_importance_hooks()


class TestLNNResNet(unittest.TestCase):
    """测试 LNNResNet"""
    
    def test_resnet18_cifar_forward(self):
        """测试 ResNet-18 CIFAR 前向传播"""
        model = LNNResNet18_CIFAR(num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        out = model(x)
        self.assertEqual(out.shape, (2, 10))
    
    def test_resnet50_cifar_forward(self):
        """测试 ResNet-50 CIFAR 前向传播"""
        model = LNNResNet50_CIFAR(num_classes=10)
        x = torch.randn(2, 3, 32, 32)
        out = model(x)
        self.assertEqual(out.shape, (2, 10))
    
    def test_resnet18_imagenet_forward(self):
        """测试 ResNet-18 ImageNet 前向传播"""
        model = LNNResNet18(num_classes=1000)
        x = torch.randn(2, 3, 224, 224)
        out = model(x)
        self.assertEqual(out.shape, (2, 1000))
    
    def test_resnet50_imagenet_forward(self):
        """测试 ResNet-50 ImageNet 前向传播"""
        model = LNNResNet50(num_classes=1000)
        x = torch.randn(1, 3, 224, 224)  # 使用较小 batch 节省内存
        out = model(x)
        self.assertEqual(out.shape, (1, 1000))
    
    def test_evolve_resnet18_cifar(self):
        """测试 ResNet-18 CIFAR 进化"""
        model = LNNResNet18_CIFAR(num_classes=10)
        optimizer = torch.optim.Adam(model.parameters())
        
        # 初始稀疏度为 0
        self.assertEqual(model.total_sparsity, 0.0)
        
        # 挂载钩子
        model.attach_importance_hooks()
        
        # 前向和反向
        x = torch.randn(2, 3, 32, 32)
        loss = model(x).sum()
        loss.backward()
        
        # 执行进化（同时测试连接级和神经元级）
        stats = model.evolve(
            optimizer,
            connection_prune_ratio=0.1,
            connection_grow_ratio=0.5,
            filter_prune_ratio=0.1,  # 神经元级剪枝
            filter_grow_ratio=0.5,   # 神经元级生长
            evolve_internal_dims=True  # 进化内部维度
        )
        
        # 验证稀疏度增加
        self.assertGreater(model.total_sparsity, 0)
        
        # 验证进化后仍可前向传播
        out = model(x)
        self.assertEqual(out.shape, (2, 10))
        
        model.detach_importance_hooks()
    
    def test_evolve_resnet50_cifar_hybrid(self):
        """测试 ResNet-50 CIFAR 混合进化（神经元级 + 连接级）"""
        model = LNNResNet50_CIFAR(num_classes=10)
        optimizer = torch.optim.Adam(model.parameters())
        
        # 挂载钩子
        model.attach_importance_hooks()
        
        # 前向和反向
        x = torch.randn(2, 3, 32, 32)
        loss = model(x).sum()
        loss.backward()
        
        print("\n========== 混合进化测试开始 ==========")
        
        # 执行混合进化
        stats = model.evolve(
            optimizer,
            connection_prune_ratio=0.1,   # 连接级剪枝
            connection_grow_ratio=0.5,    # 连接级生长
            filter_prune_ratio=0.1,       # 神经元级剪枝
            filter_grow_ratio=0.5,        # 神经元级生长
            evolve_internal_dims=True     # 进化内部维度
        )
        
        print("========== 混合进化测试结束 ==========\n")
        
        # 验证稀疏度增加
        self.assertGreater(model.total_sparsity, 0)
        
        # 验证进化后仍可前向传播
        out = model(x)
        self.assertEqual(out.shape, (2, 10))
        self.assertFalse(torch.isnan(out).any())
        
        model.detach_importance_hooks()
    
    def test_get_stats(self):
        """测试统计信息"""
        model = LNNResNet18_CIFAR(num_classes=10)
        stats = model.get_stats()
        
        self.assertIn('model', stats)
        self.assertIn('total_sparsity', stats)
        self.assertIn('num_parameters', stats)
    
    def test_get_all_unified_layers(self):
        """测试获取所有统一进化层"""
        model = LNNResNet18_CIFAR(num_classes=10)
        layers = model.get_all_unified_layers()
        
        # ResNet-18: 1 (stem) + 8*2 (blocks) + 1 (fc) = 18 层
        # 但每个 BasicBlock 有 2 个 conv + 可能的 adapter
        self.assertGreater(len(layers), 10)


class TestGradientFlow(unittest.TestCase):
    """测试梯度流"""
    
    def test_gradient_flow_bottleneck(self):
        """测试 Bottleneck 梯度流"""
        block = LNNBottleneck(256, 256)
        x = torch.randn(2, 256, 8, 8, requires_grad=True)
        
        out = block(x)
        loss = out.sum()
        loss.backward()
        
        # 验证梯度存在
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())
        
        # 验证参数梯度存在
        for name, param in block.named_parameters():
            self.assertIsNotNone(param.grad, f"{name} has no gradient")
            self.assertFalse(torch.isnan(param.grad).any(), f"{name} has NaN gradient")
    
    def test_gradient_flow_resnet(self):
        """测试 ResNet 梯度流"""
        model = LNNResNet18_CIFAR(num_classes=10)
        x = torch.randn(2, 3, 32, 32, requires_grad=True)
        
        out = model(x)
        loss = out.sum()
        loss.backward()
        
        self.assertIsNotNone(x.grad)
        self.assertFalse(torch.isnan(x.grad).any())


class TestEvolutionStability(unittest.TestCase):
    """测试进化稳定性"""
    
    def test_multiple_evolution_cycles(self):
        """测试多次进化循环（使用 ResNet-50 Bottleneck 以展示神经元级进化）"""
        # 使用 ResNet-50 来测试，因为 Bottleneck 有内部维度可以进化
        model = LNNResNet50_CIFAR(num_classes=10)
        optimizer = torch.optim.Adam(model.parameters())
        
        model.attach_importance_hooks()
        
        print("\n========== 多轮混合进化测试 ==========")
        
        for i in range(3):
            print(f"\n--- 第 {i+1} 轮进化 ---")
            
            # 前向和反向
            x = torch.randn(2, 3, 32, 32)
            loss = model(x).sum()
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            
            # 混合进化（同时测试连接级和神经元级）
            stats = model.evolve(
                optimizer,
                connection_prune_ratio=0.05,    # 连接级剪枝
                connection_grow_ratio=0.5,      # 连接级生长
                filter_prune_ratio=0.05,        # 神经元级剪枝
                filter_grow_ratio=0.5,          # 神经元级生长
                evolve_internal_dims=True       # 进化内部维度
            )
            
            # 验证模型仍可工作
            out = model(x)
            self.assertEqual(out.shape, (2, 10))
            self.assertFalse(torch.isnan(out).any())
            
            print(f"当前稀疏度: {model.total_sparsity:.1%}")
        
        print("\n========== 测试结束 ==========\n")
        
        model.detach_importance_hooks()
        
        # 验证最终稀疏度合理
        self.assertGreater(model.total_sparsity, 0)
        self.assertLess(model.total_sparsity, 0.5)


def run_tests():
    """运行所有测试"""
    # 设置随机种子
    torch.manual_seed(42)
    
    # 创建测试套件
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    
    # 添加测试类
    suite.addTests(loader.loadTestsFromTestCase(TestUnifiedLifeBatchNorm2d))
    suite.addTests(loader.loadTestsFromTestCase(TestUnifiedLifeAdapter))
    suite.addTests(loader.loadTestsFromTestCase(TestLNNBottleneck))
    suite.addTests(loader.loadTestsFromTestCase(TestLNNBasicBlock))
    suite.addTests(loader.loadTestsFromTestCase(TestLNNResNet))
    suite.addTests(loader.loadTestsFromTestCase(TestGradientFlow))
    suite.addTests(loader.loadTestsFromTestCase(TestEvolutionStability))
    
    # 运行测试
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # 返回结果
    return result.wasSuccessful()


if __name__ == '__main__':
    success = run_tests()
    sys.exit(0 if success else 1)


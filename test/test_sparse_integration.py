"""
连接级物理剪枝集成测试
======================

验证 SparseLifeLinear 和 SparseLifeConv2d 与项目的完整集成。

测试内容：
1. 模块导入
2. 层创建和前向传播
3. 连接剪枝和生长
4. 优化器状态迁移
5. 级联同步
6. 与 EvolutionaryOptimizerWrapper 集成

运行方式:
    python test/test_sparse_integration.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import torch.optim as optim


def test_imports():
    """测试所有模块可正确导入"""
    print("=" * 50)
    print("测试 1: 模块导入")
    print("=" * 50)
    
    try:
        from src.core import (
            LifeLinear, LifeConv2d,
            SparseLifeLinear, SparseLifeConv2d,
            ConnectionImportanceEvaluator,
            ConvConnectionImportanceEvaluator,
            EvolutionaryOptimizerWrapper,
            SparseEvolutionaryWrapper,
        )
        print("✅ 所有核心模块导入成功")
        return True
    except ImportError as e:
        print(f"❌ 导入失败: {e}")
        return False


def test_sparse_linear_basic():
    """测试 SparseLifeLinear 基本功能"""
    print("\n" + "=" * 50)
    print("测试 2: SparseLifeLinear 基本功能")
    print("=" * 50)
    
    from src.core import SparseLifeLinear
    
    # 创建层
    layer = SparseLifeLinear(64, 32, bias=True)
    print(f"创建层: in={layer.in_features}, out={layer.out_features}")
    print(f"初始连接数: {layer.num_connections}")
    print(f"初始稀疏度: {layer.sparsity:.1%}")
    
    # 前向传播
    x = torch.randn(8, 64)
    y = layer(x)
    print(f"前向传播: {x.shape} -> {y.shape}")
    
    # 反向传播
    loss = y.sum()
    loss.backward()
    print(f"反向传播: grad shape = {layer.weight_values.grad.shape}")
    
    print("✅ SparseLifeLinear 基本功能正常")
    return True


def test_sparse_conv_basic():
    """测试 SparseLifeConv2d 基本功能"""
    print("\n" + "=" * 50)
    print("测试 3: SparseLifeConv2d 基本功能")
    print("=" * 50)
    
    from src.core import SparseLifeConv2d
    
    # 创建层
    layer = SparseLifeConv2d(3, 16, kernel_size=3, padding=1)
    print(f"创建层: in={layer.in_channels}, out={layer.out_channels}, kernel={layer.kernel_size}")
    print(f"初始连接数: {layer.num_connections}")
    print(f"初始稀疏度: {layer.sparsity:.1%}")
    
    # 前向传播
    x = torch.randn(4, 3, 32, 32)
    y = layer(x)
    print(f"前向传播: {x.shape} -> {y.shape}")
    
    # 反向传播
    loss = y.sum()
    loss.backward()
    print(f"反向传播: grad shape = {layer.connection_weights.grad.shape}")
    
    print("✅ SparseLifeConv2d 基本功能正常")
    return True


def test_pruning_and_growth():
    """测试剪枝和生长功能"""
    print("\n" + "=" * 50)
    print("测试 4: 剪枝和生长功能")
    print("=" * 50)
    
    from src.core import SparseLifeLinear, ConnectionImportanceEvaluator
    
    layer = SparseLifeLinear(64, 32)
    optimizer = optim.Adam(layer.parameters(), lr=0.001)
    evaluator = ConnectionImportanceEvaluator(layer)
    evaluator.attach()
    
    # 模拟训练
    for _ in range(5):
        x = torch.randn(4, 64)
        y = layer(x)
        loss = y.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    print(f"训练后连接数: {layer.num_connections}")
    
    # 剪枝
    keep_mask = layer.get_pruning_candidates(prune_ratio=0.2)
    num_pruned = layer.prune_connections(optimizer, keep_mask)
    print(f"剪枝后: 删除 {num_pruned} 个连接, 剩余 {layer.num_connections}")
    print(f"稀疏度: {layer.sparsity:.1%}")
    
    # 生长
    new_edges = layer.get_growth_candidates(num_grow=100)
    num_grown = layer.grow_connections(optimizer, new_edges)
    print(f"生长后: 添加 {num_grown} 个连接, 总计 {layer.num_connections}")
    
    evaluator.detach()
    print("✅ 剪枝和生长功能正常")
    return True


def test_cascade_sync():
    """测试级联同步功能"""
    print("\n" + "=" * 50)
    print("测试 5: 级联同步功能")
    print("=" * 50)
    
    from src.core import SparseLifeLinear, SparseEvolutionaryWrapper
    
    # 创建多层模型
    class TestModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = SparseLifeLinear(64, 32)
            self.fc2 = SparseLifeLinear(32, 16)
            self.fc3 = nn.Linear(16, 10)
        
        def forward(self, x):
            x = torch.relu(self.fc1(x))
            x = torch.relu(self.fc2(x))
            return self.fc3(x)
    
    model = TestModel()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 创建进化包装器
    wrapper = SparseEvolutionaryWrapper(optimizer, model)
    wrapper.chain_layers(model.fc1, model.fc2)
    wrapper.chain_layers(model.fc2, model.fc3)
    wrapper.attach_hooks()
    
    print(f"初始 fc1: {model.fc1.out_features} 神经元, {model.fc1.num_connections} 连接")
    print(f"初始 fc2: {model.fc2.in_features} 输入, {model.fc2.out_features} 输出")
    
    # 模拟训练
    for _ in range(10):
        x = torch.randn(4, 64)
        y = model(x)
        loss = y.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # 执行进化
    stats = wrapper.evolve(prune_ratio=0.3, grow_ratio=0.2, enable_neuron_death=True)
    
    print(f"\n进化后:")
    print(f"  fc1: {model.fc1.out_features} 神经元, {model.fc1.num_connections} 连接")
    print(f"  fc2: {model.fc2.in_features} 输入, {model.fc2.out_features} 输出")
    print(f"  删除连接: {stats['total_pruned_connections']}")
    print(f"  添加连接: {stats['total_grown_connections']}")
    print(f"  删除神经元: {stats['total_pruned_neurons']}")
    
    # 验证维度一致性
    assert model.fc1.out_features == model.fc2.in_features, "fc1 -> fc2 维度不匹配!"
    
    # 验证前向传播仍正常
    x = torch.randn(4, 64)
    y = model(x)
    assert y.shape == (4, 10), f"输出形状错误: {y.shape}"
    
    wrapper.detach_hooks()
    print("✅ 级联同步功能正常")
    return True


def test_wrapper_integration():
    """测试与 EvolutionaryOptimizerWrapper 的集成"""
    print("\n" + "=" * 50)
    print("测试 6: EvolutionaryOptimizerWrapper 集成")
    print("=" * 50)
    
    from src.core import (
        LifeLinear, SparseLifeLinear,
        EvolutionaryOptimizerWrapper
    )
    
    # 创建混合模型
    class HybridModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.life_fc = LifeLinear(64, 32)       # 神经元级剪枝
            self.sparse_fc = SparseLifeLinear(32, 10)  # 连接级剪枝
        
        def forward(self, x):
            x = torch.relu(self.life_fc(x))
            return self.sparse_fc(x)
    
    model = HybridModel()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # 创建统一包装器
    wrapper = EvolutionaryOptimizerWrapper(optimizer, model)
    wrapper.chain_layers(model.life_fc, model.sparse_fc)
    wrapper.attach_hooks()
    
    print(f"神经元级层数: {len(wrapper.life_layers)}")
    print(f"连接级层数: {len(wrapper.sparse_layers)}")
    
    # 模拟训练
    for _ in range(10):
        x = torch.randn(4, 64)
        y = model(x)
        loss = y.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # 统一进化
    stats = wrapper.evolve_all(
        neuron_prune_ratio=0.1,
        neuron_grow_ratio=0.05,
        connection_prune_ratio=0.1,
        connection_grow_ratio=0.05,
    )
    
    print(f"\n统一进化结果:")
    print(f"  神经元剪枝: {stats['neuron_pruned']}")
    print(f"  神经元生长: {stats['neuron_grown']}")
    print(f"  连接剪枝: {stats['connection_pruned']}")
    print(f"  连接生长: {stats['connection_grown']}")
    print(f"  死亡神经元: {stats['neurons_dead']}")
    
    # 获取稀疏层摘要
    summary = wrapper.get_sparse_summary()
    print(f"\n稀疏层摘要:")
    print(f"  总连接数: {summary.get('total_connections', 0)}")
    print(f"  平均稀疏度: {summary.get('average_sparsity', 0):.1%}")
    
    # 验证前向传播正常
    x = torch.randn(4, 64)
    y = model(x)
    print(f"\n前向传播: {x.shape} -> {y.shape}")
    
    wrapper.detach_hooks()
    print("✅ EvolutionaryOptimizerWrapper 集成正常")
    return True


def test_cuda_if_available():
    """测试 CUDA 功能（如果可用）"""
    if not torch.cuda.is_available():
        print("\n⚠️ 跳过 CUDA 测试（无可用 GPU）")
        return True
    
    print("\n" + "=" * 50)
    print("测试 7: CUDA 功能")
    print("=" * 50)
    
    from src.core import SparseLifeLinear, ConnectionImportanceEvaluator
    
    device = torch.device('cuda')
    
    layer = SparseLifeLinear(256, 128).to(device)
    optimizer = optim.Adam(layer.parameters(), lr=0.001)
    evaluator = ConnectionImportanceEvaluator(layer)
    evaluator.attach()
    
    # 训练
    for _ in range(5):
        x = torch.randn(8, 256, device=device)
        y = layer(x)
        loss = y.sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    
    # 剪枝
    keep_mask = layer.get_pruning_candidates(0.2)
    num_pruned = layer.prune_connections(optimizer, keep_mask)
    
    print(f"CUDA 剪枝: 删除 {num_pruned} 个连接")
    print(f"剩余连接: {layer.num_connections}")
    print(f"稀疏度: {layer.sparsity:.1%}")
    
    evaluator.detach()
    print("✅ CUDA 功能正常")
    return True


def run_all_tests():
    """运行所有测试"""
    print("\n" + "=" * 60)
    print("连接级物理剪枝集成测试")
    print("=" * 60)
    
    tests = [
        ("模块导入", test_imports),
        ("SparseLifeLinear 基本功能", test_sparse_linear_basic),
        ("SparseLifeConv2d 基本功能", test_sparse_conv_basic),
        ("剪枝和生长功能", test_pruning_and_growth),
        ("级联同步功能", test_cascade_sync),
        ("EvolutionaryOptimizerWrapper 集成", test_wrapper_integration),
        ("CUDA 功能", test_cuda_if_available),
    ]
    
    results = []
    for name, test_func in tests:
        try:
            result = test_func()
            results.append((name, result, None))
        except Exception as e:
            results.append((name, False, str(e)))
            print(f"❌ {name} 失败: {e}")
    
    # 总结
    print("\n" + "=" * 60)
    print("测试总结")
    print("=" * 60)
    
    passed = sum(1 for _, r, _ in results if r)
    total = len(results)
    
    for name, result, error in results:
        status = "✅ PASS" if result else f"❌ FAIL: {error}"
        print(f"  {name}: {status}")
    
    print(f"\n总计: {passed}/{total} 通过")
    
    return passed == total


if __name__ == '__main__':
    success = run_all_tests()
    sys.exit(0 if success else 1)


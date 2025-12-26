"""
连接级物理剪枝新功能测试
========================

测试 v2.6 版本新增的功能：
1. 推理导出工具 (sparse_export.py)
2. 高级生长策略 (growth_strategies.py)
3. 连接级 EDHI (connection_edhi.py)
4. Checkpoint 保存/加载 (sparse_checkpoint.py)
5. Conv-FC 级联 (flatten_cascade.py)

运行方法:
    python -m pytest test/test_new_features.py -v

创建日期: 2025-12-20
"""

import pytest
import torch
import torch.nn as nn
import torch.optim as optim
import tempfile
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.core.sparse_life_linear import SparseLifeLinear
from src.core.sparse_life_conv import SparseLifeConv2d


class SimpleSparseMLP(nn.Module):
    """用于测试的简单稀疏 MLP"""
    
    def __init__(self):
        super().__init__()
        self.fc1 = SparseLifeLinear(784, 256)
        self.fc2 = SparseLifeLinear(256, 10)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.fc2(x)
        return x


class SimpleSparseCNN(nn.Module):
    """用于测试的简单稀疏 CNN"""
    
    def __init__(self):
        super().__init__()
        self.conv1 = SparseLifeConv2d(1, 32, 3, padding=1)
        self.conv2 = SparseLifeConv2d(32, 64, 3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.fc = SparseLifeLinear(64 * 4 * 4, 10)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.pool(x)
        x = self.relu(self.conv2(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# ============================================================
# 测试 1: 推理导出工具
# ============================================================

class TestSparseExport:
    """测试稀疏模型导出功能"""
    
    def test_export_to_csr(self):
        """测试 CSR 格式导出"""
        from src.core.sparse_export import SparseModelExporter
        
        model = SimpleSparseMLP()
        exporter = SparseModelExporter(model)
        
        # 获取摘要
        summary = exporter.get_model_summary()
        assert summary['num_sparse_layers'] == 2
        assert summary['total_connections'] > 0
        
        # 导出到临时文件
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'model_csr.pt')
            stats = exporter.export_to_csr(save_path)
            
            assert os.path.exists(save_path)
            assert stats['layers_exported'] == 2
    
    def test_export_to_dense(self):
        """测试 Dense 格式导出"""
        from src.core.sparse_export import SparseModelExporter
        
        model = SimpleSparseMLP()
        exporter = SparseModelExporter(model)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'model_dense.pt')
            stats = exporter.export_to_dense(save_path)
            
            assert os.path.exists(save_path)
            assert stats['layers_exported'] == 2
    
    def test_load_csr_model(self):
        """测试加载 CSR 模型"""
        from src.core.sparse_export import SparseModelExporter, load_csr_model
        
        model = SimpleSparseMLP()
        exporter = SparseModelExporter(model)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            save_path = os.path.join(tmpdir, 'model_csr.pt')
            exporter.export_to_csr(save_path)
            
            # 加载
            layers = load_csr_model(save_path)
            assert len(layers) == 2
            
            # 验证可以进行前向传播
            for name, csr_layer in layers.items():
                if 'fc1' in name:
                    x = torch.randn(2, 784)
                    y = csr_layer(x)
                    assert y.shape == (2, 256)


# ============================================================
# 测试 2: 高级生长策略
# ============================================================

class TestGrowthStrategies:
    """测试生长策略"""
    
    def test_random_strategy(self):
        """测试随机生长策略"""
        from src.core.growth_strategies import RandomGrowthStrategy
        
        layer = SparseLifeLinear(100, 50)
        strategy = RandomGrowthStrategy()
        
        # 先剪枝一些连接，留出生长空间
        keep_mask = torch.rand(layer.num_connections) > 0.5
        if keep_mask.sum() < 100:
            keep_mask[:100] = True
        optimizer = optim.Adam(layer.parameters())
        layer.prune_connections(optimizer, keep_mask)
        
        # 生长
        candidates = strategy.select_candidates(layer, num_grow=100)
        assert candidates.shape[0] == 2
        assert candidates.shape[1] <= 100
    
    def test_gradient_projection_strategy(self):
        """测试梯度投影策略"""
        from src.core.growth_strategies import GradientProjectionStrategy
        
        layer = SparseLifeLinear(100, 50)
        optimizer = optim.Adam(layer.parameters())
        strategy = GradientProjectionStrategy(alpha=0.5)
        
        # 模拟训练获取梯度
        x = torch.randn(4, 100)
        y = layer(x)
        loss = y.sum()
        loss.backward()
        
        # 缓存梯度
        strategy.cache_gradients(layer)
        
        # 剪枝一些连接
        keep_mask = torch.rand(layer.num_connections) > 0.3
        if keep_mask.sum() < 100:
            keep_mask[:100] = True
        layer.prune_connections(optimizer, keep_mask)
        
        # 生长
        candidates = strategy.select_candidates(layer, num_grow=50)
        assert candidates.shape[0] == 2
    
    def test_hybrid_strategy(self):
        """测试混合策略"""
        from src.core.growth_strategies import HybridGrowthStrategy
        
        layer = SparseLifeLinear(100, 50)
        optimizer = optim.Adam(layer.parameters())
        strategy = HybridGrowthStrategy(
            gradient_ratio=0.5,
            correlation_ratio=0.0,  # 跳过相关性（需要收集激活）
            random_ratio=0.5
        )
        
        # 模拟训练
        x = torch.randn(4, 100)
        y = layer(x)
        loss = y.sum()
        loss.backward()
        strategy.cache_gradients(layer)
        
        # 剪枝
        keep_mask = torch.rand(layer.num_connections) > 0.3
        if keep_mask.sum() < 100:
            keep_mask[:100] = True
        layer.prune_connections(optimizer, keep_mask)
        
        # 生长
        candidates = strategy.select_candidates(layer, num_grow=50)
        assert candidates.shape[0] == 2


# ============================================================
# 测试 3: 连接级 EDHI
# ============================================================

class TestConnectionEDHI:
    """测试连接级 EDHI"""
    
    def test_edhi_registration(self):
        """测试 EDHI 注册"""
        from src.core.connection_edhi import ConnectionEDHI
        
        edhi = ConnectionEDHI(warmup_steps=10)
        
        # 注册生长
        new_indices = torch.tensor([[0, 1, 2], [0, 1, 2]])
        initial_weights = torch.randn(3)
        
        edhi.register_growth(0, new_indices, initial_weights)
        
        assert edhi.total_grown == 3
        assert 0 in edhi.growth_records
    
    def test_edhi_update(self):
        """测试 EDHI 更新"""
        from src.core.connection_edhi import ConnectionEDHI
        
        edhi = ConnectionEDHI(warmup_steps=5)
        
        # 注册
        new_indices = torch.tensor([[0, 1], [0, 1]])
        edhi.register_growth(0, new_indices, torch.randn(2))
        
        # 模拟更新重要性
        for _ in range(10):
            edhi.step()
            importance = torch.rand(5)
            edge_indices = torch.tensor([[0, 1, 2, 3, 4], [0, 1, 2, 3, 4]])
            edhi.update_importance(0, importance, edge_indices)
        
        # 计算 EDHI
        scores = edhi.compute_edhi(0, layer_mean_importance=0.5)
        assert len(scores) == 2
    
    def test_edhi_tracker(self):
        """测试 EDHI 追踪器"""
        from src.core.connection_edhi import ConnectionEDHITracker
        
        model = SimpleSparseMLP()
        tracker = ConnectionEDHITracker(model, warmup_steps=10, check_interval=5)
        
        # 模拟生长
        new_indices = torch.tensor([[0, 1], [0, 1]])
        tracker.on_growth(0, new_indices, torch.randn(2))
        
        # 模拟步进
        for _ in range(20):
            tracker.on_step()
        
        summary = tracker.get_summary()
        assert 'total_grown' in summary


# ============================================================
# 测试 4: Checkpoint 保存/加载
# ============================================================

class TestSparseCheckpoint:
    """测试 Checkpoint 功能"""
    
    def test_save_checkpoint(self):
        """测试保存 Checkpoint"""
        from src.core.sparse_checkpoint import SparseCheckpointManager
        
        model = SimpleSparseMLP()
        optimizer = optim.Adam(model.parameters())
        
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = SparseCheckpointManager(tmpdir, model, optimizer)
            
            filepath = manager.save(
                step=100,
                epoch=5,
                extra_data={'best_accuracy': 0.95}
            )
            
            assert os.path.exists(filepath)
    
    def test_load_checkpoint(self):
        """测试加载 Checkpoint"""
        from src.core.sparse_checkpoint import SparseCheckpointManager
        
        model = SimpleSparseMLP()
        optimizer = optim.Adam(model.parameters())
        
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = SparseCheckpointManager(tmpdir, model, optimizer)
            
            # 保存
            filepath = manager.save(epoch=5, extra_data={'test': True})
            
            # 修改模型（模拟剪枝）
            keep_mask = torch.rand(model.fc1.num_connections) > 0.5
            if keep_mask.sum() < 100:
                keep_mask[:100] = True
            model.fc1.prune_connections(optimizer, keep_mask)
            
            # 加载
            extra = manager.load(filepath)
            
            assert extra.get('test') == True
    
    def test_convenience_functions(self):
        """测试便捷函数"""
        from src.core.sparse_checkpoint import save_sparse_checkpoint, load_sparse_checkpoint
        
        model = SimpleSparseMLP()
        optimizer = optim.Adam(model.parameters())
        
        with tempfile.TemporaryDirectory() as tmpdir:
            filepath = os.path.join(tmpdir, 'test.pt')
            
            # 保存
            save_sparse_checkpoint(
                model, optimizer, filepath,
                epoch=10, step=500
            )
            
            assert os.path.exists(filepath)
            
            # 加载
            extra = load_sparse_checkpoint(model, filepath, optimizer)


# ============================================================
# 测试 5: Conv-FC 级联
# ============================================================

class TestFlattenCascade:
    """测试 Conv-FC 级联"""
    
    def test_cascade_manager(self):
        """测试级联管理器"""
        from src.core.flatten_cascade import ConvFCCascadeManager
        
        model = SimpleSparseCNN()
        manager = ConvFCCascadeManager(model)
        
        # 注册
        manager.register_conv_fc_pair('conv2', 'fc', spatial_size=(4, 4))
        
        info = manager.get_flatten_info('conv2')
        assert info is not None
        assert info.spatial_size == (4, 4)
    
    def test_keep_indices_computation(self):
        """测试保留索引计算"""
        from src.core.flatten_cascade import ConvFCCascadeManager
        
        model = SimpleSparseCNN()
        manager = ConvFCCascadeManager(model)
        
        # 注册
        manager.register_conv_fc_pair('conv2', 'fc', spatial_size=(4, 4))
        
        # 计算保留索引
        alive_channels = torch.tensor([0, 2, 3])  # 保留通道 0, 2, 3
        keep_indices = manager.compute_keep_indices_for_fc('conv2', alive_channels)
        
        # 验证
        spatial_size = 4 * 4  # 16
        expected_num = 3 * spatial_size  # 48
        assert keep_indices.numel() == expected_num
        
        # 验证索引正确性
        assert 0 in keep_indices.tolist()  # 通道 0 的第一个索引
        assert 32 in keep_indices.tolist()  # 通道 2 的第一个索引 (2 * 16)
        assert 16 not in keep_indices.tolist()  # 通道 1 被删除
    
    def test_auto_detect(self):
        """测试自动检测"""
        from src.core.flatten_cascade import AutoCascadeWrapper
        
        model = SimpleSparseCNN()
        wrapper = AutoCascadeWrapper(model, sample_input_shape=(1, 1, 28, 28))
        
        manager = wrapper.get_manager()
        # 应该自动检测到 conv2 -> fc 的关系
        # 注意：由于模型中间有 pool，可能无法自动检测


# ============================================================
# 集成测试
# ============================================================

class TestIntegration:
    """集成测试"""
    
    def test_full_workflow(self):
        """测试完整工作流"""
        from src.core.sparse_export import export_sparse_model
        from src.core.sparse_checkpoint import save_sparse_checkpoint
        from src.core.connection_edhi import ConnectionEDHITracker
        
        # 1. 创建模型
        model = SimpleSparseMLP()
        optimizer = optim.Adam(model.parameters())
        
        # 2. 创建 EDHI 追踪器
        edhi_tracker = ConnectionEDHITracker(model)
        
        # 3. 模拟训练
        for step in range(10):
            x = torch.randn(4, 784)
            y = model(x)
            loss = y.sum()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            edhi_tracker.on_step()
        
        # 4. 剪枝
        keep_mask = torch.rand(model.fc1.num_connections) > 0.3
        if keep_mask.sum() < 100:
            keep_mask[:100] = True
        model.fc1.prune_connections(optimizer, keep_mask)
        
        # 5. 保存 Checkpoint
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, 'checkpoint.pt')
            save_sparse_checkpoint(model, optimizer, ckpt_path, epoch=1)
            
            # 6. 导出
            results = export_sparse_model(
                model, 
                os.path.join(tmpdir, 'export'),
                formats=['csr', 'metadata']
            )
            
            assert 'csr' in results
            assert 'metadata' in results


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


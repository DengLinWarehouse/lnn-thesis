"""
BranchAwareLifeSequential单元测试

测试分支感知的生命层序列容器功能：
- 向后兼容（无branch_manager）
- 单分支融合
- 多分支融合
- 梯度传播
- 统计信息

作者：DengLinWarehouse
创建日期：2025-10-09
"""

import pytest
import sys
import os
import torch
import torch.nn as nn

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from life_NN.models.layers import BranchAwareLifeSequential
from life_NN.models.branch_module import BranchConfig, BranchModule
from life_NN.utils.branch_manager import BranchManager


class TestBranchAwareLifeSequentialBasic:
    """基础功能测试"""
    
    def test_backward_compatibility_no_manager(self):
        """测试向后兼容：无branch_manager时等同于标准Sequential"""
        layers = [
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 10)
        ]
        
        # 创建无branch_manager的模型
        model = BranchAwareLifeSequential(layers)
        
        assert model._branch_fusion_enabled == False
        assert model.branch_manager is None
        
        # 前向传播
        x = torch.randn(16, 128)
        y = model(x)
        
        assert y.shape == (16, 10)
    
    def test_initialization_with_manager(self):
        """测试使用branch_manager初始化"""
        layers = [nn.Linear(128, 64), nn.ReLU()]
        manager = BranchManager(max_branches=3)
        
        model = BranchAwareLifeSequential(layers, branch_manager=manager)
        
        assert model._branch_fusion_enabled == True
        assert model.branch_manager is manager
    
    def test_repr(self):
        """测试字符串表示"""
        layers = [nn.Linear(128, 64), nn.Linear(64, 32)]
        
        # 无manager
        model1 = BranchAwareLifeSequential(layers)
        repr1 = repr(model1)
        assert "layers=2" in repr1
        assert "branches" not in repr1
        
        # 有manager
        manager = BranchManager()
        model2 = BranchAwareLifeSequential(layers, branch_manager=manager)
        repr2 = repr(model2)
        assert "layers=2" in repr2
        assert "branches=0" in repr2


class TestBranchAwareLifeSequentialSingleBranch:
    """单分支融合测试"""
    
    def test_single_branch_fusion(self):
        """测试单个分支融合"""
        # 主干网络
        layers = [
            nn.Linear(128, 128),  # layer 0
            nn.ReLU(),            # layer 1
            nn.Linear(128, 64),   # layer 2
            nn.ReLU(),            # layer 3
            nn.Linear(64, 10)     # layer 4
        ]
        
        # 创建管理器和模型
        manager = BranchManager(max_branches=3)
        model = BranchAwareLifeSequential(layers, branch_manager=manager)
        
        # 创建分支（连接到layer 0后）
        branch_structure = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 128)
        )
        config = BranchConfig(branch_id="test_branch")
        branch = BranchModule(branch_structure, connection_layer_idx=0, config=config)
        
        # 注册分支
        success = manager.register_branch(branch, connection_layer_idx=0)
        assert success == True
        
        # 前向传播
        x = torch.randn(16, 128)
        y = model(x)
        
        assert y.shape == (16, 10)
        assert model.total_branch_fusions > 0
    
    def test_branch_fusion_at_different_layers(self):
        """测试分支在不同层融合"""
        layers = [
            nn.Linear(128, 64),   # layer 0
            nn.ReLU(),            # layer 1
            nn.Linear(64, 32),    # layer 2
        ]
        
        manager = BranchManager(max_branches=5)
        model = BranchAwareLifeSequential(layers, branch_manager=manager)
        
        # 在layer 0后连接分支
        branch1 = BranchModule(
            nn.Sequential(nn.Linear(64, 64)),
            connection_layer_idx=0,
            config=BranchConfig(branch_id="b1")
        )
        manager.register_branch(branch1, connection_layer_idx=0)
        
        # 在layer 2后连接分支
        for _ in range(200):  # 推进冷却期
            manager.step()
        branch2 = BranchModule(
            nn.Sequential(nn.Linear(32, 32)),
            connection_layer_idx=2,
            config=BranchConfig(branch_id="b2")
        )
        manager.register_branch(branch2, connection_layer_idx=2)
        
        # 前向传播
        x = torch.randn(8, 128)
        y = model(x)
        
        assert y.shape == (8, 32)
        # 应该发生2次融合（layer 0和layer 2）
        assert model.total_branch_fusions >= 2


class TestBranchAwareLifeSequentialMultiBranch:
    """多分支融合测试"""
    
    def test_multiple_branches_same_layer(self):
        """测试同一层连接多个分支"""
        layers = [
            nn.Linear(128, 128),
            nn.ReLU()
        ]
        
        manager = BranchManager(max_branches=5)
        model = BranchAwareLifeSequential(layers, branch_manager=manager)
        
        # 在layer 0后连接3个分支
        for i in range(3):
            branch = BranchModule(
                nn.Sequential(nn.Linear(128, 128)),
                connection_layer_idx=0,
                config=BranchConfig(branch_id=f"branch_{i}")
            )
            manager.register_branch(branch, connection_layer_idx=0)
            
            # 推进冷却期
            for _ in range(200):
                manager.step()
        
        # 前向传播
        x = torch.randn(4, 128)
        y = model(x)
        
        assert y.shape == (4, 128)
        assert model.total_branch_fusions >= 1


class TestBranchAwareLifeSequentialGradient:
    """梯度传播测试"""
    
    def test_gradient_flow_with_branch(self):
        """测试有分支时梯度正确回传"""
        layers = [
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        ]
        
        manager = BranchManager()
        model = BranchAwareLifeSequential(layers, branch_manager=manager)
        
        # 添加分支
        branch = BranchModule(
            nn.Sequential(nn.Linear(64, 64)),
            connection_layer_idx=0,
            config=BranchConfig()
        )
        manager.register_branch(branch, connection_layer_idx=0)
        
        # 前向+反向传播
        x = torch.randn(8, 128, requires_grad=True)
        y = model(x)
        loss = y.sum()
        loss.backward()
        
        # 检查梯度
        assert x.grad is not None
        assert layers[0].weight.grad is not None
        assert branch.structure[0].weight.grad is not None


class TestBranchAwareLifeSequentialStatistics:
    """统计信息测试"""
    
    def test_get_statistics(self):
        """测试获取统计信息"""
        layers = [nn.Linear(128, 64), nn.ReLU()]
        manager = BranchManager()
        model = BranchAwareLifeSequential(layers, branch_manager=manager)
        
        # 添加分支
        branch = BranchModule(
            nn.Sequential(nn.Linear(64, 64)),
            connection_layer_idx=0,
            config=BranchConfig(branch_id="stats_test")
        )
        manager.register_branch(branch, connection_layer_idx=0)
        
        # 前向传播
        x = torch.randn(4, 128)
        model.train()
        y = model(x)
        
        # 获取统计信息
        stats = model.get_branch_statistics()
        
        assert stats['fusion_enabled'] == True
        assert stats['num_branches'] == 1
        assert 0 in stats['connection_layers']
        assert stats['total_fusions'] > 0
    
    def test_reset_fusion_history(self):
        """测试重置融合历史"""
        layers = [nn.Linear(128, 64)]
        manager = BranchManager()
        model = BranchAwareLifeSequential(layers, branch_manager=manager)
        
        # 添加分支
        branch = BranchModule(
            nn.Sequential(nn.Linear(64, 64)),
            connection_layer_idx=0,
            config=BranchConfig()
        )
        manager.register_branch(branch, connection_layer_idx=0)
        
        # 前向传播几次
        for _ in range(5):
            x = torch.randn(2, 128)
            model(x)
        
        assert model.total_branch_fusions > 0
        
        # 重置
        model.reset_fusion_history()
        
        assert model.total_branch_fusions == 0
        assert len(model.fusion_history) == 0


class TestBranchAwareLifeSequentialEnableDisable:
    """启用/禁用分支融合测试"""
    
    def test_disable_branch_fusion(self):
        """测试禁用分支融合"""
        layers = [nn.Linear(128, 64)]
        manager = BranchManager()
        model = BranchAwareLifeSequential(layers, branch_manager=manager)
        
        # 添加分支
        branch = BranchModule(
            nn.Sequential(nn.Linear(64, 64)),
            connection_layer_idx=0,
            config=BranchConfig()
        )
        manager.register_branch(branch, connection_layer_idx=0)
        
        # 禁用融合
        model.enable_branch_fusion(False)
        
        # 前向传播
        x = torch.randn(4, 128)
        y = model(x)
        
        # 不应该有融合发生
        assert model.total_branch_fusions == 0
    
    def test_re_enable_branch_fusion(self):
        """测试重新启用分支融合"""
        layers = [nn.Linear(128, 64)]
        manager = BranchManager()
        model = BranchAwareLifeSequential(layers, branch_manager=manager)
        
        branch = BranchModule(
            nn.Sequential(nn.Linear(64, 64)),
            connection_layer_idx=0,
            config=BranchConfig()
        )
        manager.register_branch(branch, connection_layer_idx=0)
        
        # 禁用再启用
        model.enable_branch_fusion(False)
        model.enable_branch_fusion(True)
        
        # 前向传播
        x = torch.randn(4, 128)
        y = model(x)
        
        # 应该有融合
        assert model.total_branch_fusions > 0


class TestBranchAwareLifeSequentialDeadBranch:
    """死亡分支处理测试"""
    
    def test_skip_dead_branch(self):
        """测试自动跳过死亡分支"""
        layers = [nn.Linear(128, 64)]
        manager = BranchManager()
        model = BranchAwareLifeSequential(layers, branch_manager=manager)
        
        # 添加分支
        branch = BranchModule(
            nn.Sequential(nn.Linear(64, 64)),
            connection_layer_idx=0,
            config=BranchConfig(branch_id="dying_branch")
        )
        manager.register_branch(branch, connection_layer_idx=0)
        
        # 杀死分支
        branch.is_alive = torch.tensor(False)
        
        # 前向传播
        x = torch.randn(4, 128)
        y_before = x.clone()
        
        # 通过layer 0
        y_after_layer = layers[0](y_before)
        
        # 通过模型（应该跳过死亡分支）
        y_model = model(x)
        
        # 输出应该相同（因为分支被跳过）
        assert torch.allclose(y_after_layer, y_model, atol=1e-5)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


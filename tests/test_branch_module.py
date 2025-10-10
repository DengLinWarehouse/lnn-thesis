"""
BranchModule单元测试

测试BranchModule的所有核心功能：
- 初始化和配置
- 前向传播
- 维度适配
- 生命值更新
- 重要性评估
- 冗余度估计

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

from life_NN.models.branch_module import BranchConfig, BranchModule


class TestBranchModuleInitialization:
    """初始化测试"""
    
    def test_basic_initialization(self):
        """测试基本初始化"""
        structure = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 128)
        )
        config = BranchConfig(branch_id="test_001")
        branch = BranchModule(structure, connection_layer_idx=3, config=config)
        
        assert branch.branch_id == "test_001"
        assert branch.connection_layer_idx == 3
        assert branch.is_alive.item() == True
        assert branch.life_value.item() == 3.0
        assert branch.dimension_adapter is None  # 延迟初始化
    
    def test_initialization_with_custom_config(self):
        """测试自定义配置初始化"""
        structure = nn.Linear(256, 256)
        config = BranchConfig(
            branch_id="custom_branch",
            birth_life_value=5.0,
            warmup_steps=1000
        )
        branch = BranchModule(structure, connection_layer_idx=0, config=config)
        
        assert branch.life_value.item() == 5.0
        assert branch.config.warmup_steps == 1000


class TestBranchModuleForward:
    """前向传播测试"""
    
    def test_forward_linear_same_dim(self):
        """测试线性层前向传播（相同维度）"""
        structure = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 128)
        )
        config = BranchConfig()
        branch = BranchModule(structure, connection_layer_idx=2, config=config)
        
        x = torch.randn(32, 128)
        y = branch(x)
        
        assert y.shape == x.shape
        assert branch.dimension_adapter is not None  # 已初始化
        assert branch.total_activations == 1
    
    def test_forward_linear_different_dim(self):
        """测试线性层前向传播（不同维度）"""
        structure = nn.Sequential(
            nn.Linear(128, 256),
            nn.ReLU()
        )
        config = BranchConfig()
        branch = BranchModule(structure, connection_layer_idx=2, config=config)
        
        x = torch.randn(32, 128)
        y = branch(x)
        
        # 维度适配后应与输入相同
        assert y.shape == x.shape
    
    def test_forward_conv_same_channels(self):
        """测试卷积层前向传播（相同通道数）"""
        structure = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU()
        )
        config = BranchConfig()
        branch = BranchModule(structure, connection_layer_idx=1, config=config)
        
        x = torch.randn(16, 64, 32, 32)
        y = branch(x)
        
        assert y.shape == x.shape
    
    def test_forward_conv_different_channels(self):
        """测试卷积层前向传播（不同通道数）"""
        structure = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU()
        )
        config = BranchConfig()
        branch = BranchModule(structure, connection_layer_idx=1, config=config)
        
        x = torch.randn(16, 64, 32, 32)
        y = branch(x)
        
        # 维度适配后应与输入相同
        assert y.shape == x.shape
    
    def test_forward_dead_branch(self):
        """测试死亡分支的前向传播"""
        structure = nn.Linear(128, 128)
        config = BranchConfig()
        branch = BranchModule(structure, connection_layer_idx=0, config=config)
        
        # 手动设置为死亡
        branch.is_alive = torch.tensor(False)
        
        x = torch.randn(32, 128)
        y = branch(x)
        
        # 死亡分支应直接返回输入
        assert torch.allclose(x, y)
    
    def test_forward_warmup_mechanism(self):
        """测试预热机制"""
        structure = nn.Linear(128, 128)
        config = BranchConfig(warmup_steps=10)
        branch = BranchModule(structure, connection_layer_idx=0, config=config)
        
        x = torch.randn(32, 128)
        
        # 第1次前向传播（age=0，warmup_factor=0）
        y1 = branch(x)
        assert branch.total_activations == 1
        
        # 多次前向传播
        for _ in range(15):
            branch(x)
        
        # 超过warmup_steps后，融合权重应完全激活
        assert branch.total_activations == 16


class TestBranchModuleImportance:
    """重要性评估测试"""
    
    def test_compute_importance_initial(self):
        """测试初始重要性（无统计数据）"""
        structure = nn.Linear(128, 128)
        config = BranchConfig()
        branch = BranchModule(structure, connection_layer_idx=0, config=config)
        
        importance = branch.compute_importance()
        
        # 初始应返回中等重要性
        assert importance == pytest.approx(0.5, abs=0.01)
    
    def test_compute_importance_after_training(self):
        """测试训练后的重要性评估"""
        structure = nn.Linear(128, 128)
        config = BranchConfig(
            importance_methods=['gradient', 'fisher', 'activation'],
            importance_weights=[0.4, 0.3, 0.3]
        )
        branch = BranchModule(structure, connection_layer_idx=0, config=config)
        
        # 模拟训练：前向+反向传播
        branch.train()
        x = torch.randn(32, 128, requires_grad=True)
        y = branch(x)
        
        # 模拟损失和反向传播
        loss = y.sum()
        loss.backward()
        
        # 应该收集到重要性信息
        importance = branch.compute_importance()
        assert importance > 0.0
        assert importance <= 1.0


class TestBranchModuleLifeValue:
    """生命值更新测试"""
    
    def test_update_life_value_no_competition(self):
        """测试无竞争时的生命值更新"""
        structure = nn.Linear(128, 128)
        config = BranchConfig(
            birth_life_value=5.0,
            importance_alpha=0.2,
            life_decay=0.01,
            metabolism_gamma=0.01
        )
        branch = BranchModule(structure, connection_layer_idx=0, config=config)
        
        # 手动设置重要性统计
        branch.ema_importance = torch.tensor(0.5)
        
        # 更新生命值（无竞争分支）
        new_life = branch.update_life_value(competing_branches=[], current_step=100)
        
        # 应该有所变化
        assert new_life != 5.0
        assert 0.0 <= new_life <= 10.0
    
    def test_update_life_value_with_competition(self):
        """测试有竞争时的生命值更新"""
        structure1 = nn.Linear(128, 128)
        config1 = BranchConfig(branch_id="branch_1")
        branch1 = BranchModule(structure1, connection_layer_idx=0, config=config1)
        
        structure2 = nn.Linear(128, 128)
        config2 = BranchConfig(branch_id="branch_2")
        branch2 = BranchModule(structure2, connection_layer_idx=0, config=config2)
        
        # 设置一些重要性
        branch1.ema_importance = torch.tensor(0.5)
        branch2.ema_importance = torch.tensor(0.5)
        
        # branch1与branch2竞争
        new_life1 = branch1.update_life_value(competing_branches=[branch2], current_step=100)
        
        # 有竞争应该影响生命值
        assert new_life1 <= branch1.config.birth_life_value
    
    def test_life_value_death_trigger(self):
        """测试生命值耗尽触发死亡"""
        structure = nn.Linear(128, 128)
        config = BranchConfig(
            birth_life_value=0.6,
            death_threshold=0.5,
            importance_alpha=0.0,  # 无增益
            life_decay=0.5,         # 高衰减
            metabolism_gamma=0.1
        )
        branch = BranchModule(structure, connection_layer_idx=0, config=config)
        
        # 更新多次，生命值应耗尽
        for _ in range(5):
            branch.update_life_value(competing_branches=[], current_step=0)
        
        # 应该触发死亡
        assert branch.is_alive.item() == False


class TestBranchModuleRedundancy:
    """冗余度估计测试"""
    
    def test_estimate_redundancy_initial(self):
        """测试初始冗余度（无数据）"""
        structure1 = nn.Linear(128, 128)
        config1 = BranchConfig(branch_id="b1")
        branch1 = BranchModule(structure1, connection_layer_idx=0, config=config1)
        
        structure2 = nn.Linear(128, 128)
        config2 = BranchConfig(branch_id="b2")
        branch2 = BranchModule(structure2, connection_layer_idx=0, config=config2)
        
        # 估计冗余度
        redundancy = branch1._estimate_redundancy(branch2, current_step=0)
        
        # 无数据应返回中等冗余度
        assert redundancy == pytest.approx(0.5, abs=0.1)
    
    def test_estimate_redundancy_with_statistics(self):
        """测试有统计数据的冗余度估计"""
        structure1 = nn.Linear(128, 128)
        config1 = BranchConfig(branch_id="b1")
        branch1 = BranchModule(structure1, connection_layer_idx=0, config=config1)
        
        structure2 = nn.Linear(128, 128)
        config2 = BranchConfig(branch_id="b2")
        branch2 = BranchModule(structure2, connection_layer_idx=0, config=config2)
        
        # 设置相似的统计信息
        branch1.ema_importance = torch.tensor(0.8)
        branch1.fisher_information = torch.tensor(0.7)
        branch1.activation_stats = torch.tensor(0.9)
        
        branch2.ema_importance = torch.tensor(0.8)
        branch2.fisher_information = torch.tensor(0.7)
        branch2.activation_stats = torch.tensor(0.9)
        
        # 估计冗余度
        redundancy = branch1._estimate_redundancy(branch2, current_step=0)
        
        # 统计信息相似，冗余度应较高
        assert redundancy > 0.8


class TestBranchModuleStatistics:
    """统计信息测试"""
    
    def test_get_statistics(self):
        """测试获取统计信息"""
        structure = nn.Linear(128, 128)
        config = BranchConfig(branch_id="stats_test")
        branch = BranchModule(structure, connection_layer_idx=5, config=config)
        
        stats = branch.get_statistics()
        
        assert stats['branch_id'] == "stats_test"
        assert stats['is_alive'] == True
        assert stats['life_value'] == 3.0
        assert stats['age'] == 0
        assert stats['connection_layer'] == 5
        assert 'importance' in stats
        assert 'fusion_weight' in stats
    
    def test_repr(self):
        """测试字符串表示"""
        structure = nn.Linear(128, 128)
        config = BranchConfig(branch_id="repr_test")
        branch = BranchModule(structure, connection_layer_idx=2, config=config)
        
        repr_str = repr(branch)
        
        assert "repr_test" in repr_str
        assert "alive" in repr_str
        assert "life=3.00" in repr_str


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


"""
BranchManager单元测试

测试BranchManager的所有核心功能：
- 分支注册/注销
- 冷却期机制
- 生长机会检测
- 死亡候选检测
- 主干接管机制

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
from life_NN.utils.branch_manager import BranchManager


class TestBranchManagerBasic:
    """基础功能测试"""
    
    def test_initialization(self):
        """测试初始化"""
        manager = BranchManager(
            max_branches=5,
            growth_cooldown=200,
            death_cooldown=100
        )
        
        assert manager.max_branches == 5
        assert manager.growth_cooldown == 200
        assert manager.death_cooldown == 100
        assert manager.current_step == 0
        assert len(manager.branches) == 0
    
    def test_register_branch_success(self):
        """测试成功注册分支"""
        manager = BranchManager(max_branches=3)
        
        structure = nn.Linear(128, 128)
        config = BranchConfig(branch_id="test_001")
        branch = BranchModule(structure, connection_layer_idx=2, config=config)
        
        success = manager.register_branch(branch, connection_layer_idx=2)
        
        assert success == True
        assert len(manager.branches) == 1
        assert "test_001" in manager.branches
        assert 2 in manager.connection_map
        assert "test_001" in manager.connection_map[2]
    
    def test_register_branch_capacity_limit(self):
        """测试容量限制"""
        manager = BranchManager(max_branches=2)
        
        # 注册第1个分支
        structure1 = nn.Linear(128, 128)
        config1 = BranchConfig(branch_id="b1")
        branch1 = BranchModule(structure1, connection_layer_idx=0, config=config1)
        manager.register_branch(branch1, connection_layer_idx=0)
        
        # 注册第2个分支
        manager.step()  # 推进时间步（绕过冷却期需要更新last_growth_step）
        for _ in range(200):
            manager.step()
        structure2 = nn.Linear(128, 128)
        config2 = BranchConfig(branch_id="b2")
        branch2 = BranchModule(structure2, connection_layer_idx=1, config=config2)
        manager.register_branch(branch2, connection_layer_idx=1)
        
        assert len(manager.branches) == 2
        
        # 尝试注册第3个分支（应失败）
        for _ in range(200):
            manager.step()
        structure3 = nn.Linear(128, 128)
        config3 = BranchConfig(branch_id="b3")
        branch3 = BranchModule(structure3, connection_layer_idx=2, config=config3)
        success3 = manager.register_branch(branch3, connection_layer_idx=2)
        
        assert success3 == False
        assert len(manager.branches) == 2


class TestBranchManagerCooldown:
    """冷却期测试"""
    
    def test_growth_cooldown(self):
        """测试生长冷却期"""
        manager = BranchManager(growth_cooldown=10)
        
        # 注册第一个分支
        structure1 = nn.Linear(128, 128)
        config1 = BranchConfig(branch_id="b1")
        branch1 = BranchModule(structure1, connection_layer_idx=0, config=config1)
        success1 = manager.register_branch(branch1, connection_layer_idx=0)
        assert success1 == True
        
        # 立即尝试注册第二个分支（应失败）
        structure2 = nn.Linear(128, 128)
        config2 = BranchConfig(branch_id="b2")
        branch2 = BranchModule(structure2, connection_layer_idx=1, config=config2)
        success2 = manager.register_branch(branch2, connection_layer_idx=1)
        assert success2 == False
        
        # 推进时间步超过冷却期
        for _ in range(11):
            manager.step()
        
        # 再次尝试注册（应成功）
        success3 = manager.register_branch(branch2, connection_layer_idx=1)
        assert success3 == True
    
    def test_death_cooldown(self):
        """测试死亡冷却期"""
        manager = BranchManager(death_cooldown=5, growth_cooldown=5)
        
        # 注册并注销第一个分支
        structure1 = nn.Linear(128, 128)
        config1 = BranchConfig(branch_id="b1")
        branch1 = BranchModule(structure1, connection_layer_idx=0, config=config1)
        manager.register_branch(branch1, connection_layer_idx=0)
        
        success1 = manager.unregister_branch("b1")
        assert success1 == True
        
        # 推进步数超过growth冷却期，但仍在death冷却期内
        # growth_cooldown=5, death_cooldown=5
        # 推进6步：可以注册新分支，但不能注销（距上次死亡6步，刚超过death_cooldown）
        # 实际上我们需要推进>5步才能注册，但这样就超过death_cooldown了
        
        # 正确的测试逻辑：推进到刚好可以注册的时刻
        for _ in range(6):  # 推进6步，超过growth_cooldown=5
            manager.step()
        
        # 注册b2（应该成功，因为growth冷却期已过）
        structure2 = nn.Linear(128, 128)
        config2 = BranchConfig(branch_id="b2")
        branch2 = BranchModule(structure2, connection_layer_idx=1, config=config2)
        success_reg = manager.register_branch(branch2, connection_layer_idx=1)
        assert success_reg == True
        
        # 注销b2，这会更新last_death_step
        success2 = manager.unregister_branch("b2")
        assert success2 == True  # 第一次注销b2应该成功（距上次死亡6步>5）
        
        # 现在last_death_step被更新了，立即注册b3并尝试注销
        structure3 = nn.Linear(128, 128)
        config3 = BranchConfig(branch_id="b3")
        branch3 = BranchModule(structure3, connection_layer_idx=2, config=config3)
        
        # 推进6步以通过growth冷却期，但此时距上次death还是6步，刚好超过death_cooldown
        # 让我们用一个技巧：先推进到能注册，然后立即死亡，再测试
        for _ in range(6):  # current_step = 6 + 6 = 12
            manager.step()
        
        # 注册b3（应该成功：12-6=6 > growth_cooldown=5）
        manager.register_branch(branch3, connection_layer_idx=2)
        # last_growth_step现在是12
        
        # 现在立即尝试注销（应该成功：12-6=6 > death_cooldown=5）
        # 不对，这还是会成功...
        
        # 让我换个思路：使用两次连续的死亡来测试
        success3_first = manager.unregister_branch("b3")  # 第一次死亡
        assert success3_first == True  # 应该成功（距b2死亡已6步）
        # 现在 last_death_step = 12
        
        # 立即注册b4
        structure4 = nn.Linear(128, 128)
        config4 = BranchConfig(branch_id="b4")
        branch4 = BranchModule(structure4, connection_layer_idx=3, config=config4)
        
        # 推进2步（不足以满足任何冷却期）
        for _ in range(2):
            manager.step()
        # current_step = 14, last_growth_step = 12, 14-12=2 < 5
        
        # 尝试注册b4（应该失败：growth冷却期）
        reg4 = manager.register_branch(branch4, connection_layer_idx=3)
        assert reg4 == False
        
        # 再推进4步，总共6步
        for _ in range(4):
            manager.step()
        # current_step = 18, last_growth_step = 12, 18-12=6 > 5 ✓
        # current_step = 18, last_death_step = 12, 18-12=6 > 5 ✓
        
        # 注册b4（应该成功）
        reg4_2 = manager.register_branch(branch4, connection_layer_idx=3)
        assert reg4_2 == True
        # last_growth_step = 18
        
        # 立即尝试注销b4（应该失败：18-12=6 > 5，不对...）
        # 我需要在更近的时间注销一个分支
        
        # 不如简化：先有两个分支，注销一个，立即注销另一个
        # 创建b5
        structure5 = nn.Linear(128, 128)
        config5 = BranchConfig(branch_id="b5")
        branch5 = BranchModule(structure5, connection_layer_idx=4, config=config5)
        
        # 推进6步
        for _ in range(6):
            manager.step()
        # current_step = 24
        
        manager.register_branch(branch5, connection_layer_idx=4)
        # 现在有b4和b5两个分支
        
        # 注销b4
        manager.unregister_branch("b4")  # last_death_step = 24
        
        # 立即尝试注销b5（应该失败：24-24=0 < 5）
        success_final = manager.unregister_branch("b5")
        assert success_final == False
        
        # 推进6步
        for _ in range(6):
            manager.step()
        
        # 再次尝试注销b5（应成功：30-24=6 > 5）
        success_final_2 = manager.unregister_branch("b5")
        assert success_final_2 == True


class TestBranchManagerUnregister:
    """注销测试"""
    
    def test_unregister_success(self):
        """测试成功注销"""
        manager = BranchManager()
        
        # 注册分支
        structure = nn.Linear(128, 128)
        config = BranchConfig(branch_id="test_unreg")
        branch = BranchModule(structure, connection_layer_idx=2, config=config)
        manager.register_branch(branch, connection_layer_idx=2)
        
        assert len(manager.branches) == 1
        
        # 注销分支
        success = manager.unregister_branch("test_unreg")
        
        assert success == True
        assert len(manager.branches) == 0
        assert 2 not in manager.connection_map
    
    def test_unregister_nonexistent(self):
        """测试注销不存在的分支"""
        manager = BranchManager()
        
        success = manager.unregister_branch("nonexistent")
        
        assert success == False
    
    def test_unregister_force(self):
        """测试强制注销（跳过冷却期）"""
        manager = BranchManager(death_cooldown=100)
        
        # 注册两个分支
        structure1 = nn.Linear(128, 128)
        config1 = BranchConfig(branch_id="b1")
        branch1 = BranchModule(structure1, connection_layer_idx=0, config=config1)
        manager.register_branch(branch1, connection_layer_idx=0)
        
        for _ in range(200):
            manager.step()
        structure2 = nn.Linear(128, 128)
        config2 = BranchConfig(branch_id="b2")
        branch2 = BranchModule(structure2, connection_layer_idx=1, config=config2)
        manager.register_branch(branch2, connection_layer_idx=1)
        
        # 注销第一个
        manager.unregister_branch("b1")
        
        # 立即强制注销第二个（应成功）
        success = manager.unregister_branch("b2", force=True)
        assert success == True


class TestBranchManagerGrowthOpportunities:
    """生长机会检测测试"""
    
    def test_check_growth_opportunities_empty(self):
        """测试无生长机会"""
        manager = BranchManager()
        
        network_metrics = {'loss_stagnation': False}
        layer_health = {
            0: {'gradient_health': 0.8, 'information_bottleneck': False},
            1: {'gradient_health': 0.9, 'information_bottleneck': False}
        }
        
        opportunities = manager.check_growth_opportunities(network_metrics, layer_health)
        
        assert len(opportunities) == 0
    
    def test_check_growth_opportunities_gradient_issue(self):
        """测试梯度异常触发生长"""
        manager = BranchManager()
        
        network_metrics = {'loss_stagnation': False}
        layer_health = {
            0: {'gradient_health': 0.2, 'information_bottleneck': False, 'layer_type': 'linear'},
            1: {'gradient_health': 0.9, 'information_bottleneck': False, 'layer_type': 'conv'}
        }
        
        opportunities = manager.check_growth_opportunities(network_metrics, layer_health)
        
        assert len(opportunities) > 0
        assert opportunities[0]['connection_layer_idx'] == 0
        assert '梯度异常' in opportunities[0]['reasons']
    
    def test_check_growth_opportunities_information_bottleneck(self):
        """测试信息瓶颈触发生长"""
        manager = BranchManager()
        
        network_metrics = {'loss_stagnation': False}
        layer_health = {
            0: {'gradient_health': 0.8, 'information_bottleneck': True, 'layer_type': 'conv'},
        }
        
        opportunities = manager.check_growth_opportunities(network_metrics, layer_health)
        
        assert len(opportunities) > 0
        assert '信息瓶颈' in opportunities[0]['reasons']
    
    def test_check_growth_opportunities_urgency_order(self):
        """测试紧急度排序"""
        manager = BranchManager()
        
        network_metrics = {'loss_stagnation': True}
        layer_health = {
            0: {'gradient_health': 0.8, 'information_bottleneck': False, 'layer_type': 'linear'},  # 低紧急度
            1: {'gradient_health': 0.05, 'information_bottleneck': True, 'layer_type': 'conv'},   # 高紧急度
        }
        
        opportunities = manager.check_growth_opportunities(network_metrics, layer_health)
        
        # 应按紧急度降序排列
        if len(opportunities) >= 2:
            assert opportunities[0]['urgency'] >= opportunities[1]['urgency']


class TestBranchManagerDeathCandidates:
    """死亡候选检测测试"""
    
    def test_check_death_candidates_empty(self):
        """测试无死亡候选"""
        manager = BranchManager()
        
        # 注册一个健康的分支
        structure = nn.Linear(128, 128)
        config = BranchConfig(branch_id="healthy")
        branch = BranchModule(structure, connection_layer_idx=0, config=config)
        branch.ema_importance = torch.tensor(0.8)  # 高重要性
        manager.register_branch(branch, connection_layer_idx=0)
        
        candidates = manager.check_death_candidates()
        
        assert len(candidates) == 0
    
    def test_check_death_candidates_low_life(self):
        """测试生命值耗尽"""
        manager = BranchManager()
        
        # 注册一个低生命值的分支
        structure = nn.Linear(128, 128)
        config = BranchConfig(branch_id="dying", death_threshold=0.5)
        branch = BranchModule(structure, connection_layer_idx=0, config=config)
        branch.life_value = torch.tensor(0.3)  # 低于阈值
        manager.register_branch(branch, connection_layer_idx=0)
        
        candidates = manager.check_death_candidates()
        
        assert len(candidates) > 0
        assert candidates[0][0] == "dying"
        assert any('生命值耗尽' in reason for reason in candidates[0][1])
    
    def test_check_death_candidates_low_importance(self):
        """测试重要性过低"""
        manager = BranchManager()
        
        # 注册一个低重要性的分支
        structure = nn.Linear(128, 128)
        config = BranchConfig(branch_id="unimportant")
        branch = BranchModule(structure, connection_layer_idx=0, config=config)
        
        # 设置所有重要性指标为极低值，确保compute_importance()返回低值
        branch.ema_importance = torch.tensor(0.01)
        branch.fisher_information = torch.tensor(0.01)
        branch.activation_stats = torch.tensor(0.01)
        branch.mutual_information_est = torch.tensor(0.01)
        
        manager.register_branch(branch, connection_layer_idx=0)
        
        candidates = manager.check_death_candidates()
        
        assert len(candidates) > 0
        assert any('重要性过低' in reason for reason in candidates[0][1])


class TestBranchManagerStatistics:
    """统计信息测试"""
    
    def test_get_statistics(self):
        """测试获取统计信息"""
        manager = BranchManager(max_branches=5)
        
        # 注册一个分支
        structure = nn.Linear(128, 128)
        config = BranchConfig(branch_id="stats_test")
        branch = BranchModule(structure, connection_layer_idx=2, config=config)
        manager.register_branch(branch, connection_layer_idx=2)
        
        stats = manager.get_statistics()
        
        assert stats['current_step'] == 0
        assert stats['num_branches'] == 1
        assert stats['num_alive'] == 1
        assert stats['total_grown'] == 1
        assert stats['total_died'] == 0
        assert 2 in stats['connection_map']
    
    def test_repr(self):
        """测试字符串表示"""
        manager = BranchManager()
        
        repr_str = repr(manager)
        
        assert "BranchManager" in repr_str
        assert "branches=0" in repr_str
    
    def test_step_counter(self):
        """测试时间步计数器"""
        manager = BranchManager()
        
        assert manager.current_step == 0
        
        manager.step()
        assert manager.current_step == 1
        
        for _ in range(99):
            manager.step()
        assert manager.current_step == 100


class TestBranchManagerHelpers:
    """辅助方法测试"""
    
    def test_get_alive_branches(self):
        """测试获取存活分支"""
        manager = BranchManager()
        
        # 注册两个分支
        structure1 = nn.Linear(128, 128)
        config1 = BranchConfig(branch_id="b1")
        branch1 = BranchModule(structure1, connection_layer_idx=0, config=config1)
        manager.register_branch(branch1, connection_layer_idx=0)
        
        for _ in range(200):
            manager.step()
        structure2 = nn.Linear(128, 128)
        config2 = BranchConfig(branch_id="b2")
        branch2 = BranchModule(structure2, connection_layer_idx=1, config=config2)
        manager.register_branch(branch2, connection_layer_idx=1)
        
        # 杀死第一个分支
        branch1.is_alive = torch.tensor(False)
        
        alive = manager.get_alive_branches()
        
        assert len(alive) == 1
        assert alive[0].branch_id == "b2"
    
    def test_get_all_branches(self):
        """测试获取所有分支"""
        manager = BranchManager()
        
        # 注册一个分支
        structure = nn.Linear(128, 128)
        config = BranchConfig(branch_id="test")
        branch = BranchModule(structure, connection_layer_idx=0, config=config)
        manager.register_branch(branch, connection_layer_idx=0)
        
        all_branches = manager.get_all_branches()
        
        assert len(all_branches) == 1
    
    def test_get_branch(self):
        """测试根据ID获取分支"""
        manager = BranchManager()
        
        # 注册一个分支
        structure = nn.Linear(128, 128)
        config = BranchConfig(branch_id="findme")
        branch = BranchModule(structure, connection_layer_idx=0, config=config)
        manager.register_branch(branch, connection_layer_idx=0)
        
        found = manager.get_branch("findme")
        assert found is not None
        assert found.branch_id == "findme"
        
        not_found = manager.get_branch("doesnotexist")
        assert not_found is None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])


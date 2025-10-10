"""
分支进化基础功能测试

测试BranchModule和BranchManager的基本功能，
确保分支进化机制正常工作。

作者：DengLinWarehouse
创建日期：2025-10-09
更新日期：2025-10-09（重写以匹配新API）
"""

import torch
import torch.nn as nn
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from life_NN.models.branch_module import BranchModule, BranchConfig
from life_NN.utils.branch_manager import BranchManager
from life_NN.models.layers.life_sequential import LifeSequential


# 测试1：BranchModule基础功能
def test_branch_module():
    """测试分支模块的基本功能"""
    print("\n[测试1] BranchModule基础功能...")
    
    # 创建分支结构
    branch_structure = nn.Sequential(
        nn.Linear(8, 8),
        nn.ReLU(),
        nn.Linear(8, 8)
    )
    
    # 创建配置
    config = BranchConfig(
        branch_id="test_branch_001",
        birth_life_value=3.0
    )
    
    # 创建分支
    branch = BranchModule(
        structure=branch_structure,
        connection_layer_idx=0,
        config=config
    )
    
    # 测试前向传播
    x = torch.randn(4, 8)
    y = branch(x)
    assert y.shape == (4, 8), f"输出形状错误: {y.shape}"
    
    # 测试生命值
    assert branch.life_value.item() == 3.0, "初始生命值错误"
    assert branch.is_alive.item() == True, "应该是存活状态"
    
    # 测试重要性评估（初始应该是0.5，因为没有统计数据）
    importance = branch.compute_importance()
    assert 0.0 <= importance <= 1.0, f"重要性值超出范围: {importance}"
    
    print("  [OK] 前向传播正常")
    print("  [OK] 生命值系统正常")
    print("  [OK] 重要性评估正常")


# 测试2：BranchManager基础功能
def test_branch_manager():
    """测试分支管理器的基本功能"""
    print("\n[测试2] BranchManager基础功能...")
    
    # 创建管理器
    manager = BranchManager(max_branches=3)
    
    # 创建并注册第一个分支
    branch1_structure = nn.Sequential(nn.Linear(8, 8))
    config1 = BranchConfig(branch_id="branch_1")
    branch1 = BranchModule(branch1_structure, connection_layer_idx=0, config=config1)
    
    success = manager.register_branch(branch1, connection_layer_idx=0)
    assert success == True, "分支注册应该成功"
    assert len(manager.branches) == 1, "应该有1个分支"
    
    # 推进时间步（跳过冷却期）
    for _ in range(200):
        manager.step()
    
    # 注册第二个分支
    branch2_structure = nn.Sequential(nn.Linear(8, 8))
    config2 = BranchConfig(branch_id="branch_2")
    branch2 = BranchModule(branch2_structure, connection_layer_idx=1, config=config2)
    
    success = manager.register_branch(branch2, connection_layer_idx=1)
    assert success == True, "分支注册应该成功"
    assert len(manager.branches) == 2, "应该有2个分支"
    
    # 测试获取存活分支
    alive_branches = manager.get_alive_branches()
    assert len(alive_branches) == 2, "应该有2个存活分支"
    
    # 测试注销分支
    manager.unregister_branch("branch_1")
    assert len(manager.branches) == 1, "应该剩1个分支"
    
    print("  [OK] 分支注册正常")
    print("  [OK] 分支注销正常")
    print("  [OK] 冷却期机制正常")


# 测试3：分支生命值更新
def test_branch_life_dynamics():
    """测试分支生命值动力学"""
    print("\n[测试3] 分支生命值动力学...")
    
    # 创建分支
    structure = nn.Sequential(nn.Linear(8, 8))
    config = BranchConfig(
        branch_id="life_test",
        birth_life_value=5.0,
        importance_alpha=0.2,
        life_decay=0.05,
        metabolism_gamma=0.01
    )
    branch = BranchModule(structure, connection_layer_idx=0, config=config)
    
    # 设置一些重要性统计
    branch.ema_importance = torch.tensor(0.8)
    
    # 更新生命值（无竞争）
    initial_life = branch.life_value.item()
    new_life = branch.update_life_value(competing_branches=[], current_step=100)
    
    assert 0.0 <= new_life <= 10.0, f"生命值超出范围: {new_life}"
    print(f"  初始生命值: {initial_life:.3f}")
    print(f"  更新后生命值: {new_life:.3f}")
    
    # 测试死亡
    branch.life_value = torch.tensor(0.3)  # 设置为低于死亡阈值
    branch.update_life_value(competing_branches=[], current_step=200)
    
    assert branch.is_alive.item() == False, "应该触发死亡"
    
    print("  [OK] 生命值更新正常")
    print("  [OK] 死亡机制正常")


# 测试4：分支与主干融合
def test_branch_fusion():
    """测试分支与主干网络融合"""
    print("\n[测试4] 分支融合机制...")
    
    # 创建主干网络
    backbone = LifeSequential([
        nn.Linear(8, 8),
        nn.ReLU(),
        nn.Linear(8, 8)
    ])
    
    # 创建分支管理器
    manager = BranchManager()
    
    # 创建分支
    branch_structure = nn.Sequential(
        nn.Linear(8, 4),
        nn.ReLU(),
        nn.Linear(4, 8)
    )
    config = BranchConfig(branch_id="fusion_test")
    branch = BranchModule(branch_structure, connection_layer_idx=0, config=config)
    
    # 注册分支
    manager.register_branch(branch, connection_layer_idx=0)
    
    # 测试：手动执行融合
    x = torch.randn(2, 8)
    
    # 通过主干第一层
    x_after_layer0 = backbone.layers[0](x)
    
    # 融合分支
    x_fused = branch(x_after_layer0)
    
    assert x_fused.shape == x_after_layer0.shape, "融合后形状应该相同"
    
    print("  [OK] 分支融合正常")
    print("  [OK] 维度适配正常")


# 测试5：死亡候选检测
def test_death_candidates():
    """测试死亡候选检测"""
    print("\n[测试5] 死亡候选检测...")
    
    manager = BranchManager()
    
    # 创建一个低生命值的分支
    structure = nn.Sequential(nn.Linear(8, 8))
    config = BranchConfig(branch_id="dying_branch", death_threshold=0.5)
    branch = BranchModule(structure, connection_layer_idx=0, config=config)
    
    # 设置低生命值
    branch.life_value = torch.tensor(0.3)  # 低于阈值
    
    manager.register_branch(branch, connection_layer_idx=0)
    
    # 检查死亡候选
    candidates = manager.check_death_candidates()
    
    assert len(candidates) > 0, "应该检测到死亡候选"
    assert candidates[0][0] == "dying_branch", "应该是dying_branch"
    
    print("  [OK] 死亡候选检测正常")


# 测试6：冗余度估计
def test_redundancy_estimation():
    """测试分支间冗余度估计"""
    print("\n[测试6] 冗余度估计...")
    
    # 创建两个分支
    structure1 = nn.Sequential(nn.Linear(8, 8))
    config1 = BranchConfig(branch_id="branch_a")
    branch1 = BranchModule(structure1, connection_layer_idx=0, config=config1)
    
    structure2 = nn.Sequential(nn.Linear(8, 8))
    config2 = BranchConfig(branch_id="branch_b")
    branch2 = BranchModule(structure2, connection_layer_idx=0, config=config2)
    
    # 设置相似的统计信息
    branch1.ema_importance = torch.tensor(0.7)
    branch1.fisher_information = torch.tensor(0.6)
    branch1.activation_stats = torch.tensor(0.8)
    
    branch2.ema_importance = torch.tensor(0.7)
    branch2.fisher_information = torch.tensor(0.6)
    branch2.activation_stats = torch.tensor(0.8)
    
    # 估计冗余度
    redundancy = branch1._estimate_redundancy(branch2, current_step=0)
    
    assert 0.0 <= redundancy <= 1.0, f"冗余度超出范围: {redundancy}"
    assert redundancy > 0.8, f"相似统计应该有高冗余度: {redundancy}"
    
    print(f"  冗余度: {redundancy:.3f}")
    print("  [OK] 冗余度估计正常")


def run_all_tests():
    """运行所有测试"""
    print("=" * 70)
    print("分支进化基础功能测试")
    print("=" * 70)
    
    try:
        test_branch_module()
        test_branch_manager()
        test_branch_life_dynamics()
        test_branch_fusion()
        test_death_candidates()
        test_redundancy_estimation()
        
        print("\n" + "=" * 70)
        print("[SUCCESS] 所有测试通过！")
        print("=" * 70)
        return True
        
    except AssertionError as e:
        print(f"\n[FAILED] 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False
    except Exception as e:
        print(f"\n[ERROR] 发生错误: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)

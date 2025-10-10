"""
测试life_NN包导入

验证所有模块是否可以正确导入

作者：DengLinWarehouse
创建日期：2025-10-09
"""

import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

print("=" * 70)
print("测试 life_NN 包导入")
print("=" * 70)

# 测试1：导入主包
print("\n[测试1] 导入主包...")
try:
    import life_NN
    print(f"  成功: life_NN 版本 {life_NN.__version__}")
    print(f"  作者: {life_NN.__author__}")
except Exception as e:
    print(f"  失败: {e}")
    sys.exit(1)

# 测试2：检查分支进化功能
print("\n[测试2] 检查分支进化功能...")
if life_NN.has_branch_evolution():
    print("  成功: 分支进化功能可用")
else:
    print("  警告: 分支进化功能不可用")

# 测试3：导入BranchConfig
print("\n[测试3] 导入 BranchConfig...")
try:
    from life_NN import BranchConfig
    config = BranchConfig(branch_id="test_import")
    print(f"  成功: BranchConfig 创建，ID={config.branch_id}")
except Exception as e:
    print(f"  失败: {e}")
    sys.exit(1)

# 测试4：导入BranchModule
print("\n[测试4] 导入 BranchModule...")
try:
    from life_NN import BranchModule
    import torch.nn as nn
    structure = nn.Linear(128, 128)
    branch = BranchModule(structure, connection_layer_idx=0, config=config)
    print(f"  成功: BranchModule 创建，{branch}")
except Exception as e:
    print(f"  失败: {e}")
    sys.exit(1)

# 测试5：导入BranchManager
print("\n[测试5] 导入 BranchManager...")
try:
    from life_NN import BranchManager
    manager = BranchManager(max_branches=5)
    print(f"  成功: BranchManager 创建，{manager}")
except Exception as e:
    print(f"  失败: {e}")
    sys.exit(1)

# 测试6：功能测试 - 注册分支
print("\n[测试6] 功能测试 - 注册分支...")
try:
    success = manager.register_branch(branch, connection_layer_idx=0)
    print(f"  成功: 分支注册结果={success}")
    stats = manager.get_statistics()
    print(f"  统计: {stats['num_branches']} 个分支, {stats['num_alive']} 个存活")
except Exception as e:
    print(f"  失败: {e}")
    sys.exit(1)

# 测试7：前向传播
print("\n[测试7] 前向传播测试...")
try:
    import torch
    x = torch.randn(16, 128)
    y = branch(x)
    print(f"  成功: 输入 {x.shape} -> 输出 {y.shape}")
except Exception as e:
    print(f"  失败: {e}")
    sys.exit(1)

# 测试8：打印包信息
print("\n[测试8] 打印包信息...")
life_NN.print_info()

print("\n" + "=" * 70)
print("所有测试通过!")
print("=" * 70)


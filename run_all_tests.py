"""
运行所有分支进化测试

统一执行所有测试文件，生成完整的测试报告

作者：DengLinWarehouse
创建日期：2025-10-09
"""

import subprocess
import sys
import os

# 添加项目根目录到路径
project_root = os.path.dirname(os.path.abspath(__file__))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

print("=" * 70)
print("生命神经网络分支进化 - 完整测试套件")
print("=" * 70)

test_files = [
    ("配置类测试", "tests/test_branch_config.py"),
    ("分支模块测试", "tests/test_branch_module.py"),
    ("分支管理器测试", "tests/test_branch_manager.py"),
    ("分支感知序列测试", "tests/test_branch_aware_life_sequential.py"),
    ("分支进化功能测试", "tests/test_branch_evolution.py"),
]

total_passed = 0
total_failed = 0
failed_tests = []

for name, test_file in test_files:
    print(f"\n{'='*70}")
    print(f"运行: {name}")
    print(f"文件: {test_file}")
    print('='*70)
    
    try:
        result = subprocess.run(
            [sys.executable, test_file],
            capture_output=True,
            text=True,
            cwd=project_root
        )
        
        print(result.stdout)
        
        if result.returncode == 0:
            # 从输出中提取通过数量
            import re
            match = re.search(r'(\d+) passed', result.stdout)
            if match:
                passed = int(match.group(1))
                total_passed += passed
                print(f"[OK] {name}: {passed}个测试通过")
        else:
            print(result.stderr)
            # 提取失败信息
            match_passed = re.search(r'(\d+) passed', result.stdout)
            match_failed = re.search(r'(\d+) failed', result.stdout)
            
            if match_passed:
                total_passed += int(match_passed.group(1))
            if match_failed:
                failed = int(match_failed.group(1))
                total_failed += failed
                failed_tests.append((name, test_file))
            
            print(f"[FAILED] {name}: 有测试失败")
            
    except Exception as e:
        print(f"[ERROR] 运行测试时出错: {e}")
        failed_tests.append((name, test_file))
        total_failed += 1

# 最终报告
print("\n" + "=" * 70)
print("测试总结")
print("=" * 70)
print(f"[PASS] 通过: {total_passed}个")
print(f"[FAIL] 失败: {total_failed}个")
print(f"[RATE] 通过率: {total_passed/(total_passed+total_failed)*100:.1f}%")

if failed_tests:
    print("\n失败的测试文件:")
    for name, path in failed_tests:
        print(f"  - {name} ({path})")
    print("\n建议:")
    print("  使用 pytest 获取详细错误信息:")
    for name, path in failed_tests:
        print(f"    pytest {path} -v")
else:
    print("\n[SUCCESS] 所有测试通过！")

print("=" * 70)

sys.exit(0 if total_failed == 0 else 1)


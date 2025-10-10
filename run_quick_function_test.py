#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LNN快速功能验证脚本
5-10分钟内快速验证所有功能是否能正常触发
"""

import sys
import subprocess
from pathlib import Path

# Windows UTF-8修复
if sys.platform == 'win32':
    import codecs
    sys.stdout = codecs.getwriter('utf-8')(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter('utf-8')(sys.stderr.buffer, 'strict')

def main():
    print("=" * 70)
    print("  LNN快速功能验证测试")
    print("  预计用时: 5-10分钟")
    print("  目标: 验证所有功能能否正常触发")
    print("=" * 70)
    print()
    
    project_root = Path(__file__).parent
    config = "life_NN/configs/tasks/cifar100_quick_function_test.yaml"
    train_script = project_root / "life_NN" / "run_unified_experiment.py"
    
    if not train_script.exists():
        print(f"[错误] 训练脚本不存在: {train_script}")
        return 1
    
    if not (project_root / config).exists():
        print(f"[错误] 配置文件不存在: {config}")
        return 1
    
    print(f"[信息] 配置文件: {config}")
    print(f"[信息] 训练模式: 3轮快速验证")
    print()
    print("=" * 70)
    print("开始训练...")
    print("=" * 70)
    print()
    
    cmd = [sys.executable, str(train_script), "--config", config]
    
    try:
        result = subprocess.run(cmd, cwd=str(project_root))
        return result.returncode
    except KeyboardInterrupt:
        print("\n\n[提示] 训练被用户中断")
        return 1
    except Exception as e:
        print(f"\n[错误] {e}")
        return 1

if __name__ == "__main__":
    sys.exit(main())


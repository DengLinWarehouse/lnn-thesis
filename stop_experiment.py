#!/usr/bin/env python3
"""
紧急停止实验脚本

用于立即停止过度增长的网络训练，防止系统资源耗尽。
作者：Aether Code
"""

import os
import signal
import psutil
import sys

def find_and_kill_training_processes():
    """查找并终止训练进程"""
    killed_processes = []
    
    for proc in psutil.process_iter(['pid', 'name', 'cmdline']):
        try:
            # 检查是否为Python训练进程
            if proc.info['name'] == 'python.exe' or proc.info['name'] == 'python':
                cmdline = ' '.join(proc.info['cmdline']) if proc.info['cmdline'] else ''
                
                # 检查是否包含训练相关关键词
                training_keywords = [
                    'run_unified_experiment.py',
                    'cifar100_depth_optimized.yaml',
                    'life_NN',
                    'train'
                ]
                
                if any(keyword in cmdline for keyword in training_keywords):
                    print(f"🔍 发现训练进程: PID={proc.info['pid']}")
                    print(f"   命令行: {cmdline}")
                    
                    # 终止进程
                    proc.terminate()
                    killed_processes.append(proc.info['pid'])
                    print(f"   ✅ 已发送终止信号")
                    
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            pass
    
    return killed_processes

def main():
    print("🛑 紧急停止实验脚本")
    print("=" * 40)
    
    # 查找并终止训练进程
    killed_pids = find_and_kill_training_processes()
    
    if killed_pids:
        print(f"\n✅ 成功停止 {len(killed_pids)} 个训练进程")
        print("进程ID:", killed_pids)
    else:
        print("\n❌ 未找到正在运行的训练进程")
    
    print("\n📋 建议操作:")
    print("1. 检查终端是否已停止输出")
    print("2. 使用Ctrl+C在终端中强制中断")
    print("3. 如果需要，重启Python环境")

if __name__ == "__main__":
    main()

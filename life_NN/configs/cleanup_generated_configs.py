#!/usr/bin/env python3
"""
配置文件清理脚本
清理由配置管理器生成的临时配置文件
"""

import os
import glob
from pathlib import Path

def cleanup_generated_configs():
    """清理生成的配置文件"""
    tasks_dir = Path(__file__).parent / "tasks"
    
    # 查找所有生成的配置文件
    generated_patterns = [
        "*_generated.yaml",
        "*_accuracy_guided_*.yaml"
    ]
    
    cleaned_files = []
    
    for pattern in generated_patterns:
        files = list(tasks_dir.glob(pattern))
        for file_path in files:
            print(f"删除生成的配置文件: {file_path.name}")
            file_path.unlink()
            cleaned_files.append(file_path.name)
    
    if cleaned_files:
        print(f"\n✅ 共清理了 {len(cleaned_files)} 个生成的配置文件")
    else:
        print("✅ 没有找到需要清理的生成配置文件")
    
    return cleaned_files

if __name__ == "__main__":
    print("🧹 开始清理生成的配置文件...")
    cleanup_generated_configs()
    print("🎉 清理完成！")

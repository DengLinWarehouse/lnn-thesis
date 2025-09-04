#!/usr/bin/env python3
"""
超简单启动脚本 - 一键启动分析工具
专为完全新手设计，提供最简单的使用方式
"""

import os
import sys
from pathlib import Path

def main():
    """超简单主函数"""
    print("🎯 生命神经网络分析工具 - 超简单版")
    print("=" * 50)
    print("✨ 正在为您启动分析工具...")
    print()
    
    # 检查是否在正确目录
    if not Path("life_NN").exists():
        print("❌ 错误：未找到 life_NN 目录")
        print("💡 请确保在项目根目录下运行此脚本")
        print("💡 正确的目录应该包含 life_NN/ 文件夹")
        input("\n按回车键退出...")
        return
    
    print("✅ 项目目录检查通过")
    print("🚀 启动交互式分析工具...")
    print()
    
    try:
        # 导入并启动交互式分析器
        from .interactive_analyzer import run_interactive
        run_interactive()
    except ImportError as e:
        print("❌ 导入错误：", str(e))
        print("💡 请确保所有必要的模块都已安装")
        print("💡 尝试运行：pip install -r requirements.txt")
        input("\n按回车键退出...")
    except Exception as e:
        print("❌ 启动失败：", str(e))
        print("💡 请检查Python环境和依赖包")
        input("\n按回车键退出...")

if __name__ == "__main__":
    main()

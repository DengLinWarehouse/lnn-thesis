#!/usr/bin/env python3
"""
生命神经网络项目统一管理器

替换原有的多个管理器脚本，提供单一入口点的项目管理体验。
整合训练、分析、监控功能，消除管理器间的功能重叠。

使用方式:
    python unified_manager.py --help                    # 查看帮助
    python unified_manager.py --start-training cifar100:balanced  # 启动训练
    python unified_manager.py --run-analysis cifar100:report      # 运行分析
    python unified_manager.py --status                            # 查看状态

作者: DengLinWarehouse  
版本: v1.0 - 管理器整合版
日期: 2025年9月19日
"""

import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from management import CoreManager


def main():
    """统一管理器主入口"""
    try:
        # 初始化核心管理器
        manager = CoreManager()
        
        # 调用原有的命令行界面
        manager.main()
        
    except KeyboardInterrupt:
        print("\n🛑 用户中断操作")
        sys.exit(0)
    except Exception as e:
        print(f"❌ 管理器运行错误: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()

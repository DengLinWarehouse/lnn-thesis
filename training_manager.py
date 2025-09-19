#!/usr/bin/env python3
"""
训练任务管理器 - 统一入口包装器

这是training_management模块的入口包装器，提供向后兼容的接口。
实际功能由training_management/模块化实现提供。

使用方法：
    from training_manager import TrainingTaskManager
    
    manager = TrainingTaskManager()
    manager.start_training("config.yaml")
    
或命令行使用：
    python training_manager.py list                    # 列出可用任务
    python training_manager.py train config.yaml      # 启动训练
    python training_manager.py monitor exp_name task  # 监控进度
    python training_manager.py analyze exp_name task  # 分析结果
"""

# 从模块化实现中导入所有功能
from training_management import (
    TrainingTaskManager,
    TaskConfigManager, 
    TaskExecutor,
    TaskMonitor
)

# 为了向后兼容，将TrainingTaskManager作为默认导出
TrainingManager = TrainingTaskManager

__all__ = [
    'TrainingTaskManager',
    'TrainingManager',  # 向后兼容别名
    'TaskConfigManager',
    'TaskExecutor', 
    'TaskMonitor'
]


def main():
    """命令行接口"""
    import argparse
    import sys
    from pathlib import Path
    
    parser = argparse.ArgumentParser(
        description="训练任务管理器 - 统一训练管理系统",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例：
  %(prog)s list                    # 列出可用配置和任务
  %(prog)s validate config.yaml   # 验证配置文件
  %(prog)s train config.yaml      # 启动训练任务
  %(prog)s monitor exp1 cifar100   # 监控训练进度
  %(prog)s analyze exp1 cifar100   # 分析训练结果
  %(prog)s status                  # 查看系统状态

详细命令参考: COMMAND_REFERENCE.md 中的"系统管理命令"部分
        """
    )
    
    parser.add_argument(
        "command", 
        choices=["list", "validate", "train", "monitor", "analyze", "status"],
        help="要执行的命令"
    )
    
    parser.add_argument(
        "config_or_exp", 
        nargs="?",
        help="配置文件路径（train/validate）或实验名称（monitor/analyze）"
    )
    
    parser.add_argument(
        "task_name",
        nargs="?", 
        help="任务名称（用于monitor/analyze命令）"
    )
    
    parser.add_argument(
        "--workspace",
        type=str,
        help="工作空间根目录（默认为当前项目根目录）"
    )
    
    args = parser.parse_args()
    
    try:
        # 创建训练管理器实例
        workspace_root = Path(args.workspace) if args.workspace else None
        manager = TrainingTaskManager(workspace_root)
        
        if args.command == "list":
            print("可用配置和任务：")
            configs = manager.list_available_configs()
            for config in configs:
                print(f"  - {config}")
                
        elif args.command == "validate":
            if not args.config_or_exp:
                parser.error("validate命令需要指定配置文件路径")
            result = manager.validate_config(args.config_or_exp)
            if result["valid"]:
                print(f"配置文件验证通过: {args.config_or_exp}")
            else:
                print(f"配置文件验证失败: {result['error']}")
                sys.exit(1)
                
        elif args.command == "train":
            if not args.config_or_exp:
                parser.error("train命令需要指定配置文件路径")
            print(f"启动训练: {args.config_or_exp}")
            result = manager.start_training(args.config_or_exp)
            print(f"训练结果: {result}")
            
        elif args.command == "monitor":
            if not args.config_or_exp or not args.task_name:
                parser.error("monitor命令需要指定实验名称和任务名称")
            print(f"监控训练进度: {args.config_or_exp}/{args.task_name}")
            progress = manager.monitor_training_progress(args.config_or_exp, args.task_name)
            print(f"训练进度: {progress}")
            
        elif args.command == "analyze":
            if not args.config_or_exp or not args.task_name:
                parser.error("analyze命令需要指定实验名称和任务名称") 
            print(f"分析训练结果: {args.config_or_exp}/{args.task_name}")
            analysis = manager.analyze_training_results(args.config_or_exp, args.task_name)
            print(f"分析结果: {analysis}")
            
        elif args.command == "status":
            print("系统状态检查...")
            status = manager.get_system_status()
            print(f"系统状态: {status}")
            
    except Exception as e:
        print(f"执行失败: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

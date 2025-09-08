#!/usr/bin/env python3
"""
优化配置系统演示脚本

展示精简-科学-高效的配置文件管理系统的使用方法
"""

import sys
from pathlib import Path

# 添加path以便导入配置管理器
sys.path.append(str(Path(__file__).parent))

from enhanced_config_manager import EnhancedLNNConfigManager, create_task_config
import yaml


def demo_enhanced_config_system():
    """演示增强配置系统的功能"""
    
    print("🚀 生命神经网络优化配置系统演示")
    print("=" * 60)
    
    # 创建配置管理器
    manager = EnhancedLNNConfigManager()
    
    # 演示各个任务的配置构建
    tasks = ['cifar100', 'ptb', 'creditcardfraud']
    
    for task_name in tasks:
        print(f"\n📋 处理任务: {task_name.upper()}")
        print("-" * 40)
        
        try:
            # 方式1: 使用管理器直接构建
            print("  🔧 使用增强配置管理器构建统一配置...")
            config = manager.build_unified_config(task_name)
            
            # 验证配置
            print("  🔍 验证配置完整性...")
            is_valid = manager.validate_config(config)
            
            if is_valid:
                print("  ✅ 配置验证通过")
                
                # 显示配置摘要
                summary = manager.get_config_summary(config)
                print(f"\n{summary}")
                
                # 保存统一配置到文件
                output_path = Path(f"tasks/{task_name}_unified_demo.yaml")
                manager.save_unified_config(config, output_path)
                
                # 分析配置结构
                print(f"\n  📊 配置结构分析:")
                print(f"    - 总配置项数: {count_config_items(config)}")
                print(f"    - 主要配置段: {list(config.keys())}")
                
            else:
                print("  ❌ 配置验证失败")
                
        except Exception as e:
            print(f"  ❌ 处理失败: {e}")
    
    print("\n" + "=" * 60)
    print("🎯 演示完成!")
    
    # 展示配置系统的优势
    demonstrate_advantages()


def demonstrate_advantages():
    """展示优化配置系统的优势"""
    
    print("\n💡 优化配置系统的核心优势:")
    print("-" * 40)
    
    advantages = [
        ("精简", "消除参数重复，每个参数只在最合适的地方定义一次"),
        ("科学", "公共参数与特定参数分离，层次清晰易维护"),
        ("高效", "智能配置合并，自动处理参数继承和覆盖"),
        ("灵活", "支持模块化扩展，易于添加新任务和模型"),
        ("安全", "完整的配置验证，确保配置一致性和有效性")
    ]
    
    for i, (title, description) in enumerate(advantages, 1):
        print(f"  {i}. {title}: {description}")
    
    print("\n📁 新的配置文件结构:")
    print("  ├── common/")
    print("  │   ├── base.yaml                    # 系统级基础配置")
    print("  │   ├── lnn_defaults.yaml           # LNN核心公共配置")
    print("  │   ├── training_defaults.yaml      # 训练公共配置") 
    print("  │   └── model_life_defaults.yaml    # 模型生命机制公共配置")
    print("  ├── models/")
    print("  │   ├── cnn.yaml                    # CNN特有配置（精简版）")
    print("  │   ├── mlp.yaml                    # MLP特有配置（精简版）")
    print("  │   └── lstm.yaml                   # LSTM特有配置（精简版）")
    print("  └── tasks/")
    print("      ├── cifar100_optimized.yaml     # CIFAR-100特有配置（精简版）")
    print("      ├── ptb_optimized.yaml          # PTB特有配置（精简版）")
    print("      └── creditcardfraud_optimized.yaml # 信用卡特有配置（精简版）")


def count_config_items(config, prefix=""):
    """递归计算配置项数量"""
    count = 0
    for key, value in config.items():
        if isinstance(value, dict):
            count += count_config_items(value, f"{prefix}{key}.")
        else:
            count += 1
    return count


def compare_configs():
    """对比优化前后的配置文件大小"""
    
    print("\n📊 配置文件优化效果对比:")
    print("-" * 40)
    
    tasks = ['cifar100', 'ptb', 'creditcardfraud']
    
    for task in tasks:
        original_path = Path(f"tasks/{task}.yaml")
        optimized_path = Path(f"tasks/{task}_optimized.yaml")
        
        if original_path.exists() and optimized_path.exists():
            original_size = original_path.stat().st_size
            optimized_size = optimized_path.stat().st_size
            reduction = (1 - optimized_size / original_size) * 100
            
            print(f"  {task.upper()}:")
            print(f"    原始配置: {original_size} 字节")
            print(f"    优化配置: {optimized_size} 字节")
            print(f"    减少比例: {reduction:.1f}%")
        else:
            print(f"  {task.upper()}: 文件不存在，跳过对比")


def create_all_optimized_configs():
    """创建所有任务的优化配置"""
    
    print("\n🔄 创建所有任务的优化配置文件...")
    
    tasks = ['cifar100', 'ptb', 'creditcardfraud']
    
    for task in tasks:
        try:
            config = create_task_config(
                task_name=task,
                output_dir="tasks",
                custom_overrides=None
            )
            print(f"  ✅ {task} 优化配置创建成功")
            
        except Exception as e:
            print(f"  ❌ {task} 优化配置创建失败: {e}")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="优化配置系统演示")
    parser.add_argument("--demo", action="store_true", help="运行完整演示")
    parser.add_argument("--compare", action="store_true", help="对比配置文件大小") 
    parser.add_argument("--create", action="store_true", help="创建所有优化配置")
    parser.add_argument("--task", help="为特定任务创建配置")
    
    args = parser.parse_args()
    
    if args.demo:
        demo_enhanced_config_system()
    elif args.compare:
        compare_configs()
    elif args.create:
        create_all_optimized_configs()
    elif args.task:
        print(f"🎯 为任务 {args.task} 创建优化配置...")
        config = create_task_config(args.task, "tasks")
        print("✅ 完成!")
    else:
        print("请指定操作选项，使用 --help 查看帮助")

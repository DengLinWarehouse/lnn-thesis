#!/usr/bin/env python3
"""
准确率指导LNN快速配置工具

这个脚本提供简单的命令行接口来快速切换和创建配置文件。
"""

import argparse
import sys
from pathlib import Path

# 添加项目路径
sys.path.append(str(Path(__file__).parent))

from life_NN.configs.create_config import create_config_preset, save_config

def main():
    parser = argparse.ArgumentParser(
        description="准确率指导LNN快速配置工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 创建新手配置
  python quick_config.py --preset beginner --epochs 20
  
  # 创建平衡配置并运行
  python quick_config.py --preset balanced --epochs 50 --run
  
  # 禁用准确率指导，使用传统LNN
  python quick_config.py --disable-accuracy-guidance
  
  # 只启用基础功能，禁用高级特性
  python quick_config.py --basic-only
        """
    )
    
    parser.add_argument(
        "--preset", 
        choices=["beginner", "conservative", "balanced", "aggressive"],
        default="balanced",
        help="配置预设类型 (默认: balanced)"
    )
    
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="训练轮数 (默认: 50)"
    )
    
    parser.add_argument(
        "--accuracy-weight",
        type=float,
        help="准确率权重 (0.0-1.0)"
    )
    
    parser.add_argument(
        "--disable-accuracy-guidance",
        action="store_true",
        help="禁用准确率指导，使用传统LNN"
    )
    
    parser.add_argument(
        "--disable-sensitivity",
        action="store_true", 
        help="禁用敏感性分析"
    )
    
    parser.add_argument(
        "--basic-only",
        action="store_true",
        help="只启用基础功能"
    )
    
    parser.add_argument(
        "--output",
        default="life_NN/configs/tasks/accuracy_guided_cifar100_custom.yaml",
        help="输出配置文件路径"
    )
    
    parser.add_argument(
        "--run",
        action="store_true",
        help="生成配置后立即运行训练"
    )
    
    args = parser.parse_args()
    
    # 生成配置
    config = create_config_preset(args.preset)
    
    # 应用自定义设置
    config["training"]["epochs"] = args.epochs
    config["scheduler"]["T_max"] = args.epochs
    
    if args.accuracy_weight is not None:
        config["accuracy_guidance"]["accuracy_weight"] = args.accuracy_weight
        config["accuracy_guidance"]["gradient_weight"] = 1.0 - args.accuracy_weight
    
    if args.disable_accuracy_guidance:
        config["accuracy_guidance"]["enabled"] = False
        print("🔔 准确率指导已禁用，将使用传统LNN训练")
    
    if args.disable_sensitivity:
        config["accuracy_guidance"]["sensitivity_analysis"]["enabled"] = False
        print("🔔 敏感性分析已禁用")
    
    if args.basic_only:
        # 禁用高级功能
        config["accuracy_guidance"]["adaptive_weights"]["enabled"] = False
        config["accuracy_guidance"]["sensitivity_analysis"]["enable_batch_analysis"] = False
        config["accuracy_guidance"]["sensitivity_analysis"]["enable_smart_sampling"] = False
        config["lnn"]["layer_dynamics"]["enabled"] = False
        print("🔔 基础模式：已禁用高级功能")
    
    # 保存配置
    save_config(config, args.output)
    
    # 显示配置摘要
    print(f"\n📊 配置摘要:")
    print(f"   预设类型: {args.preset}")
    print(f"   训练轮数: {args.epochs}")
    print(f"   准确率指导: {'启用' if config['accuracy_guidance']['enabled'] else '禁用'}")
    print(f"   敏感性分析: {'启用' if config['accuracy_guidance']['sensitivity_analysis']['enabled'] else '禁用'}")
    print(f"   自适应权重: {'启用' if config['accuracy_guidance']['adaptive_weights']['enabled'] else '禁用'}")
    
    if config["accuracy_guidance"]["enabled"]:
        print(f"   准确率权重: {config['accuracy_guidance']['accuracy_weight']}")
        print(f"   梯度权重: {config['accuracy_guidance']['gradient_weight']}")
    
    # 立即运行训练
    if args.run:
        import subprocess
        print(f"\n🚀 开始训练...")
        cmd = ["python", "run_accuracy_guided_experiment.py", "--config", args.output]
        subprocess.run(cmd)

if __name__ == "__main__":
    main()

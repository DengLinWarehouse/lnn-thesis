#!/usr/bin/env python3
"""
准确率指导的生命神经网络实验运行脚本

这是一个简单的入口脚本，用于快速运行准确率指导的LNN实验。

使用方法:
    # 运行基础示例
    python run_accuracy_guided_experiment.py
    
    # 运行高级示例
    python run_accuracy_guided_experiment.py --example advanced
    
    # 运行对比实验
    python run_accuracy_guided_experiment.py --example comparison
    
    # 使用自定义配置
    python run_accuracy_guided_experiment.py --config life_NN/configs/tasks/accuracy_guided_cifar100.yaml
    
    # 指定设备
    python run_accuracy_guided_experiment.py --device cuda:0
"""

import sys
import os
import argparse
import yaml
from pathlib import Path

import torch

# 导入训练器
from life_NN.trainers.accuracy_guided_cifar100 import run_accuracy_guided_training


def main():
    parser = argparse.ArgumentParser(
        description="Run Accuracy-Guided Life Neural Network Experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        "--config", 
        type=str, 
        default="life_NN/configs/tasks/accuracy_guided_cifar100.yaml",
        help="Path to configuration file"
    )
    
    parser.add_argument(
        "--example", 
        type=str, 
        choices=["basic", "advanced", "comparison"],
        help="Run predefined example instead of config file"
    )
    
    parser.add_argument(
        "--device", 
        type=str, 
        default="auto",
        help="Device to use (auto, cpu, cuda, cuda:0, etc.)"
    )
    
    parser.add_argument(
        "--epochs", 
        type=int,
        help="Override number of training epochs"
    )
    
    parser.add_argument(
        "--batch-size", 
        type=int,
        help="Override batch size"
    )
    
    parser.add_argument(
        "--lr", 
        type=float,
        help="Override learning rate"
    )
    
    parser.add_argument(
        "--accuracy-weight", 
        type=float,
        help="Override accuracy guidance weight"
    )
    
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="./life_NN/experiments",
        help="Output directory for results"
    )
    
    parser.add_argument(
        "--name", 
        type=str,
        help="Experiment name"
    )
    
    parser.add_argument(
        "--seed", 
        type=int, 
        default=42,
        help="Random seed"
    )
    
    parser.add_argument(
        "--debug", 
        action="store_true",
        help="Enable debug mode"
    )
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    
    # 设置设备
    if args.device != "auto":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device.replace("cuda:", "")
    
    # 创建输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("🧠 Accuracy-Guided Life Neural Network Experiment")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name()}")
    print(f"Random seed: {args.seed}")
    print(f"Output directory: {output_dir}")
    
    try:
        if args.example:
            # 运行预定义示例
            print(f"\n🚀 Running predefined example: {args.example}")
            
            # 导入示例模块
            from examples.accuracy_guided_training_example import (
                run_basic_example, run_advanced_example, run_comparison_example
            )
            
            if args.example == "basic":
                run_basic_example()
            elif args.example == "advanced":
                run_advanced_example()
            elif args.example == "comparison":
                run_comparison_example()
        
        else:
            # 使用配置文件
            print(f"\n📋 Loading configuration from: {args.config}")
            
            if not Path(args.config).exists():
                print(f"❌ Configuration file not found: {args.config}")
                return 1
            
            # 加载配置
            with open(args.config, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            # 应用命令行覆盖
            if args.epochs:
                config["training"]["epochs"] = args.epochs
                print(f"  Override epochs: {args.epochs}")
            
            if args.batch_size:
                config["data"]["batch_size"] = args.batch_size
                print(f"  Override batch size: {args.batch_size}")
            
            if args.lr:
                config["optimizer"]["lr"] = args.lr
                print(f"  Override learning rate: {args.lr}")
            
            if args.accuracy_weight:
                config["accuracy_guidance"]["accuracy_weight"] = args.accuracy_weight
                config["accuracy_guidance"]["gradient_weight"] = 1.0 - args.accuracy_weight
                print(f"  Override accuracy weight: {args.accuracy_weight}")
            
            if args.name:
                config["experiment"]["name"] = args.name
                print(f"  Override experiment name: {args.name}")
            
            if args.debug:
                config["experiment"]["debug_mode"] = True
                config["training"]["epochs"] = min(5, config["training"]["epochs"])
                print(f"  Debug mode enabled - reduced epochs to {config['training']['epochs']}")
            
            # 更新输出路径
            experiment_name = config["experiment"]["name"]
            config["training"]["save_path"] = str(output_dir / f"{experiment_name}_best.pth")
            config["monitoring"]["tensorboard_log_dir"] = str(output_dir / "logs" / experiment_name)
            # 兼容不同配置结构
            if "analyzer" in config["accuracy_guidance"]:
                config["accuracy_guidance"]["analyzer"]["report_save_dir"] = str(output_dir / "analysis_reports")
            elif "advanced" in config["accuracy_guidance"] and "analyzer_settings" in config["accuracy_guidance"]["advanced"]:
                config["accuracy_guidance"]["advanced"]["analyzer_settings"]["report_directory"] = str(output_dir / "analysis_reports")
            else:
                # 为简化配置创建analyzer配置
                config["accuracy_guidance"]["analyzer"] = {
                    "report_save_dir": str(output_dir / "analysis_reports")
                }
            
            print(f"\n🚀 Starting experiment: {experiment_name}")
            print(f"Configuration:")
            print(f"  Epochs: {config['training']['epochs']}")
            print(f"  Batch size: {config['data']['batch_size']}")
            print(f"  Learning rate: {config['optimizer']['lr']}")
            print(f"  Accuracy weight: {config['accuracy_guidance']['accuracy_weight']}")
            print(f"  Gradient weight: {config['accuracy_guidance']['gradient_weight']}")
            
            # 运行训练
            results = run_accuracy_guided_training(config)
            
            if results["success"]:
                print("\n✅ Training completed successfully!")
                
                # 显示结果
                best_acc = results["results"]["best_val_accuracy"]
                print(f"🎯 Best validation accuracy: {best_acc:.4f}")
                
                # 保存结果摘要
                summary_file = output_dir / f"{experiment_name}_summary.json"
                import json
                with open(summary_file, 'w', encoding='utf-8') as f:
                    json.dump(results["summary"], f, indent=2, ensure_ascii=False)
                print(f"📄 Summary saved to: {summary_file}")
                
                # 显示文件位置
                print(f"\n📁 Results saved to:")
                print(f"  Model: {config['training']['save_path']}")
                print(f"  Logs: {config['monitoring']['tensorboard_log_dir']}")
                print(f"  Analysis: {config['accuracy_guidance']['analyzer']['report_save_dir']}")
                
            else:
                print(f"\n❌ Training failed: {results['error']}")
                return 1
        
        print(f"\n🎉 Experiment completed successfully!")
        print(f"💡 To view TensorBoard logs, run:")
        print(f"   tensorboard --logdir {output_dir}/logs")
        
        return 0
        
    except KeyboardInterrupt:
        print("\n⏹️  Experiment interrupted by user")
        return 1
    
    except Exception as e:
        print(f"\n💥 Unexpected error: {e}")
        if args.debug:
            import traceback
            traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

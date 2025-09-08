#!/usr/bin/env python3
"""
统一LNN实验运行脚本

这个脚本支持：
1. 自动识别配置中的准确率指导模式
2. 根据模式选择合适的训练器 (传统LNN 或 准确率指导LNN)
3. 动态应用预设配置
4. 统一的参数覆盖和设备管理
"""

import argparse
import sys
import torch
import random
import numpy as np
import copy
from pathlib import Path

# 添加项目路径
sys.path.append(str(Path(__file__).parent.parent))

from life_NN.configs.config_manager import LNNConfigManager
from life_NN.trainers import cifar100, credit, ptb
from life_NN.trainers.accuracy_guided_cifar100 import AccuracyGuidedCIFAR100Trainer

def set_seed(seed: int):
    """设置随机种子"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def convert_config_for_accuracy_guided_trainer(config: dict) -> dict:
    """将统一配置转换为准确率指导训练器期望的格式"""
    converted_config = copy.deepcopy(config)
    
    # 创建 lnn 配置节，包含准确率指导训练器期望的参数
    if 'lnn' in config:
        lnn_config = config['lnn']
        # 将 lnn 配置保持在 lnn 节下，但只包含需要的参数
        converted_config['lnn'] = {
            'life_decay': lnn_config.get('life_decay', 1.0e-4),
            'death_threshold': lnn_config.get('death_threshold', 2.0),
            'kill_fraction_max': lnn_config.get('kill_fraction_max', 0.01),
            'ema_alpha': lnn_config.get('ema_alpha', 0.9),
            'ema_input_alpha': lnn_config.get('ema_input_alpha', 0.95),
        }
    
    # 如果backbone是life_cnn，创建适当的life_cnn_config
    if 'model' in config and config['model'].get('backbone') == 'life_cnn':
        if 'life_cnn_config' not in converted_config['model']:
            converted_config['model']['life_cnn_config'] = {
                'output_dim': 512,
                'channels': [64, 128, 256, 512],
                'use_dropout': True,
                'dropout_rate': 0.1,
                # 添加 life_config 子字典，这样 LifeCnnBackbone 可以正确处理生命相关参数
                'life_config': {
                    'life_init': 1.0,
                    'life_decay': converted_config.get('lnn', {}).get('life_decay', 1.0e-4),
                    'death_threshold': converted_config.get('lnn', {}).get('death_threshold', 2.0),
                    'kill_fraction_max': converted_config.get('lnn', {}).get('kill_fraction_max', 0.01),
                    'ema_alpha': converted_config.get('lnn', {}).get('ema_alpha', 0.9),
                }
            }
    
    # 确保模型配置兼容
    if 'model' in config and 'head' in config['model']:
        head_config = config['model']['head']
        if 'layers' in head_config:
            converted_config['model']['head']['layers'] = head_config['layers']
    
    # 确保数据配置兼容
    if 'data' not in converted_config:
        converted_config['data'] = {}
    
    if 'train' in config:
        train_config = config['train']
        if 'batch_size' in train_config:
            converted_config['data']['batch_size'] = train_config['batch_size']
        
        # 训练配置兼容
        converted_config['training'] = {
            'epochs': train_config.get('epochs', 100),
            'log_interval': train_config.get('log_interval', 50),
            'val_interval': train_config.get('val_interval', 500),
        }
    
    # 优化器配置兼容
    if 'train' in config and 'optimizer' in config['train']:
        converted_config['optimizer'] = config['train']['optimizer']
    
    # 调度器配置兼容
    if 'train' in config and 'scheduler' in config['train']:
        converted_config['scheduler'] = config['train']['scheduler']
    
    # 添加数据集配置
    if 'dataset' in config:
        converted_config['dataset'] = config['dataset']
    
    return converted_config

def run_training(config: dict, device: str):
    """根据配置选择合适的训练方法并执行"""
    
    # 检查是否启用准确率指导
    accuracy_guidance = config.get('accuracy_guidance', {})
    guidance_enabled = accuracy_guidance.get('enabled', False)
    
    # 根据数据集类型选择训练器
    dataset_name = config.get('dataset', {}).get('name', '').lower()
    
    if guidance_enabled:
        print("🎯 Using Accuracy-Guided LNN Trainer")
        if dataset_name == 'cifar100':
            # 转换配置为准确率指导训练器期望的格式
            converted_config = convert_config_for_accuracy_guided_trainer(config)
            trainer = AccuracyGuidedCIFAR100Trainer(converted_config)
            trainer.train()
        else:
            print(f"⚠️  准确率指导训练目前只支持CIFAR-100，当前数据集：{dataset_name}")
            print("🔄 回退到传统LNN训练...")
            guidance_enabled = False
    
    if not guidance_enabled:
        print("🧠 Using Traditional LNN Function-based Training")
        # 根据数据集选择对应的训练器
        if dataset_name == 'cifar100':
            cifar100.train(config)
        elif dataset_name == 'creditcardfraud':
            credit.train(config)
        elif dataset_name == 'ptb':
            ptb.train(config)
        else:
            raise ValueError(f"不支持的数据集类型: {dataset_name}")

def main():
    parser = argparse.ArgumentParser(
        description="统一LNN实验运行脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 使用原始配置 (传统LNN)
  python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml
  
  # 快速启用准确率指导 (平衡模式)
  python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --accuracy-mode balanced
  
  # 使用配置管理器生成的配置
  python life_NN/configs/config_manager.py --task cifar100 --mode balanced
  python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100_accuracy_guided_balanced.yaml
  
  # 参数覆盖
  python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --accuracy-mode beginner --epochs 20 --lr 0.001
        """
    )
    
    # 基础参数
    parser.add_argument("--config", required=True, help="配置文件路径")
    parser.add_argument("--device", default="auto", help="设备选择 (auto/cpu/cuda:0)")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--output-dir", help="输出目录覆盖")
    
    # 准确率指导控制
    parser.add_argument("--accuracy-mode", 
                       choices=["disabled", "beginner", "balanced", "aggressive", "conservative"],
                       help="覆盖配置中的准确率指导模式")
    parser.add_argument("--disable-accuracy-guidance", action="store_true",
                       help="禁用准确率指导")
    
    # 训练参数覆盖
    parser.add_argument("--epochs", type=int, help="训练轮数")
    parser.add_argument("--batch-size", type=int, help="批次大小")
    parser.add_argument("--lr", type=float, help="学习率")
    
    # 准确率指导参数覆盖
    parser.add_argument("--accuracy-weight", type=float, help="准确率权重 (0.0-1.0)")
    parser.add_argument("--analysis-interval", type=int, help="敏感性分析间隔")
    parser.add_argument("--max-samples", type=int, help="敏感性分析最大样本数")
    
    # 调试和模式
    parser.add_argument("--debug", action="store_true", help="调试模式 (减少epochs)")
    parser.add_argument("--dry-run", action="store_true", help="干运行模式 (只验证配置)")
    parser.add_argument("--name", help="实验名称覆盖")
    
    args = parser.parse_args()
    
    # 设置设备
    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device
    
    print("🧠 Unified LNN Experiment Runner")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"CUDA device: {torch.cuda.get_device_name()}")
    print(f"Using device: {device}")
    print(f"Random seed: {args.seed}")
    
    # 设置随机种子
    set_seed(args.seed)
    
    try:
        # 加载和处理配置
        config_manager = LNNConfigManager()
        print(f"\n📋 Loading configuration from: {args.config}")
        
        # 确定准确率指导模式
        if args.disable_accuracy_guidance:
            accuracy_mode = "disabled"
            print("  Accuracy guidance disabled by command line flag")
        elif args.accuracy_mode:
            accuracy_mode = args.accuracy_mode
            print(f"  Accuracy guidance mode overridden to: {accuracy_mode}")
        else:
            # 从配置文件读取
            base_config = config_manager.load_config(args.config)
            accuracy_mode = base_config.get('accuracy_guidance_mode', 'disabled')
            print(f"  Accuracy guidance mode from config: {accuracy_mode}")
        
        # 创建统一配置
        config = config_manager.create_unified_config(
            task_config_path=args.config,
            accuracy_guidance_mode=accuracy_mode
        )
        
        # 调试信息
        print(f"  Configuration loaded. Accuracy guidance enabled: {config.get('accuracy_guidance', {}).get('enabled', False)}")
        
        # 应用命令行参数覆盖
        if args.epochs is not None:
            config['train']['epochs'] = args.epochs
            if 'scheduler' in config['train']:
                config['train']['scheduler']['T_max'] = args.epochs
            print(f"  Override epochs: {args.epochs}")
            
        if args.batch_size is not None:
            config['train']['batch_size'] = args.batch_size
            print(f"  Override batch size: {args.batch_size}")
            
        if args.lr is not None:
            config['train']['optimizer']['lr'] = args.lr
            print(f"  Override learning rate: {args.lr}")
            
        if args.output_dir is not None:
            config['output_dir'] = args.output_dir
            print(f"  Override output directory: {args.output_dir}")
            
        if args.name is not None:
            config['experiment'] = args.name
            print(f"  Override experiment name: {args.name}")
        
        # 准确率指导参数覆盖
        if config.get('accuracy_guidance', {}).get('enabled', False):
            if args.accuracy_weight is not None:
                config['accuracy_guidance']['weights']['accuracy_weight'] = args.accuracy_weight
                config['accuracy_guidance']['weights']['gradient_weight'] = 1.0 - args.accuracy_weight
                print(f"  Override accuracy weight: {args.accuracy_weight}")
                
            if args.analysis_interval is not None:
                config['accuracy_guidance']['sensitivity_analysis']['analysis_interval'] = args.analysis_interval
                print(f"  Override analysis interval: {args.analysis_interval}")
                
            if args.max_samples is not None:
                config['accuracy_guidance']['sensitivity_analysis']['max_samples'] = args.max_samples
                print(f"  Override max samples: {args.max_samples}")
        
        # 调试模式
        if args.debug:
            config['train']['epochs'] = min(config['train']['epochs'], 2)
            if config.get('accuracy_guidance', {}).get('enabled', False):
                # 减少敏感性分析频率以加快调试
                config['accuracy_guidance']['sensitivity_analysis']['analysis_interval'] = 200
                config['accuracy_guidance']['sensitivity_analysis']['max_samples'] = 20
            print(f"  Debug mode enabled - reduced epochs to {config['train']['epochs']}")
        
        # 验证配置
        if not config_manager.validate_config(config):
            print("❌ Configuration validation failed")
            return 1
        
        # 干运行模式
        if args.dry_run:
            print("\n✅ Dry run completed - configuration is valid")
            print("\n📊 Configuration summary:")
            print(f"  Task: {config.get('dataset', {}).get('name', 'unknown')}")
            print(f"  Epochs: {config['train']['epochs']}")
            print(f"  Batch size: {config['train']['batch_size']}")
            print(f"  Learning rate: {config['train']['optimizer']['lr']}")
            if config.get('accuracy_guidance', {}).get('enabled', False):
                accuracy_config = config['accuracy_guidance']
                print(f"  Accuracy guidance: {accuracy_mode}")
                print(f"  Accuracy weight: {accuracy_config['weights']['accuracy_weight']}")
                print(f"  Analysis interval: {accuracy_config['sensitivity_analysis']['analysis_interval']}")
            else:
                print(f"  Accuracy guidance: disabled")
            return 0
        
        # 开始训练
        print(f"\n🚀 Starting experiment")
        print("=" * 60)
        run_training(config, device)
        
        print("\n✅ Training completed successfully!")
        
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
        return 1
    except Exception as e:
        print(f"\n💥 Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())

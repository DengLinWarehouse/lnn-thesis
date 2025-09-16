#!/usr/bin/env python3
"""
准确率指导的生命神经网络训练示例

这个示例展示了如何使用统一的CIFAR-100训练器启用准确率敏感性分析功能，
包括完整的训练流程、配置管理和结果分析。

重要说明：
- 现在使用统一的 life_NN.trainers.cifar100 训练器
- 准确率指导功能通过 accuracy_guidance.enabled 配置开关控制
- 不再需要单独的 AccuracyGuidedCIFAR100Trainer

使用方法:
    python examples/accuracy_guided_training_example.py
    
或者使用自定义配置:
    python examples/accuracy_guided_training_example.py --config path/to/config.yaml
"""

import sys
import os
import argparse
import yaml
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import torch
import torch.nn as nn
from life_NN.trainers.cifar100 import train as cifar100_train
from life_NN.utils.accuracy_guidance_logger import AccuracyGuidanceLogger


def load_config(config_path: str) -> dict:
    """加载配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config


def create_default_config() -> dict:
    """创建默认配置"""
    return {
        # 数据集配置
        "data": {
            "dataset": "cifar100",
            "batch_size": 128,
            "num_workers": 4,
            "pin_memory": True,
            "data_augmentation": True,
            "normalize": True
        },
        
        # 模型配置
        "model": {
            "backbone": "cnn_small",
            "head": {
                "layers": [512, 512, 256, 128, 100]
            }
        },
        
        # 基础LNN配置
        "lnn": {
            "life_decay": 0.001,
            "death_threshold": 0.1,
            "kill_fraction_max": 0.1,
            "ema_alpha": 0.9,
            "ema_input_alpha": 0.95
        },
        
        # 准确率指导配置
        "accuracy_guidance": {
            "accuracy_weight": 0.4,
            "gradient_weight": 0.6,
            "sensitivity_ema_alpha": 0.8,
            "sensitivity_analysis_interval": 200,
            "max_sensitivity_samples": 100,
            "enable_batch_sensitivity": True,
            "adaptive_weights": True,
            "min_accuracy_weight": 0.2,
            "max_accuracy_weight": 0.7,
            "guidance_interval": 50,
            "full_analysis_interval": 1000,
            "enable_adaptive_guidance": True,
            
            "sequential": {
                "enable_parallel_analysis": True,
                "max_analysis_workers": 2,
                "analysis_timeout": 60.0,
                "adaptive_analysis_interval": True,
                "min_analysis_interval": 100,
                "max_analysis_interval": 500
            },
            
            "analyzer": {
                "default_max_samples": 100,
                "max_analysis_time": 300.0,
                "enable_smart_sampling": True,
                "save_detailed_reports": True,
                "report_save_dir": "./accuracy_analysis_reports",
                "enable_multi_objective_analysis": True,
                "efficiency_weight": 0.3,
                "generalization_weight": 0.2
            }
        },
        
        # 优化器配置
        "optimizer": {
            "type": "adamw",
            "lr": 0.001,
            "weight_decay": 0.0001,
            "betas": [0.9, 0.999]
        },
        
        # 学习率调度器配置
        "scheduler": {
            "type": "cosine",
            "T_max": 50  # 减少epoch数用于演示
        },
        
        # 训练配置
        "training": {
            "epochs": 50,  # 减少epoch数用于演示
            "log_interval": 50,
            "val_interval": 500,
            "surgery_interval": 1000,
            "save_path": "./checkpoints/accuracy_guided_example_best.pth"
        },
        
        # 监控和日志配置
        "monitoring": {
            "enable_tensorboard": True,
            "tensorboard_log_dir": "./logs/accuracy_guided_example",
            "track_metrics": [
                "train_loss",
                "train_accuracy", 
                "val_accuracy",
                "alive_neuron_ratio",
                "sensitivity_analysis_time",
                "surgery_time"
            ],
            "track_network_structure": True,
            "structure_log_interval": 1000,
            "track_accuracy_guidance": [
                "accuracy_weight",
                "gradient_weight", 
                "sensitivity_stats",
                "analysis_recommendations"
            ]
        },
        
        # 实验配置
        "experiment": {
            "name": "accuracy_guided_example",
            "description": "Example of accuracy-guided neural evolution",
            "tags": ["accuracy_guidance", "lnn", "cifar100", "example"],
            "seed": 42,
            "device": "auto",
            "mixed_precision": False,
            "debug_mode": False,
            "profile_training": False
        }
    }


def run_basic_example():
    """运行基础示例"""
    print("🚀 Running Basic Accuracy-Guided Training Example")
    print("=" * 60)
    
    # 创建配置
    config = create_default_config()
    
    # 设置随机种子
    torch.manual_seed(config["experiment"]["seed"])
    
    # 创建日志记录器
    logger = AccuracyGuidanceLogger(
        log_dir="./logs/accuracy_guided_example",
        experiment_name="basic_example",
        enable_tensorboard=True,
        enable_file_logging=True
    )
    
    try:
        # 运行训练
        print("Starting training...")
        results = cifar100_train(config)
        
        if results["success"]:
            print("\n✅ Training completed successfully!")
            print(f"Best validation accuracy: {results['results']['best_val_accuracy']:.4f}")
            
            # 显示训练摘要
            summary = results["summary"]
            print("\n📊 Training Summary:")
            print(f"  Total steps: {summary['training_progress']['global_step']}")
            print(f"  Best val accuracy: {summary['training_progress']['best_val_accuracy']:.4f}")
            
            if 'network_stats' in summary and 'network_stats' in summary['network_stats']:
                ns = summary['network_stats']['network_stats']
                print(f"  Final alive ratio: {ns.get('alive_ratio', 0):.3f}")
                print(f"  Total sensitivity analyses: {summary['performance_stats']['total_sensitivity_analyses']}")
            
            # 显示最终分析结果
            final_analysis = results['results']['final_analysis']
            print(f"\n🔍 Final Analysis:")
            print(f"  Baseline accuracy: {final_analysis.baseline_accuracy:.4f}")
            print(f"  Analysis time: {final_analysis.total_analysis_time:.2f}s")
            print(f"  Recommendations: {len(final_analysis.recommendations)}")
            
            for i, rec in enumerate(final_analysis.recommendations[:3]):
                print(f"    {i+1}. {rec}")
        
        else:
            print(f"\n❌ Training failed: {results['error']}")
            
    except Exception as e:
        print(f"\n💥 Error during training: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        logger.close()


def run_advanced_example():
    """运行高级示例，展示更多功能"""
    print("🚀 Running Advanced Accuracy-Guided Training Example")
    print("=" * 60)
    
    # 创建高级配置
    config = create_default_config()
    
    # 修改配置以展示更多功能
    config["accuracy_guidance"]["adaptive_weights"] = True
    config["accuracy_guidance"]["enable_batch_sensitivity"] = True
    config["accuracy_guidance"]["analyzer"]["enable_multi_objective_analysis"] = True
    config["training"]["epochs"] = 30  # 更少的epoch用于演示
    
    # 注意：现在使用统一的CIFAR-100训练器，准确率指导功能通过配置控制
    # 确保配置中启用了准确率指导功能
    config.setdefault('accuracy_guidance', {})['enabled'] = True
    
    # 创建专用日志记录器
    logger = AccuracyGuidanceLogger(
        log_dir="./logs/accuracy_guided_advanced",
        experiment_name="advanced_example",
        enable_tensorboard=True,
        enable_real_time_monitoring=True,
        alert_thresholds={
            'alive_ratio_min': 0.3,
            'sensitivity_analysis_time_max': 120.0,
            'accuracy_drop_max': 0.1,
        }
    )
    
    try:
        print("Starting advanced training with detailed monitoring...")
        
        # 手动训练循环以展示更多控制
        for epoch in range(config["training"]["epochs"]):
            print(f"\n📈 Epoch {epoch+1}/{config['training']['epochs']}")
            
            # 训练一个epoch
            trainer.model.train()
            epoch_losses = []
            epoch_accuracies = []
            
            for batch_idx, (inputs, targets) in enumerate(trainer.train_loader):
                inputs, targets = inputs.to(trainer.device), targets.to(trainer.device)
                
                # 前向传播
                trainer.optimizer.zero_grad()
                outputs = trainer.model(inputs)
                loss = nn.functional.cross_entropy(outputs, targets)
                
                # 反向传播
                loss.backward()
                trainer.optimizer.step()
                
                # 计算准确率
                _, predicted = torch.max(outputs, 1)
                accuracy = (predicted == targets).float().mean().item()
                
                epoch_losses.append(loss.item())
                epoch_accuracies.append(accuracy)
                
                # 记录到日志
                if trainer.global_step % trainer.log_interval == 0:
                    logger.log_training_step(
                        step=trainer.global_step,
                        train_loss=loss.item(),
                        train_accuracy=accuracy,
                        model=trainer.model
                    )
                
                # 准确率指导更新
                if trainer.global_step % trainer.accuracy_guidance_interval == 0:
                    trainer._update_life_with_accuracy(accuracy, epoch / config["training"]["epochs"])
                
                # 敏感性分析
                if trainer.global_step % trainer.sensitivity_analysis_interval == 0:
                    print(f"  🔍 Running sensitivity analysis at step {trainer.global_step}...")
                    trainer._run_sensitivity_analysis(accuracy)
                
                # 结构手术
                if trainer.global_step % trainer.surgery_interval == 0:
                    print(f"  ⚡ Performing surgery at step {trainer.global_step}...")
                    trainer._perform_surgery()
                
                trainer.global_step += 1
                
                # 限制批次数量用于演示
                if batch_idx >= 50:  # 只训练50个批次
                    break
            
            # 验证
            val_stats = trainer._validate()
            
            # 记录epoch结果
            avg_loss = sum(epoch_losses) / len(epoch_losses)
            avg_accuracy = sum(epoch_accuracies) / len(epoch_accuracies)
            
            logger.log_training_step(
                step=trainer.global_step,
                train_loss=avg_loss,
                train_accuracy=avg_accuracy,
                model=trainer.model,
                val_accuracy=val_stats['accuracy']
            )
            
            print(f"  Train Loss: {avg_loss:.4f}, Train Acc: {avg_accuracy:.4f}")
            print(f"  Val Acc: {val_stats['accuracy']:.4f}")
            
            # 学习率调度
            trainer.scheduler.step()
        
        # 最终分析
        print("\n🔍 Running final comprehensive analysis...")
        final_analysis = trainer.sensitivity_analyzer.analyze_network_sensitivity(
            trainer.val_loader, trainer.global_step, save_report=True
        )
        
        logger.log_sensitivity_analysis(
            step=trainer.global_step,
            analysis_result=asdict(final_analysis),
            analysis_time=final_analysis.total_analysis_time
        )
        
        # 获取训练摘要
        training_summary = trainer.get_training_summary()
        logger_summary = logger.get_training_summary()
        
        print("\n✅ Advanced training completed!")
        print(f"📊 Final Results:")
        print(f"  Best validation accuracy: {trainer.best_val_accuracy:.4f}")
        print(f"  Total training steps: {trainer.global_step}")
        print(f"  Total alerts: {logger_summary['monitoring_summary']['total_alerts']}")
        
        # 导出结果
        print("\n💾 Exporting results...")
        logger.export_metrics("./results/advanced_example_metrics.json", format='json')
        trainer.sensitivity_analyzer.export_sensitivity_data("./results/advanced_example_sensitivity.json")
        
        print("Results exported to ./results/")
        
    except Exception as e:
        print(f"\n💥 Error during advanced training: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        logger.close()


def run_comparison_example():
    """运行对比示例，比较传统LNN和准确率指导LNN"""
    print("🚀 Running Comparison Example: Traditional LNN vs Accuracy-Guided LNN")
    print("=" * 70)
    
    # 基础配置
    base_config = create_default_config()
    base_config["training"]["epochs"] = 20  # 减少epoch用于演示
    
    results = {}
    
    # 1. 传统LNN训练
    print("\n1️⃣ Training Traditional LNN...")
    traditional_config = base_config.copy()
    traditional_config["experiment"]["name"] = "traditional_lnn"
    # 禁用准确率指导
    traditional_config["accuracy_guidance"]["accuracy_weight"] = 0.0
    traditional_config["accuracy_guidance"]["gradient_weight"] = 1.0
    traditional_config["accuracy_guidance"]["adaptive_weights"] = False
    
    try:
        traditional_results = cifar100_train(traditional_config)
        results["traditional"] = traditional_results
        print(f"Traditional LNN - Best Val Acc: {traditional_results['results']['best_val_accuracy']:.4f}")
    except Exception as e:
        print(f"Traditional LNN training failed: {e}")
        results["traditional"] = {"success": False, "error": str(e)}
    
    # 2. 准确率指导LNN训练
    print("\n2️⃣ Training Accuracy-Guided LNN...")
    guided_config = base_config.copy()
    guided_config["experiment"]["name"] = "accuracy_guided_lnn"
    # 启用准确率指导
    guided_config["accuracy_guidance"]["accuracy_weight"] = 0.4
    guided_config["accuracy_guidance"]["gradient_weight"] = 0.6
    guided_config["accuracy_guidance"]["adaptive_weights"] = True
    
    try:
        guided_results = cifar100_train(guided_config)
        results["guided"] = guided_results
        print(f"Accuracy-Guided LNN - Best Val Acc: {guided_results['results']['best_val_accuracy']:.4f}")
    except Exception as e:
        print(f"Accuracy-Guided LNN training failed: {e}")
        results["guided"] = {"success": False, "error": str(e)}
    
    # 3. 结果对比
    print("\n📊 Comparison Results:")
    print("=" * 50)
    
    if results["traditional"]["success"] and results["guided"]["success"]:
        trad_acc = results["traditional"]["results"]["best_val_accuracy"]
        guided_acc = results["guided"]["results"]["best_val_accuracy"]
        improvement = guided_acc - trad_acc
        
        print(f"Traditional LNN:      {trad_acc:.4f}")
        print(f"Accuracy-Guided LNN:  {guided_acc:.4f}")
        print(f"Improvement:          {improvement:+.4f} ({improvement/trad_acc*100:+.2f}%)")
        
        # 网络结构对比
        trad_summary = results["traditional"]["summary"]
        guided_summary = results["guided"]["summary"]
        
        if ('network_stats' in trad_summary and 'network_stats' in guided_summary and
            'network_stats' in trad_summary['network_stats'] and 
            'network_stats' in guided_summary['network_stats']):
            
            trad_alive = trad_summary['network_stats']['network_stats'].get('alive_ratio', 0)
            guided_alive = guided_summary['network_stats']['network_stats'].get('alive_ratio', 0)
            
            print(f"\nNetwork Structure:")
            print(f"Traditional alive ratio:      {trad_alive:.3f}")
            print(f"Accuracy-Guided alive ratio:  {guided_alive:.3f}")
        
        # 分析时间对比
        trad_perf = trad_summary.get('performance_stats', {})
        guided_perf = guided_summary.get('performance_stats', {})
        
        print(f"\nAnalysis Performance:")
        print(f"Traditional analyses:         {trad_perf.get('total_sensitivity_analyses', 0)}")
        print(f"Accuracy-Guided analyses:     {guided_perf.get('total_sensitivity_analyses', 0)}")
        
        if improvement > 0:
            print(f"\n🎉 Accuracy-Guided LNN shows improvement!")
        else:
            print(f"\n🤔 Traditional LNN performed better in this run")
    
    else:
        print("❌ Could not complete comparison due to training failures")
        if not results["traditional"]["success"]:
            print(f"Traditional LNN error: {results['traditional']['error']}")
        if not results["guided"]["success"]:
            print(f"Accuracy-Guided LNN error: {results['guided']['error']}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="Accuracy-Guided LNN Training Examples")
    parser.add_argument("--config", type=str, help="Path to config file")
    parser.add_argument("--example", type=str, choices=["basic", "advanced", "comparison"], 
                       default="basic", help="Which example to run")
    parser.add_argument("--device", type=str, default="auto", help="Device to use")
    
    args = parser.parse_args()
    
    # 设置设备
    if args.device != "auto":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.device
    
    # 创建必要的目录
    Path("./logs").mkdir(exist_ok=True)
    Path("./checkpoints").mkdir(exist_ok=True)
    Path("./results").mkdir(exist_ok=True)
    Path("./accuracy_analysis_reports").mkdir(exist_ok=True)
    
    print("🧠 Accuracy-Guided Life Neural Network Examples")
    print("=" * 60)
    print(f"PyTorch version: {torch.__version__}")
    print(f"Device: {torch.cuda.get_device_name() if torch.cuda.is_available() else 'CPU'}")
    print(f"Example: {args.example}")
    
    try:
        if args.example == "basic":
            run_basic_example()
        elif args.example == "advanced":
            run_advanced_example()
        elif args.example == "comparison":
            run_comparison_example()
        
        print("\n🎉 Example completed successfully!")
        print("Check the following directories for results:")
        print("  - ./logs/ - Training logs and TensorBoard data")
        print("  - ./checkpoints/ - Saved models")
        print("  - ./results/ - Exported metrics and analysis")
        print("  - ./accuracy_analysis_reports/ - Detailed sensitivity analysis reports")
        
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")
    except Exception as e:
        print(f"\n💥 Unexpected error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 导入必要的模块
    from dataclasses import asdict
    main()

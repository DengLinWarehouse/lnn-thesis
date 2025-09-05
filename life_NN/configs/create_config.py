#!/usr/bin/env python3
"""
准确率指导LNN配置生成工具

这个工具帮助新手快速生成适合的配置文件，通过简单的选择就能创建完整的配置。
"""

import yaml
from pathlib import Path
from typing import Dict, Any

def create_config_preset(preset_type: str = "balanced") -> Dict[str, Any]:
    """
    创建预设配置
    
    Args:
        preset_type: 预设类型 ("conservative", "balanced", "aggressive", "beginner")
    """
    
    # 基础配置模板
    base_config = {
        "dataset": {
            "name": "cifar100",
            "path": "./dataset/CIFAR-100",
            "num_classes": 100
        },
        "data": {
            "batch_size": 128,
            "num_workers": 4
        },
        "model": {
            "backbone": "cnn_small",
            "head": {
                "layers": [512, 256, 100]
            }
        },
        "lnn": {
            "life_init": 1.0,
            "life_decay": 1.0e-4,
            "death_threshold": 2.0,
            "kill_fraction_max": 0.01,
            "regrow": {
                "enabled": True,
                "per_layer_fraction": 0.04,
                "min_new": 1,
                "max_new_total": 128,
                "strategy": "targeted",
                "birth_life": 3.0
            },
            "ema_alpha": 0.9,
            "ema_input_alpha": 0.95,
            "layer_dynamics": {
                "enabled": True,
                "safety_mode": "balanced",
                "enable_safety": True,
                "layer_change_interval": 1000
            }
        },
        "training": {
            "epochs": 50,
            "log_interval": 50,
            "val_interval": 500,
            "surgery_interval": 1000
        },
        "optimizer": {
            "type": "adamw",
            "lr": 0.001,
            "weight_decay": 0.0001
        },
        "scheduler": {
            "type": "cosine",
            "T_max": 50
        },
        "monitoring": {
            "enable_tensorboard": True,
            "save_checkpoints": True
        }
    }
    
    # 不同预设的准确率指导配置
    presets = {
        "beginner": {
            "enabled": True,
            "accuracy_weight": 0.3,
            "gradient_weight": 0.7,
            "sensitivity_analysis": {
                "enabled": True,
                "analysis_interval": 1000,  # 较长间隔，减少计算开销
                "max_samples": 50,          # 较少样本，提高速度
                "enable_batch_analysis": True,
                "enable_smart_sampling": True
            },
            "adaptive_weights": {
                "enabled": True,
                "min_accuracy_weight": 0.2,
                "max_accuracy_weight": 0.5
            },
            "training_integration": {
                "guidance_interval": 100,
                "full_analysis_interval": 2000,
                "enable_adaptive_guidance": True
            }
        },
        
        "conservative": {
            "enabled": True,
            "accuracy_weight": 0.3,
            "gradient_weight": 0.7,
            "sensitivity_analysis": {
                "enabled": True,
                "analysis_interval": 500,
                "max_samples": 100,
                "enable_batch_analysis": True,
                "enable_smart_sampling": True
            },
            "adaptive_weights": {
                "enabled": True,
                "min_accuracy_weight": 0.2,
                "max_accuracy_weight": 0.5
            },
            "training_integration": {
                "guidance_interval": 100,
                "full_analysis_interval": 1500,
                "enable_adaptive_guidance": True
            }
        },
        
        "balanced": {
            "enabled": True,
            "accuracy_weight": 0.4,
            "gradient_weight": 0.6,
            "sensitivity_analysis": {
                "enabled": True,
                "analysis_interval": 200,
                "max_samples": 100,
                "enable_batch_analysis": True,
                "enable_smart_sampling": True
            },
            "adaptive_weights": {
                "enabled": True,
                "min_accuracy_weight": 0.2,
                "max_accuracy_weight": 0.7
            },
            "training_integration": {
                "guidance_interval": 50,
                "full_analysis_interval": 1000,
                "enable_adaptive_guidance": True
            }
        },
        
        "aggressive": {
            "enabled": True,
            "accuracy_weight": 0.6,
            "gradient_weight": 0.4,
            "sensitivity_analysis": {
                "enabled": True,
                "analysis_interval": 100,
                "max_samples": 200,
                "enable_batch_analysis": True,
                "enable_smart_sampling": True
            },
            "adaptive_weights": {
                "enabled": True,
                "min_accuracy_weight": 0.3,
                "max_accuracy_weight": 0.8
            },
            "training_integration": {
                "guidance_interval": 25,
                "full_analysis_interval": 500,
                "enable_adaptive_guidance": True
            }
        }
    }
    
    # 添加准确率指导配置
    base_config["accuracy_guidance"] = presets.get(preset_type, presets["balanced"])
    
    return base_config

def save_config(config: Dict[str, Any], output_path: str):
    """保存配置到文件"""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        # 添加配置头部说明
        f.write(f"# 准确率指导生命神经网络配置\n")
        f.write(f"# 自动生成于: {output_path.name}\n")
        f.write(f"# 使用预设: {config.get('_preset_type', 'balanced')}\n\n")
        
        yaml.dump(config, f, default_flow_style=False, allow_unicode=True, indent=2)
    
    print(f"✅ 配置文件已保存到: {output_path}")

def interactive_config_generator():
    """交互式配置生成器"""
    print("🎯 准确率指导LNN配置生成器")
    print("=" * 50)
    
    print("\n请选择配置预设类型:")
    print("1. 新手模式 (beginner) - 简单设置，较少计算开销")
    print("2. 保守模式 (conservative) - 稳定训练，较慢进化")
    print("3. 平衡模式 (balanced) - 推荐设置，性能与稳定性兼顾")
    print("4. 激进模式 (aggressive) - 快速进化，需要更多计算资源")
    
    choice = input("\n请输入选择 (1-4, 默认为3): ").strip()
    
    preset_map = {
        "1": "beginner",
        "2": "conservative", 
        "3": "balanced",
        "4": "aggressive"
    }
    
    preset_type = preset_map.get(choice, "balanced")
    
    print(f"\n✨ 选择了: {preset_type.title()} 模式")
    
    # 询问训练轮数
    epochs = input("\n训练轮数 (默认50): ").strip()
    try:
        epochs = int(epochs) if epochs else 50
    except ValueError:
        epochs = 50
    
    # 询问是否启用TensorBoard
    tensorboard = input("\n启用TensorBoard可视化? (y/N): ").strip().lower()
    enable_tensorboard = tensorboard in ['y', 'yes', '是']
    
    # 生成配置
    config = create_config_preset(preset_type)
    config["training"]["epochs"] = epochs
    config["scheduler"]["T_max"] = epochs
    config["monitoring"]["enable_tensorboard"] = enable_tensorboard
    config["_preset_type"] = preset_type
    
    # 保存配置
    output_filename = f"accuracy_guided_cifar100_{preset_type}.yaml"
    output_path = Path(__file__).parent / "tasks" / output_filename
    
    save_config(config, output_path)
    
    # 显示使用说明
    print("\n🚀 使用方法:")
    print(f"   python run_accuracy_guided_experiment.py --config {output_path}")
    
    print("\n📊 配置说明:")
    if preset_type == "beginner":
        print("   - 适合第一次使用，计算开销较小")
        print("   - 敏感性分析间隔较长，减少GPU使用")
        print("   - 准确率权重较低，更注重稳定性")
    elif preset_type == "conservative":
        print("   - 训练过程稳定，进化较慢")
        print("   - 适合重要实验或计算资源有限的情况")
    elif preset_type == "balanced":
        print("   - 推荐设置，性能与稳定性平衡")
        print("   - 适合大多数使用场景")
    elif preset_type == "aggressive":
        print("   - 快速进化，需要更多GPU计算")
        print("   - 适合高性能设备和快速实验")
    
    return output_path

if __name__ == "__main__":
    # 运行交互式配置生成器
    config_path = interactive_config_generator()
    
    print(f"\n🎉 配置生成完成！")
    print(f"📁 配置文件: {config_path}")
    print(f"\n💡 提示: 你也可以直接编辑配置文件来调整设置")

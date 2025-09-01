"""
经典神经网络基线实验的入口脚本

这个脚本是运行经典神经网络基线实验的主入口，用于与生命神经网络进行性能对比。

主要功能：
- 使用与LNN相同的配置文件格式
- 支持相同的训练模式和恢复策略
- 提供公平的性能比较基准
- 支持多种恢复策略（完整恢复、仅加载权重）

使用示例：
    python classic_NN/run_experiment.py --config classic_NN/configs/cifar100.yaml --mode train_from_scratch
"""
from __future__ import annotations

import argparse
from typing import Dict

import os
import sys

# 确保项目根目录在Python路径中，以便导入其他模块
_HERE = os.path.dirname(os.path.abspath(__file__))  # 当前文件所在目录
_ROOT = os.path.dirname(_HERE)                      # 项目根目录
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)  # 将根目录添加到Python路径的最前面

from common.config import load_config, set_global_seed, ensure_dir, validate_config


def main() -> None:
    """
    主函数：解析命令行参数并启动相应的基线训练器
    
    与LNN实验的主函数类似，但增加了更灵活的恢复策略支持。
    """
    # 创建命令行参数解析器
    ap = argparse.ArgumentParser(description="经典神经网络实验运行器")
    # 必需参数：配置文件路径
    ap.add_argument("--config", type=str, required=True, help="YAML配置文件路径")
    # 可选参数：训练模式
    ap.add_argument("--mode", type=str, choices=["train_from_scratch", "resume_training"], 
                    default=None, help="训练模式：train_from_scratch(从头训练) 或 resume_training(恢复训练)")
    # 可选参数：指定恢复的检查点或权重文件路径
    ap.add_argument("--resume_from", type=str, default=None, help="指定要加载的检查点或权重文件路径")
    # 可选参数：恢复策略
    ap.add_argument("--resume_policy", type=str, choices=["resume", "finetune"], default=None, 
                    help="恢复策略：resume(加载优化器/调度器/轮数) 或 finetune(仅加载权重，从第0轮开始)")
    # 解析命令行参数
    args = ap.parse_args()
    # 加载和验证YAML配置文件
    cfg = load_config(args.config)
    validate_config(cfg)  # 检查配置文件的基本格式和必需字段
    # 处理训练模式的优先级：命令行 --mode > YAML train.run_mode > 默认 resume_training
    run_mode_yaml = str(cfg.get("train", {}).get("run_mode", "resume_training"))
    cfg["training_mode"] = args.mode if args.mode else run_mode_yaml
    
    # 如果指定了恢复文件路径，将其写入配置
    if args.resume_from:
        cfg.setdefault("train", {})["resume_from"] = args.resume_from
    # 如果指定了恢复策略，将其写入配置
    if args.resume_policy:
        cfg.setdefault("train", {})["resume_policy"] = args.resume_policy
    # 确保输出目录存在
    ensure_dir(cfg["output_dir"])
    
    # 遍历随机种子列表，为每个种子运行一次实验
    for seed in cfg.get("seed_list", [0]):
        seed_int = int(seed)
        set_global_seed(seed_int)  # 设置全局随机种子
        cfg["current_seed"] = seed_int  # 将当前种子保存到配置中
        # 根据数据集类型调用相应的基线训练器
        task = cfg["dataset"]["name"].lower()
        
        if task == "cifar100":
            # CIFAR-100图像分类任务（经典CNN）
            from classic_NN.trainers.cifar100 import train as train_cifar
            train_cifar(cfg)
            
        elif task == "ptb":
            # Penn Treebank语言模型任务（经典LSTM）
            from classic_NN.trainers.ptb import train as train_ptb
            train_ptb(cfg)
            
        elif task == "creditcardfraud":
            # 信用卡欺诈检测任务（经典MLP）
            from classic_NN.trainers.credit import train as train_credit
            train_credit(cfg, feature_dim=30)
            
        else:
            raise ValueError(f"未知的数据集: {task}")


# 如果直接运行这个脚本，就调用主函数
if __name__ == "__main__":
    main()



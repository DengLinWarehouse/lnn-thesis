#!/usr/bin/env python3
"""
配置文件验证脚本

用于验证CIFAR100等任务配置文件的完整性和正确性，
确保所有必需的参数都存在且配置合理。

使用方法:
    python life_NN/configs/validate_config.py --task cifar100
    python life_NN/configs/validate_config.py --task creditcardfraud
    python life_NN/configs/validate_config.py --all
"""

import argparse
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional


def load_config(config_path: Path) -> Dict[str, Any]:
    """加载YAML配置文件"""
    try:
        with open(config_path, 'r', encoding='utf-8') as f:
            return yaml.safe_load(f)
    except Exception as e:
        print(f"❌ 加载配置文件失败: {config_path}")
        print(f"   错误: {e}")
        return {}


def validate_regrow_config(config: Dict[str, Any], task_name: str) -> List[str]:
    """验证regrow配置的完整性"""
    errors = []
    
    if 'lnn' not in config:
        errors.append("缺少 'lnn' 配置段")
        return errors
    
    lnn = config['lnn']
    if 'regrow' not in lnn:
        errors.append("缺少 'lnn.regrow' 配置段")
        return errors
    
    regrow = lnn['regrow']
    
    # 必需的参数列表
    required_params = [
        'enabled',
        'per_layer_fraction', 
        'min_new',
        'max_new_total',
        'strategy',
        'input_bias_gamma',
        'init_scale',
        'birth_life'
    ]
    
    for param in required_params:
        if param not in regrow:
            errors.append(f"regrow配置缺少必需参数: {param}")
    
    # 验证参数值的合理性
    if 'per_layer_fraction' in regrow:
        value = regrow['per_layer_fraction']
        if not isinstance(value, (int, float)) or value <= 0 or value > 1.0:
            errors.append(f"per_layer_fraction值不合理: {value} (应该在(0, 1.0]范围内)")
    
    if 'min_new' in regrow:
        value = regrow['min_new']
        if not isinstance(value, int) or value < 1:
            errors.append(f"min_new值不合理: {value} (应该是>=1的整数)")
    
    if 'max_new_total' in regrow:
        value = regrow['max_new_total']
        if not isinstance(value, int) or value < 1:
            errors.append(f"max_new_total值不合理: {value} (应该是>=1的整数)")
    
    if 'strategy' in regrow:
        value = regrow['strategy']
        if value not in ['random', 'targeted']:
            errors.append(f"strategy值不合理: {value} (应该是'random'或'targeted')")
    
    return errors


def validate_lnn_config(config: Dict[str, Any], task_name: str) -> List[str]:
    """验证LNN核心配置"""
    errors = []
    
    if 'lnn' not in config:
        errors.append("缺少 'lnn' 配置段")
        return errors
    
    lnn = config['lnn']
    
    # 核心LNN参数
    required_lnn_params = [
        'life_decay',
        'death_threshold', 
        'kill_fraction_max',
        'surgery_interval_steps'
    ]
    
    for param in required_lnn_params:
        if param not in lnn:
            errors.append(f"lnn配置缺少必需参数: {param}")
    
    # 验证参数范围
    if 'life_decay' in lnn:
        value = lnn['life_decay']
        if not isinstance(value, (int, float)) or value <= 0:
            errors.append(f"life_decay值不合理: {value} (应该>0)")
    
    if 'death_threshold' in lnn:
        value = lnn['death_threshold']
        if not isinstance(value, (int, float)) or value <= 0:
            errors.append(f"death_threshold值不合理: {value} (应该>0)")
    
    if 'kill_fraction_max' in lnn:
        value = lnn['kill_fraction_max']
        if not isinstance(value, (int, float)) or value <= 0 or value > 1.0:
            errors.append(f"kill_fraction_max值不合理: {value} (应该在(0, 1.0]范围内)")
    
    if 'surgery_interval_steps' in lnn:
        value = lnn['surgery_interval_steps']
        if not isinstance(value, int) or value < 100:
            errors.append(f"surgery_interval_steps值不合理: {value} (应该>=100)")
    
    return errors


def validate_model_config(config: Dict[str, Any], task_name: str) -> List[str]:
    """验证模型配置"""
    errors = []
    
    if 'model' not in config:
        errors.append("缺少 'model' 配置段")
        return errors
    
    model = config['model']
    
    if 'backbone' not in model:
        errors.append("model配置缺少 'backbone' 参数")
    else:
        backbone = model['backbone']
        valid_backbones = ['cnn_small', 'life_cnn', 'tab_mlp', 'lstm_small']
        if backbone not in valid_backbones:
            errors.append(f"不支持的backbone: {backbone} (支持: {valid_backbones})")
    
    if 'head' not in model:
        errors.append("model配置缺少 'head' 参数")
    
    return errors


def validate_single_config(task_name: str, config_dir: Path) -> bool:
    """验证单个任务配置"""
    config_path = config_dir / "tasks" / f"{task_name}.yaml"
    
    print(f"\n🔍 验证任务配置: {task_name}")
    print(f"   配置文件: {config_path}")
    
    if not config_path.exists():
        print(f"❌ 配置文件不存在: {config_path}")
        return False
    
    config = load_config(config_path)
    if not config:
        return False
    
    all_errors = []
    
    # 验证各个配置段
    all_errors.extend(validate_model_config(config, task_name))
    all_errors.extend(validate_lnn_config(config, task_name))
    all_errors.extend(validate_regrow_config(config, task_name))
    
    if all_errors:
        print(f"❌ 发现 {len(all_errors)} 个配置错误:")
        for i, error in enumerate(all_errors, 1):
            print(f"   {i}. {error}")
        return False
    else:
        print(f"✅ 配置验证通过")
        return True


def main():
    parser = argparse.ArgumentParser(description="验证LNN任务配置文件")
    parser.add_argument("--task", type=str, help="任务名称 (cifar100, creditcardfraud, ptb)")
    parser.add_argument("--all", action="store_true", help="验证所有任务配置")
    parser.add_argument("--config-dir", type=str, default="life_NN/configs", help="配置文件目录")
    
    args = parser.parse_args()
    
    config_dir = Path(args.config_dir)
    if not config_dir.exists():
        print(f"❌ 配置目录不存在: {config_dir}")
        return 1
    
    success_count = 0
    total_count = 0
    
    if args.all:
        # 验证所有任务
        tasks_dir = config_dir / "tasks"
        task_files = list(tasks_dir.glob("*.yaml"))
        
        for task_file in task_files:
            task_name = task_file.stem
            total_count += 1
            if validate_single_config(task_name, config_dir):
                success_count += 1
    
    elif args.task:
        # 验证指定任务
        total_count = 1
        if validate_single_config(args.task, config_dir):
            success_count = 1
    
    else:
        parser.print_help()
        return 1
    
    # 输出总结
    print(f"\n📊 验证总结:")
    print(f"   总计: {total_count} 个配置文件")
    print(f"   成功: {success_count} 个")
    print(f"   失败: {total_count - success_count} 个")
    
    if success_count == total_count:
        print("🎉 所有配置验证通过!")
        return 0
    else:
        print("⚠️ 存在配置错误，请检查并修复")
        return 1


if __name__ == "__main__":
    exit(main())

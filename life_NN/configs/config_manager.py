#!/usr/bin/env python3
"""
LNN配置管理器

这个模块提供统一的配置管理功能，支持：
1. 模块化配置加载和组合
2. 准确率指导配置的动态启用/禁用
3. 预设配置的自动应用
4. 配置验证和兼容性检查
"""

import yaml
import copy
from pathlib import Path
from typing import Dict, Any, Optional, Union

class LNNConfigManager:
    """LNN配置管理器"""
    
    def __init__(self, config_root: Union[str, Path] = None):
        """
        初始化配置管理器
        
        Args:
            config_root: 配置文件根目录，默认为当前脚本所在目录
        """
        if config_root is None:
            config_root = Path(__file__).parent
        self.config_root = Path(config_root)
        self.models_dir = self.config_root / "models"
        self.tasks_dir = self.config_root / "tasks"
        
        # 缓存已加载的配置模块
        self._config_cache = {}
        
    def load_config(self, config_path: Union[str, Path]) -> Dict[str, Any]:
        """
        加载配置文件
        
        Args:
            config_path: 配置文件路径
            
        Returns:
            配置字典
        """
        config_path = Path(config_path)
        
        # 如果是相对路径，尝试相对于项目根目录
        if not config_path.is_absolute():
            # 首先尝试相对于配置根目录
            try_path = self.config_root / config_path
            if try_path.exists():
                config_path = try_path
            else:
                # 尝试相对于项目根目录
                project_root = self.config_root.parent.parent
                try_path = project_root / config_path
                if try_path.exists():
                    config_path = try_path
                else:
                    # 如果都不存在，使用原始路径（让它报错）
                    config_path = Path(config_path)
            
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
            
        return config
    
    def load_accuracy_guidance_presets(self) -> Dict[str, Any]:
        """加载准确率指导预设配置"""
        if 'accuracy_guided' not in self._config_cache:
            accuracy_config_path = self.models_dir / "accuracy_guided.yaml"
            self._config_cache['accuracy_guided'] = self.load_config(accuracy_config_path)
        
        return self._config_cache['accuracy_guided'].get('accuracy_guidance_presets', {})
    
    def apply_accuracy_guidance_mode(self, base_config: Dict[str, Any], 
                                   mode: str = "disabled") -> Dict[str, Any]:
        """
        应用准确率指导模式到基础配置
        
        Args:
            base_config: 基础配置
            mode: 准确率指导模式 (disabled/beginner/balanced/aggressive/conservative/custom)
            
        Returns:
            应用了准确率指导配置的完整配置
        """
        config = copy.deepcopy(base_config)
        
        if mode == "disabled":
            # 确保准确率指导被禁用
            if 'accuracy_guidance' in config:
                config['accuracy_guidance']['enabled'] = False
            return config
        
        if mode == "custom":
            # 使用配置文件中的自定义设置
            if 'accuracy_guidance' not in config:
                print("⚠️  Custom mode selected but no accuracy_guidance config found")
                return config
            return config
        
        # 加载预设配置
        presets = self.load_accuracy_guidance_presets()
        if mode not in presets:
            print(f"⚠️  Unknown accuracy guidance mode: {mode}, using 'balanced'")
            mode = "balanced"
        
        # 应用预设配置
        preset_config = copy.deepcopy(presets[mode])
        config['accuracy_guidance'] = preset_config
        
        # 添加监控和高级配置
        accuracy_config = self._config_cache['accuracy_guided']
        if 'accuracy_guidance_monitoring' in accuracy_config:
            config['accuracy_guidance']['monitoring'] = accuracy_config['accuracy_guidance_monitoring']
        
        if 'accuracy_guidance_advanced' in accuracy_config:
            config['accuracy_guidance']['advanced'] = accuracy_config['accuracy_guidance_advanced']
        
        print(f"✅ Applied accuracy guidance mode: {mode}")
        print(f"✅ Accuracy guidance enabled: {config['accuracy_guidance'].get('enabled', False)}")
        return config
    
    def create_unified_config(self, task_config_path: Union[str, Path],
                            accuracy_guidance_mode: str = "disabled",
                            custom_overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """
        创建统一的配置
        
        Args:
            task_config_path: 任务配置文件路径
            accuracy_guidance_mode: 准确率指导模式
            custom_overrides: 自定义覆盖配置
            
        Returns:
            统一的完整配置
        """
        # 加载基础任务配置
        base_config = self.load_config(task_config_path)
        
        # 检查配置中是否指定了准确率指导模式，优先使用传入的参数
        if accuracy_guidance_mode != "disabled":
            # 如果传入了非disabled的模式，使用传入的参数
            config_mode = accuracy_guidance_mode
        else:
            # 否则使用配置文件中的设置
            config_mode = base_config.get('accuracy_guidance_mode', accuracy_guidance_mode)
        
        # 应用准确率指导配置
        config = self.apply_accuracy_guidance_mode(base_config, config_mode)
        
        # 应用自定义覆盖
        if custom_overrides:
            config = self._deep_merge_config(config, custom_overrides)
        
        # 添加元数据
        config['_meta'] = {
            'base_config': str(task_config_path),
            'accuracy_guidance_mode': config_mode,
            'generated_by': 'LNNConfigManager'
        }
        
        return config
    
    def enable_accuracy_guidance(self, base_config: Dict[str, Any],
                               mode: str = "balanced") -> Dict[str, Any]:
        """
        为现有配置启用准确率指导
        
        Args:
            base_config: 基础配置
            mode: 准确率指导模式
            
        Returns:
            启用了准确率指导的配置
        """
        return self.apply_accuracy_guidance_mode(base_config, mode)
    
    def disable_accuracy_guidance(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """禁用准确率指导"""
        return self.apply_accuracy_guidance_mode(config, "disabled")
    
    def validate_config(self, config: Dict[str, Any]) -> bool:
        """
        验证配置的完整性和合理性
        
        Args:
            config: 配置字典
            
        Returns:
            配置是否有效
        """
        required_sections = ['dataset', 'model', 'train', 'lnn']
        
        for section in required_sections:
            if section not in config:
                print(f"❌ Missing required section: {section}")
                return False
        
        # 验证准确率指导配置
        if config.get('accuracy_guidance', {}).get('enabled', False):
            accuracy_config = config['accuracy_guidance']
            
            # 检查权重配置
            if 'weights' in accuracy_config:
                weights = accuracy_config['weights']
                accuracy_weight = weights.get('accuracy_weight', 0)
                gradient_weight = weights.get('gradient_weight', 0)
                
                if abs(accuracy_weight + gradient_weight - 1.0) > 0.001:
                    print(f"⚠️  Accuracy and gradient weights should sum to 1.0, got {accuracy_weight + gradient_weight}")
                
                if not (0 <= accuracy_weight <= 1):
                    print(f"❌ Accuracy weight should be in [0, 1], got {accuracy_weight}")
                    return False
        
        print("✅ Configuration validation passed")
        return True
    
    def get_available_modes(self) -> Dict[str, str]:
        """获取可用的准确率指导模式及其描述"""
        modes = {
            "disabled": "禁用准确率指导，使用传统LNN",
            "beginner": "新手模式：计算开销小，训练稳定",
            "balanced": "平衡模式：推荐设置，性能与稳定性兼顾",
            "aggressive": "激进模式：快速进化，需要更多计算资源", 
            "conservative": "保守模式：稳定优先，进化较慢",
            "custom": "自定义模式：使用配置文件中的设置"
        }
        return modes
    
    def print_mode_info(self):
        """打印可用模式信息"""
        modes = self.get_available_modes()
        print("🎯 可用的准确率指导模式:")
        for mode, description in modes.items():
            print(f"  {mode:12} - {description}")
    
    def save_config(self, config: Dict[str, Any], output_path: Union[str, Path]):
        """保存配置到文件"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            # 添加配置头部说明
            f.write("# 统一LNN配置文件\n")
            f.write(f"# 生成时间: {output_path.name}\n")
            if '_meta' in config:
                f.write(f"# 基础配置: {config['_meta'].get('base_config', 'unknown')}\n")
                f.write(f"# 准确率指导模式: {config['_meta'].get('accuracy_guidance_mode', 'unknown')}\n")
            f.write("\n")
            
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True, indent=2)
        
        print(f"✅ 统一配置已保存到: {output_path}")
    
    def create_accuracy_guided_config(self, task: str = "cifar100", 
                                    mode: str = "balanced",
                                    output_dir: Optional[str] = None) -> Path:
        """
        快速创建准确率指导配置
        
        Args:
            task: 任务名称 (cifar100/ptb/creditcardfraud)
            mode: 准确率指导模式
            output_dir: 输出目录，默认为 tasks 目录
            
        Returns:
            生成的配置文件路径
        """
        # 构建配置文件路径
        task_config_path = f"tasks/{task}.yaml"
        
        if output_dir is None:
            output_dir = self.tasks_dir
        else:
            output_dir = Path(output_dir)
        
        # 创建统一配置
        config = self.create_unified_config(
            task_config_path=task_config_path,
            accuracy_guidance_mode=mode
        )
        
        # 生成输出文件名
        if mode == "disabled":
            output_filename = f"{task}_standard.yaml"
        else:
            output_filename = f"{task}_accuracy_guided_{mode}.yaml"
        
        output_path = output_dir / output_filename
        
        # 保存配置
        self.save_config(config, output_path)
        
        return output_path
    
    def _deep_merge_config(self, base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
        """深度合并配置"""
        result = copy.deepcopy(base)
        
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge_config(result[key], value)
            else:
                result[key] = value
        
        return result

def create_accuracy_guided_config(task: str = "cifar100", 
                                mode: str = "balanced",
                                output_dir: Optional[str] = None) -> Path:
    """
    快速创建准确率指导配置
    
    Args:
        task: 任务名称 (cifar100/ptb/creditcardfraud)
        mode: 准确率指导模式
        output_dir: 输出目录，默认为 tasks 目录
        
    Returns:
        生成的配置文件路径
    """
    manager = LNNConfigManager()
    
    # 构建配置文件路径
    task_config_path = f"tasks/{task}.yaml"
    
    if output_dir is None:
        output_dir = manager.tasks_dir
    else:
        output_dir = Path(output_dir)
    
    # 创建统一配置
    config = manager.create_unified_config(
        task_config_path=task_config_path,
        accuracy_guidance_mode=mode
    )
    
    # 生成输出文件名
    if mode == "disabled":
        output_filename = f"{task}_standard.yaml"
    else:
        output_filename = f"{task}_accuracy_guided_{mode}.yaml"
    
    output_path = output_dir / output_filename
    
    # 保存配置
    manager.save_config(config, output_path)
    
    return output_path

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="LNN配置管理工具")
    parser.add_argument("--task", default="cifar100", choices=["cifar100", "ptb", "creditcardfraud"],
                       help="任务类型")
    parser.add_argument("--mode", default="balanced", 
                       choices=["disabled", "beginner", "balanced", "aggressive", "conservative"],
                       help="准确率指导模式")
    parser.add_argument("--output", help="输出配置文件路径")
    parser.add_argument("--list-modes", action="store_true", help="列出可用模式")
    
    args = parser.parse_args()
    
    manager = LNNConfigManager()
    
    if args.list_modes:
        manager.print_mode_info()
    else:
        output_path = create_accuracy_guided_config(
            task=args.task,
            mode=args.mode,
            output_dir=args.output
        )
        print(f"\n🚀 使用方法:")
        print(f"   python life_NN/run_experiment.py --config {output_path}")
        
        if args.mode != "disabled":
            print(f"\n🎯 准确率指导模式: {args.mode}")
            print(f"   TensorBoard: tensorboard --logdir {output_path.parent / 'experiments' / args.task / 'logs'}")

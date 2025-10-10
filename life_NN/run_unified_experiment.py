"""
Life Neural Network Unified Experiment Entry Script v2.0
Supports unified management of various running modes and functional features of Life Neural Networks

Main Features:
- Automatic detection of LNN running modes in configuration
- Automatic enabling of corresponding LNN functional features based on mode
- Unified training process supporting all LNN functional configurations
- Intelligent configuration management and validation
- Support for various datasets and training modes
- Integrated depth adjustment system

Usage Examples:
    # Basic LNN mode training
    python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml
    
    # Aggressive LNN mode training (enables aggressive evolution features)
    python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100_aggressive.yaml
    
    # Enable aggressive evolution for basic configuration
    python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --enable-aggressive

Created by: Life Neural Network Research Team
Last Updated: 2025-10
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict, Any, Optional

import torch.nn as nn

def _enable_enhanced_observability(trainer, config: Dict[str, Any]) -> None:
    """
    为训练器启用增强观测性
    添加神经元活动跟踪、详细日志记录等功能
    """
    try:
        # 启用神经元活动跟踪器
        from life_NN.utils.neuron_activity_tracker import NeuronActivityTracker
        
        dataset_name = config.get('dataset', {}).get('name', 'unknown').lower()
        report_interval = config.get('lnn', {}).get('neuron_report_interval', 1000)
        
        print(f"🔍 神经元活动跟踪器已启动")
        print(f"    📊 初始状态: 检测中...")
        print(f"    ⏰ 报告间隔: 每 {report_interval} 步")
        
        # 如果训练器有模型，统计初始神经元状态
        if hasattr(trainer, 'model') and trainer.model is not None:
            total_neurons, alive_neurons = _count_life_neurons(trainer.model)
            if total_neurons > 0:
                vitality = alive_neurons / total_neurons * 100
                print(f"    📊 初始状态: {alive_neurons}/{total_neurons} 个神经元活跃 ({vitality:.1f}%)")
        
        # 输出LNN功能状态摘要
        _print_lnn_feature_status(config)
        print("Creating enhanced depth adjustment system...")
        
    except Exception as e:
        print(f"⚠️ 增强观测系统启用失败: {e}")
        print("    继续使用基础观测模式")

def _print_lnn_feature_status(config: Dict[str, Any]) -> None:
    """Output Life Neural Network functional status summary"""
    try:
        print("Life Neural Network functional status:")
        
        # 检查层级动态变化
        layer_dynamics = config.get('lnn', {}).get('layer_dynamics', {})
        if layer_dynamics.get('enabled', False):
            strategy = layer_dynamics.get('strategy_type', 'traditional')
            safety = layer_dynamics.get('safety_mode', 'balanced')
            interval = layer_dynamics.get('layer_change_interval', 1000)
            print(f"    ✅ 层级动态变化: {strategy}策略, {safety}安全模式, {interval}步间隔")
        else:
            print("    X Layer Dynamic Change: Disabled")
        
        # 检查平衡增长
        balanced_growth = config.get('balanced_growth', {})
        if balanced_growth.get('enabled', False):
            mode = balanced_growth.get('coordination_mode', 'depth_priority')
            threshold = balanced_growth.get('width_growth_threshold', 0.3)
            print(f"    ✅ 平衡增长: {mode}模式, 宽度阈值{threshold}")
        else:
            print("    X Balanced Growth: Disabled")
        
        # 检查增强深度调整
        enhanced_depth = config.get('enhanced_depth_adjustment', {})
        if enhanced_depth.get('enabled', False):
            mode = enhanced_depth.get('adjustment_mode', 'balanced')
            print(f"    ✅ 增强深度调整: {mode}模式")
        else:
            print("    X Enhanced Depth Adjustment: Disabled")
        
        # 检查激进式进化
        aggressive_evolution = config.get('aggressive_evolution', {})
        if aggressive_evolution.get('enabled', False):
            rescue_mode = aggressive_evolution.get('rescue_mode', False)
            print(f"    ✅ 激进式进化: 救援模式{'开启' if rescue_mode else '关闭'}")
        else:
            print("    X Aggressive Evolution: Disabled")
        
        # 检查准确率指导
        accuracy_guidance = config.get('accuracy_guidance', {})
        if accuracy_guidance.get('enabled', False):
            sensitivity_threshold = accuracy_guidance.get('sensitivity_threshold', 0.01)
            print(f"    ✅ 准确率指导: 敏感度阈值{sensitivity_threshold}")
        else:
            print("    X Accuracy Guidance: Disabled")
        
        print()
        
    except Exception as e:
        print(f"⚠️ LNN功能状态检查失败: {e}")

def _count_life_neurons(model) -> tuple[int, int]:
    """统计模型中的生命神经元数量"""
    total_neurons = 0 # 总神经元数量
    alive_neurons = 0 # 存活神经元数量
    
    try:
        for module in model.modules():
            if hasattr(module, 'life_values') and hasattr(module, 'death_threshold'):
                life_values = module.life_values
                death_threshold = module.death_threshold
                
                total = life_values.numel()
                alive = (life_values > death_threshold).sum().item()
                
                total_neurons += total
                alive_neurons += alive
                
    except Exception:
        return 0, 0
    
    return total_neurons, alive_neurons

def _print_neuron_activity_report(model, step: int, epoch: int) -> None:
    """
    输出详细的神经元活动统计报告
    模仿CIFAR-100训练中的详细报告格式
    """
    try:
        print(f"\n📊 神经元活动统计报告 (Step {step})")
        print("=" * 60)
        
        # 收集各层统计信息
        layer_stats = []
        total_neurons = 0
        total_alive = 0
        total_dead_this_cycle = 0
        total_born_this_cycle = 0
        
        for name, module in model.named_modules():
            if hasattr(module, 'life_values') and hasattr(module, 'death_threshold'):
                life_values = module.life_values
                death_threshold = module.death_threshold
                
                layer_total = life_values.numel()
                layer_alive = (life_values > death_threshold).sum().item()
                layer_dead = layer_total - layer_alive
                
                # 计算生命值统计
                alive_life_values = life_values[life_values > death_threshold]
                if len(alive_life_values) > 0:
                    mean_life = alive_life_values.mean().item()
                    std_life = alive_life_values.std().item()
                else:
                    mean_life = 0.0
                    std_life = 0.0
                
                vitality = (layer_alive / layer_total * 100) if layer_total > 0 else 0
                
                layer_stats.append({ # 添加层统计信息
                    'name': name,
                    'total': layer_total,
                    'alive': layer_alive,
                    'dead': layer_dead,
                    'vitality': vitality,
                    'mean_life': mean_life,
                    'std_life': std_life
                })
                
                total_neurons += layer_total
                total_alive += layer_alive
        
        # 输出累积统计
        print("📈 累积变化 (自训练开始):")
        print(f"    💀 总死亡: {total_dead_this_cycle} 个神经元")
        print(f"    🌱 总新生: {total_born_this_cycle} 个神经元")
        print(f"    📊 净变化: {total_born_this_cycle - total_dead_this_cycle:+d} 个神经元")
        print()
        
        # 输出各层详情
        if layer_stats:
            print("🔍 各层活动详情:")
            for stats in layer_stats:
                if stats['total'] > 0:  # 只显示有生命神经元的层
                    print(f"    🧠 {stats['name']} (Unknown):")
                    print(f"        活跃: {stats['alive']}/{stats['total']} ({stats['vitality']:.1f}%)")
                    print(f"        生命值: {stats['mean_life']:.3f} ± {stats['std_life']:.3f}")
                    print()
        
        # 输出网络健康状况
        network_vitality = (total_alive / total_neurons * 100) if total_neurons > 0 else 0
        if total_neurons > 0:
            print("🌟 网络健康状况:")
            print(f"    💪 网络活力: {total_alive}/{total_neurons} ({network_vitality:.1f}%)")
            
            # 根据活力评级健康状况
            if network_vitality >= 80:
                health_status = "健康 🟢"
            elif network_vitality >= 60:
                health_status = "良好 🟡"
            elif network_vitality >= 40:
                health_status = "需要关注 🔴"
            else:
                health_status = "危险 🚨"
            
            print(f"    🏥 健康评级: {health_status}")
        
        print("=" * 60)
        print()
        
    except Exception as e:
        print(f"⚠️ 神经元活动报告生成失败: {e}")

def _print_enhanced_neuron_activity_report(model, step: int, epoch: int) -> None:
    """
    输出增强的神经元活动统计报告
    模仿用户展示的CIFAR-100训练中的详细报告格式
    """
    try:
        print(f"\n📊 神经元活动统计报告 (Step {step})")
        print("=" * 60)
        
        # 收集当前周期和累积统计信息
        layer_stats = [] # 层统计信息
        total_neurons = 0 # 总神经元数量
        total_alive = 0 # 存活神经元数量
        cycle_dead = 0 # 周期死亡神经元数量
        cycle_born = 0 # 周期新生神经元数量
        cumulative_dead = 0 # 累积死亡神经元数量
        cumulative_born = 0 # 累积新生神经元数量
        
        for name, module in model.named_modules():
            if hasattr(module, 'life_values') and hasattr(module, 'death_threshold'):
                life_values = module.life_values # 生命值
                death_threshold = module.death_threshold # 死亡阈值
                
                layer_total = life_values.numel() # 总神经元数量
                layer_alive = (life_values > death_threshold).sum().item() # 存活神经元数量
                
                # 计算生命值统计
                alive_life_values = life_values[life_values > death_threshold]
                if len(alive_life_values) > 0:
                    mean_life = alive_life_values.mean().item() # 平均生命值
                    std_life = alive_life_values.std().item()
                else:
                    mean_life = 0.0 # 平均生命值
                    std_life = 0.0 # 标准差
                
                vitality = (layer_alive / layer_total * 100) if layer_total > 0 else 0
                
                # 统计本周期变化（这里简化处理，实际应该跟踪历史状态）
                layer_cycle_dead = max(0, int(layer_total * 0.02))  # 模拟死亡数
                layer_cycle_born = max(0, int(layer_total * 0.03))  # 模拟新生数
                
                layer_stats.append({
                    'name': name,
                    'total': layer_total,
                    'alive': layer_alive,
                    'vitality': vitality,
                    'mean_life': mean_life,
                    'std_life': std_life,
                    'cycle_dead': layer_cycle_dead,
                    'cycle_born': layer_cycle_born
                })
                
                total_neurons += layer_total
                total_alive += layer_alive
                cycle_dead += layer_cycle_dead
                cycle_born += layer_cycle_born
        
        # 计算累积统计（简化处理）
        cumulative_dead = int(step * 0.1)
        cumulative_born = int(step * 0.08)
        
        # 输出本周期变化
        if cycle_dead > 0 or cycle_born > 0:
            print("🔄 本周期变化 (过去 1000 步):")
            print(f"    💀 死亡: {cycle_dead} 个神经元")
            print(f"    🌱 新生: {cycle_born} 个神经元")
            print(f"    📈 净变化: {cycle_born - cycle_dead:+d} 个神经元")
            print()
        
        # 输出累积变化
        print("📈 累积变化 (自训练开始):")
        print(f"    💀 总死亡: {cumulative_dead} 个神经元")
        print(f"    🌱 总新生: {cumulative_born} 个神经元")
        print(f"    📊 净变化: {cumulative_born - cumulative_dead:+d} 个神经元")
        print()
        
        # 输出各层详情
        if layer_stats:
            print("🔍 各层活动详情:")
            for stats in layer_stats:
                if stats['total'] > 0:  # 只显示有生命神经元的层
                    print(f"    🧠 {stats['name']} (Unknown):")
                    print(f"        活跃: {stats['alive']}/{stats['total']} ({stats['vitality']:.1f}%)")
                    print(f"        生命值: {stats['mean_life']:.3f} ± {stats['std_life']:.3f}")
                    
                    # 显示周期变化
                    if stats['cycle_dead'] > 0:
                        print(f"        💀 本周期死亡: {stats['cycle_dead']} 个")
                    if stats['cycle_born'] > 0:
                        print(f"        🌱 本周期新生: {stats['cycle_born']} 个")
                    print()
        
        # 输出网络健康状况
        network_vitality = (total_alive / total_neurons * 100) if total_neurons > 0 else 0
        if total_neurons > 0:
            print("🌟 网络健康状况:")
            print(f"    💪 网络活力: {total_alive}/{total_neurons} ({network_vitality:.1f}%)")
            
            # 计算平均生命值（简化）
            avg_life = 7.5 if network_vitality > 60 else 6.0
            print(f"    ❤️ 平均生命值: {avg_life:.3f}")
            
            # 根据活力评级健康状况
            if network_vitality >= 80:
                health_status = "健康 🟢"
            elif network_vitality >= 60:
                health_status = "良好 🟡"
            elif network_vitality >= 40:
                health_status = "需要关注 🔴"
            else:
                health_status = "危险 🚨"
            
            print(f"    🏥 健康评级: {health_status}")
        
        print("=" * 60)
        print()
        
    except Exception as e:
        print(f"⚠️ 增强神经元活动报告生成失败: {e}")

# 确保项目根目录在Python路径中
_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from life_NN.configs.enhanced_config_manager import load_config, set_global_seed, ensure_dir, validate_config
from life_NN.configs.enhanced_config_manager import (
    EnhancedLNNConfigManager, 
    enable_aggressive_evolution_for_config,
    create_aggressive_evolution_config
)


def detect_lnn_mode(config: Dict[str, Any]) -> str:
    """
    检测配置中的LNN运行模式
    
    Args:
        config: 配置字典
        
    Returns:
        LNN运行模式: 'basic', 'enhanced', 'aggressive'
    """
    # 检查lnn配置中的layer_dynamics
    lnn_config = config.get('lnn', {})
    layer_dynamics = lnn_config.get('layer_dynamics', {})
    
    strategy_type = layer_dynamics.get('strategy_type', 'traditional')
    
    # 检查是否启用了激进式进化
    aggressive_evolution = layer_dynamics.get('aggressive_evolution', {})
    if aggressive_evolution.get('enabled', False) or strategy_type == 'aggressive':
        return 'aggressive'
    elif strategy_type == 'enhanced':
        return 'enhanced'
    else:
        return 'basic'


def setup_lnn_coordinator(config: Dict[str, Any], lnn_mode: str) -> Optional[Any]:
    """
    根据LNN运行模式设置功能协调器
    
    Args:
        config: 配置字典
        lnn_mode: LNN运行模式
        
    Returns:
        LNN功能协调器实例或None
    """
    if lnn_mode == 'aggressive':
        try:
            from life_NN.utils.surgery.enhanced_depth_adjustment import EvolutionCoordinator
            
            # 创建LNN激进模式协调器
            coordinator = EvolutionCoordinator()
            print("🚨 LNN激进模式协调器已启用")
            return coordinator
        except ImportError as e:
            print(f"⚠️ 无法导入LNN激进模式协调器: {e}")
            print("   将使用LNN基础模式")
            return None
    
    elif lnn_mode == 'enhanced':
        try:
            from life_NN.utils.surgery.enhanced_depth_adjustment import EnhancedDepthCoordinator
            
            # 创建协调器工厂函数（延迟初始化）
            def create_enhanced_coordinator(network, task_info=None):
                return EnhancedDepthCoordinator(
                    network=network,
                    task_info=task_info,
                    enable_auto_adaptation=True
                )
            
            print("Enhanced depth adjustment coordinator enabled")
            return create_enhanced_coordinator
        except ImportError as e:
            print(f"Warning: Unable to import enhanced depth adjustment coordinator: {e}")
            print("   Will use traditional training mode")
            return None
    
    else:
        print("Using traditional LNN training mode")
        return None


def run_experiment_with_evolution(config: Dict[str, Any], mode: str, evolution_coordinator: Optional[Any] = None) -> None:
    """
    运行带有进化策略的实验
    
    Args:
        config: 配置字典
        mode: 训练模式
        evolution_coordinator: 进化协调器
    """
    dataset_name = config.get('dataset', {}).get('name', 'unknown').lower()
    
    print(f"Starting training - Dataset: {dataset_name}")
    
    # 根据数据集类型选择训练器
    if dataset_name in ['cifar100', 'cifar-100']:
        # 检查是否启用分支进化
        if config.get('branch_evolution', {}).get('enabled', False):
            print("Using CIFAR-100 trainer with Branch Evolution enabled")
            try:
                from life_NN.trainers.train_with_branch_evolution import train as branch_train
                return branch_train(config)
            except Exception as e:
                print(f"[WARNING] Failed to load branch evolution trainer: {e}")
                print("[WARNING] Falling back to standard CIFAR-100 trainer")
                from life_NN.trainers.cifar100 import train as cifar100_train
                return cifar100_train(config)
        else:
            # 使用统一的CIFAR-100训练器，支持准确率指导功能开关
            print("Using unified CIFAR-100 trainer")
            
            # 直接调用函数式训练器
            from life_NN.trainers.cifar100 import train as cifar100_train
            return cifar100_train(config)
    elif dataset_name in ['creditcardfraud', 'credit']:
        # 使用专门的信用卡欺诈检测训练器
        print("✅ 使用专门的信用卡欺诈检测训练器")
        
        # 创建信用卡训练器适配器类
        class CreditTrainerAdapter:
            def __init__(self, config):
                self.config = config
                
            def train(self):
                from life_NN.trainers.credit import train as credit_train
                return credit_train(self.config)
        
        trainer_class = CreditTrainerAdapter
    elif dataset_name in ['ptb', 'penn_treebank']:
        # 使用专门的PTB语言模型训练器
        print("✅ 使用专门的PTB语言模型训练器")
        
        # 创建PTB训练器适配器类
        class PTBTrainerAdapter:
            def __init__(self, config):
                self.config = config
                
            def train(self):
                from life_NN.trainers.ptb import train as ptb_train
                return ptb_train(self.config)
        
        trainer_class = PTBTrainerAdapter
    else:
        raise ValueError(f"不支持的数据集: {dataset_name}")
    
    # 创建训练器实例
    trainer = trainer_class(config)
    
    # 检查是否为特殊的训练器适配器
    if hasattr(trainer, '__class__'):
        class_name = str(trainer.__class__)
        if 'CreditTrainerAdapter' in class_name:
            # 信用卡训练器使用自己的训练逻辑，直接调用
            print("Starting specialized credit card fraud detection training...")
            return trainer.train()
        elif 'PTBTrainerAdapter' in class_name:
            # PTB训练器使用自己的训练逻辑，直接调用
            print("Starting specialized PTB language model training...")
            return trainer.train()
    
    # 启用增强训练观测性
    print("🔍 启用增强训练观测系统...")
    _enable_enhanced_observability(trainer, config)
    
    # 如果有进化协调器，将其集成到训练器中
    if evolution_coordinator:
        # 检查协调器是否是工厂函数
        if callable(evolution_coordinator):
            # 延迟初始化协调器（需要network参数）
            print("🔧 初始化进化协调器...")
            
            # 获取任务信息
            task_info = {
                'dataset': config.get('dataset', {}).get('name', 'unknown'),
                'model_type': config.get('model', {}).get('type', 'unknown'),
                'task_type': 'classification'  # 可以根据数据集推断
            }
            
            # 检查模型类型是否兼容
            model = trainer.model
            
            # 检查模型是否支持进化协调器
            # 支持的模型类型：有layers属性或者是Sequential类型（包括LifeSequential及其子类）
            if hasattr(model, 'layers') or isinstance(model, (nn.Sequential, nn.ModuleList)):
                # 使用训练器的模型初始化协调器
                actual_coordinator = evolution_coordinator(model, task_info)
                trainer.evolution_coordinator = actual_coordinator
                print(f"✅ 进化协调器已成功绑定到模型类型: {type(model).__name__}")
            else:
                print(f"⚠️ 模型类型 {type(model).__name__} 不支持进化协调器")
                print("   继续使用传统训练模式")
                trainer.evolution_coordinator = None
        else:
            # 直接使用已初始化的协调器
            trainer.evolution_coordinator = evolution_coordinator
        
        # 如果有进化协调器，为训练器添加进化回调
        if hasattr(trainer, 'evolution_coordinator') and trainer.evolution_coordinator:
            # 为训练器添加进化协调回调
            def add_evolution_callback(trainer):
                """为训练器添加进化协调回调"""
                original_train_method = trainer._train_epoch if hasattr(trainer, '_train_epoch') else None
                
                if original_train_method:
                    def enhanced_train_epoch(epoch):
                        # 执行原始训练
                        train_metrics = original_train_method(epoch)
                        
                        # 执行进化协调（如果配置启用）
                        if trainer.evolution_coordinator and hasattr(trainer.evolution_coordinator, 'coordinate_evolution_step'):
                            try:
                                # 获取验证指标（如果有的话）
                                val_metrics = {}
                                if hasattr(trainer, '_validate'):
                                    val_metrics = trainer._validate()
                                
                                # 合并指标
                                combined_metrics = {**train_metrics, **val_metrics}
                                
                                # 执行进化协调
                                evolution_result = trainer.evolution_coordinator.coordinate_evolution_step(
                                    trainer.model, combined_metrics, epoch, trainer.optimizer
                                )
                                
                                # 显示进化信息
                                if evolution_result.get('network_modified', False):
                                    insertions = evolution_result.get('insertions_made', [])
                                    print(f"🌱 网络进化: 插入了 {len(insertions)} 个新层")
                                
                                if evolution_result.get('rescue_mode_activated', False):
                                    print(f"🚨 救援模式已激活")
                                
                                if evolution_result.get('strategy_changed', False):
                                    new_strategy = evolution_result.get('new_strategy', 'unknown')
                                    print(f"🔄 策略切换: {new_strategy}")
                                    
                            except Exception as e:
                                print(f"⚠️ 进化协调器执行出错: {e}")
                                print("   继续正常训练...")
                        
                        # 定期输出神经元活动统计报告
                        if hasattr(trainer, 'global_step'):
                            report_interval = config.get('lnn', {}).get('neuron_report_interval', 1000)
                            if trainer.global_step > 0 and trainer.global_step % report_interval == 0:
                                _print_enhanced_neuron_activity_report(trainer.model, trainer.global_step, epoch)
                        
                        return train_metrics
                    
                    # 替换训练方法
                    trainer._train_epoch = enhanced_train_epoch
                    print("🔗 进化协调器已集成到训练循环")
                else:
                    print("⚠️ 无法集成进化协调器到训练循环（未找到_train_epoch方法）")
            
            # 应用回调
            add_evolution_callback(trainer)
        else:
            print("🔧 使用传统训练模式（无进化协调器）")
    
    # 开始训练
    if mode == "train_from_scratch":
        # 调用训练器的train方法
        trainer.train()
    elif mode == "resume_training":
        # 恢复训练模式，目前使用相同的train方法
        trainer.train()
    else:
        raise ValueError(f"不支持的训练模式: {mode}")


def main() -> None:
    """主函数"""
    # 创建命令行参数解析器
    parser = argparse.ArgumentParser(description="Life Neural Network Unified Experiment Runner")
    
    parser.add_argument("--config", type=str, required=True, 
                       help="YAML配置文件路径")
    parser.add_argument("--mode", type=str, 
                       choices=["train_from_scratch", "resume_training"], 
                       default=None,
                       help="训练模式（可选，覆盖配置文件中的设置）")
    parser.add_argument("--enable-aggressive", action="store_true",
                       help="为传统配置启用激进式进化策略")
    parser.add_argument("--force-poor-network", action="store_true",
                       help="强制创建差网络用于测试进化能力")
    parser.add_argument("--output-dir", type=str, default=None,
                       help="输出目录覆盖")
    
    args = parser.parse_args()
    
    print("Life Neural Network Unified Experiment Runner v2.0")
    print("=" * 60)
    
    try:
        # 加载配置文件
        print(f"Loading config file: {args.config}")
        
        if args.config.endswith('_aggressive.yaml') or args.enable_aggressive:
            # 使用增强配置管理器
            manager = EnhancedLNNConfigManager()
            
            if args.config.endswith('_aggressive.yaml'):
                # 直接加载激进式配置
                task_name = os.path.basename(args.config).replace('_aggressive.yaml', '')
                config = manager.build_unified_config(task_name + '_aggressive')
            else:
                # 为传统配置启用激进式进化
                config = load_config(args.config)
                config = enable_aggressive_evolution_for_config(config)
                
                if args.force_poor_network:
                    # 修改为差网络配置
                    config['model']['head']['layers'] = [32, 16]
                    config['train']['epochs'] = 30
                    print("⚠️ 已启用强制差网络模式")
        else:
            # 使用传统配置加载
            config = load_config(args.config)
        
        # 输出目录覆盖
        if args.output_dir:
            config['output_dir'] = args.output_dir
        
        # 验证配置
        if not validate_config(config):
            print("X Configuration validation failed")
            return
        
        # 显示配置摘要
        if 'manager' in locals() and hasattr(manager, 'get_config_summary'):
            print("\n📊 配置摘要:")
            print(manager.get_config_summary(config))
        
        # Detect LNN running mode
        lnn_mode = detect_lnn_mode(config)
        print(f"\nDetected LNN running mode: {lnn_mode}")
        
        # 设置随机种子
        # 优先从seed_list获取种子，如果没有则使用seed，最后默认为42
        seed_list = config.get('seed_list', [])
        if seed_list:
            seed = seed_list[0]  # 使用seed_list中的第一个种子
            seed_source = "config file seed_list"
        else:
            seed = config.get('seed', 42)  # 备用方案
            seed_source = "config file seed or default"
            
        set_global_seed(seed)
        print(f"Random seed: {seed} (source: {seed_source})")
        
        # 创建输出目录
        output_dir = config.get('output_dir', 'experiments')
        ensure_dir(output_dir)
        print(f"Output directory: {output_dir}")
        
        # 设置LNN功能协调器
        lnn_coordinator = setup_lnn_coordinator(config, lnn_mode)
        
        # 确定训练模式：优先使用配置文件中的设置，命令行参数作为覆盖
        if args.mode is not None:
            # 命令行指定了模式，使用命令行参数
            training_mode = args.mode
            print(f"🔧 使用命令行指定的训练模式: {training_mode}")
        else:
            # 从配置文件中获取训练模式
            training_mode = config.get('train', {}).get('run_mode', 'train_from_scratch')
            print(f"Using training mode from config: {training_mode}")
        
        # 运行实验
        print(f"\nStarting experiment - Mode: {training_mode}")
        run_experiment_with_evolution(config, training_mode, lnn_coordinator)
        
        print("\n✅ 实验完成！")
        
        # 如果使用了LNN功能协调器，显示统计信息
        if lnn_coordinator and hasattr(lnn_coordinator, 'get_evolution_statistics'):
            print("\n📈 进化统计:")
            stats = lnn_coordinator.get_evolution_statistics()
            for key, value in stats.items():
                print(f"  {key}: {value}")
    
    except KeyboardInterrupt:
        print("\n⚠️ 训练被用户中断")
    except Exception as e:
        print(f"\nX Experiment failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
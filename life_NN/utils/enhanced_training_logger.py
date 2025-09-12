"""
增强训练日志记录器 v2.0
提供详细的训练过程可观测性，包括神经元生命周期统计和网络进化信息

主要功能：
- 🔍 实时神经元活动监控
- 📊 网络结构变化跟踪
- 🧬 生命周期统计报告
- 📈 性能指标可视化
- 🚨 异常状态预警

作者：Aether Code
版本：v2.0 - 增强训练观测性
"""
from __future__ import annotations

import time
import json
from typing import Dict, Any, List, Optional, Union
from pathlib import Path
import torch
import torch.nn as nn

class EnhancedTrainingLogger:
    """增强训练日志记录器"""
    
    def __init__(self, log_dir: str = "logs", experiment_name: str = "lnn_experiment"):
        """
        初始化增强训练日志记录器
        
        Args:
            log_dir: 日志目录
            experiment_name: 实验名称
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.experiment_name = experiment_name
        self.start_time = time.time()
        
        # 日志文件路径
        self.training_log = self.log_dir / f"{experiment_name}_training.json"
        self.neuron_log = self.log_dir / f"{experiment_name}_neurons.json"
        self.structure_log = self.log_dir / f"{experiment_name}_structure.json"
        
        # 统计数据
        self.epoch_stats = []
        self.neuron_stats = []
        self.structure_changes = []
        
        # 当前状态
        self.current_epoch = 0
        self.total_epochs = 0
        self.best_performance = None
        
        print("🔍 增强训练观测系统已启动")
        print(f"📁 日志目录: {self.log_dir}")
        print(f"🏷️ 实验名称: {experiment_name}")
    
    def log_training_start(self, config: Dict[str, Any], model: nn.Module) -> None:
        """记录训练开始信息"""
        self.total_epochs = config.get('train', {}).get('epochs', 0)
        
        # 分析模型结构
        model_info = self._analyze_model_structure(model)
        
        start_info = {
            'timestamp': time.time(),
            'experiment_name': self.experiment_name,
            'config': config,
            'model_info': model_info,
            'system_info': self._get_system_info()
        }
        
        # 保存到文件
        with open(self.training_log, 'w', encoding='utf-8') as f:
            json.dump(start_info, f, indent=2, ensure_ascii=False)
        
        print(f"\n🚀 训练开始 - {self.experiment_name}")
        print(f"📊 总轮数: {self.total_epochs}")
        print(f"🧠 模型参数: {model_info['total_params']:,}")
        print(f"🔗 LNN层数: {model_info['lnn_layers']}")
        print(f"⚡ 设备: {model_info['device']}")
    
    def log_epoch_start(self, epoch: int) -> None:
        """记录epoch开始"""
        self.current_epoch = epoch
        self.epoch_start_time = time.time()
        
        print(f"\n{'='*60}")
        print(f"📅 Epoch {epoch + 1}/{self.total_epochs}")
        print(f"⏰ 开始时间: {time.strftime('%H:%M:%S')}")
        print(f"{'='*60}")
    
    def log_batch_info(self, batch_idx: int, total_batches: int, 
                      loss: float, metrics: Dict[str, float] = None) -> None:
        """记录批次信息"""
        if batch_idx % 50 == 0:  # 每50个batch输出一次
            progress = (batch_idx + 1) / total_batches * 100
            
            # 构建输出信息
            info_parts = [f"Batch {batch_idx + 1}/{total_batches} ({progress:.1f}%)"]
            info_parts.append(f"Loss: {loss:.4f}")
            
            if metrics:
                for key, value in metrics.items():
                    if isinstance(value, (int, float)):
                        info_parts.append(f"{key}: {value:.4f}")
            
            print(f"📊 {' | '.join(info_parts)}")
    
    def log_neuron_activity(self, model: nn.Module, step: int) -> None:
        """记录神经元活动统计"""
        neuron_stats = self._collect_neuron_statistics(model)
        
        if neuron_stats:
            # 添加时间戳和步数
            neuron_stats['timestamp'] = time.time()
            neuron_stats['step'] = step
            neuron_stats['epoch'] = self.current_epoch
            
            # 保存统计数据
            self.neuron_stats.append(neuron_stats)
            
            # 输出摘要信息
            self._print_neuron_summary(neuron_stats)
    
    def log_structure_change(self, change_type: str, details: Dict[str, Any]) -> None:
        """记录网络结构变化"""
        change_info = {
            'timestamp': time.time(),
            'epoch': self.current_epoch,
            'type': change_type,
            'details': details
        }
        
        self.structure_changes.append(change_info)
        
        # 输出结构变化信息
        self._print_structure_change(change_type, details)
    
    def log_epoch_end(self, train_metrics: Dict[str, float], 
                     val_metrics: Dict[str, float] = None) -> None:
        """记录epoch结束信息"""
        epoch_duration = time.time() - self.epoch_start_time
        
        # 构建epoch统计
        epoch_stat = {
            'epoch': self.current_epoch,
            'timestamp': time.time(),
            'duration': epoch_duration,
            'train_metrics': train_metrics,
            'val_metrics': val_metrics or {}
        }
        
        self.epoch_stats.append(epoch_stat)
        
        # 检查是否是最佳性能
        is_best = self._check_best_performance(val_metrics or train_metrics)
        
        # 输出epoch摘要
        self._print_epoch_summary(epoch_stat, is_best)
        
        # 保存中间结果
        if (self.current_epoch + 1) % 10 == 0:
            self._save_intermediate_logs()
    
    def log_training_end(self, final_metrics: Dict[str, float]) -> None:
        """记录训练结束信息"""
        total_duration = time.time() - self.start_time
        
        end_info = {
            'timestamp': time.time(),
            'total_duration': total_duration,
            'final_metrics': final_metrics,
            'best_performance': self.best_performance,
            'total_epochs_completed': self.current_epoch + 1,
            'epoch_stats': self.epoch_stats,
            'neuron_stats': self.neuron_stats,
            'structure_changes': self.structure_changes
        }
        
        # 保存完整日志
        with open(self.training_log, 'w', encoding='utf-8') as f:
            json.dump(end_info, f, indent=2, ensure_ascii=False)
        
        # 输出训练摘要
        self._print_training_summary(end_info)
    
    def _analyze_model_structure(self, model: nn.Module) -> Dict[str, Any]:
        """分析模型结构"""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # 统计LNN层
        lnn_layers = 0
        lnn_neurons = 0
        
        for name, module in model.named_modules():
            if hasattr(module, 'life'):  # LNN层的标识
                lnn_layers += 1
                if hasattr(module, 'out_features'):
                    lnn_neurons += module.out_features
                elif hasattr(module, 'out_channels'):
                    lnn_neurons += module.out_channels
        
        # 获取设备信息
        device = next(model.parameters()).device
        
        return {
            'total_params': total_params,
            'trainable_params': trainable_params,
            'lnn_layers': lnn_layers,
            'lnn_neurons': lnn_neurons,
            'device': str(device)
        }
    
    def _collect_neuron_statistics(self, model: nn.Module) -> Dict[str, Any]:
        """收集神经元统计信息"""
        stats = {
            'total_neurons': 0,
            'alive_neurons': 0,
            'dead_neurons': 0,
            'layers': {},
            'life_distribution': {
                'mean': 0.0,
                'std': 0.0,
                'min': 0.0,
                'max': 0.0
            }
        }
        
        all_life_values = []
        
        for name, module in model.named_modules():
            if hasattr(module, 'life') and hasattr(module, 'alive_mask'):
                # 获取生命值和存活状态
                life_values = module.life.detach().cpu()
                alive_mask = module.alive_mask.detach().cpu()
                
                layer_stats = {
                    'total': len(life_values),
                    'alive': alive_mask.sum().item(),
                    'dead': (~alive_mask).sum().item(),
                    'life_mean': life_values.mean().item(),
                    'life_std': life_values.std().item(),
                    'life_min': life_values.min().item(),
                    'life_max': life_values.max().item()
                }
                
                stats['layers'][name] = layer_stats
                stats['total_neurons'] += layer_stats['total']
                stats['alive_neurons'] += layer_stats['alive']
                stats['dead_neurons'] += layer_stats['dead']
                
                all_life_values.extend(life_values.tolist())
        
        # 计算全局生命值分布
        if all_life_values:
            life_tensor = torch.tensor(all_life_values)
            stats['life_distribution'] = {
                'mean': life_tensor.mean().item(),
                'std': life_tensor.std().item(),
                'min': life_tensor.min().item(),
                'max': life_tensor.max().item()
            }
        
        return stats if stats['total_neurons'] > 0 else {}
    
    def _print_neuron_summary(self, stats: Dict[str, Any]) -> None:
        """打印神经元活动摘要"""
        if not stats:
            return
        
        alive_ratio = stats['alive_neurons'] / stats['total_neurons'] * 100
        
        print(f"\n🧬 神经元活动统计 (Step {stats['step']})")
        print("=" * 60)
        print(f"💪 网络活力: {stats['alive_neurons']}/{stats['total_neurons']} ({alive_ratio:.1f}%)")
        print(f"❤️ 平均生命值: {stats['life_distribution']['mean']:.3f}")
        
        # 网络健康评级
        if alive_ratio >= 80:
            health_status = "🟢 健康"
        elif alive_ratio >= 60:
            health_status = "🟡 需要关注"
        elif alive_ratio >= 40:
            health_status = "🟠 警告"
        else:
            health_status = "🔴 危险"
        
        print(f"🏥 健康评级: {health_status}")
        
        # 显示各层详情
        if len(stats['layers']) <= 5:  # 只有少数层时显示详情
            print(f"\n🔍 各层详情:")
            for layer_name, layer_stats in stats['layers'].items():
                alive_pct = layer_stats['alive'] / layer_stats['total'] * 100
                print(f"  🧠 {layer_name}: {layer_stats['alive']}/{layer_stats['total']} "
                      f"({alive_pct:.1f}%) 生命值: {layer_stats['life_mean']:.3f}")
    
    def _print_structure_change(self, change_type: str, details: Dict[str, Any]) -> None:
        """打印结构变化信息"""
        if change_type == "neuron_death":
            dead_count = details.get('count', 0)
            layer_name = details.get('layer', 'unknown')
            print(f"💀 {layer_name}: {dead_count} 个神经元自然死亡")
        
        elif change_type == "neuron_birth":
            birth_count = details.get('count', 0)
            layer_name = details.get('layer', 'unknown')
            print(f"🌱 {layer_name}: 再生 {birth_count} 个新神经元")
        
        elif change_type == "layer_insertion":
            layer_type = details.get('type', 'unknown')
            position = details.get('position', 'unknown')
            print(f"🔧 网络结构变化: 在位置 {position} 插入 {layer_type} 层")
        
        elif change_type == "layer_removal":
            layer_name = details.get('layer', 'unknown')
            print(f"🗑️ 网络结构变化: 移除层 {layer_name}")
    
    def _print_epoch_summary(self, epoch_stat: Dict[str, Any], is_best: bool) -> None:
        """打印epoch摘要"""
        train_metrics = epoch_stat['train_metrics']
        val_metrics = epoch_stat['val_metrics']
        duration = epoch_stat['duration']
        
        print(f"\n📈 Epoch {self.current_epoch + 1} 完成 (耗时: {duration:.1f}s)")
        
        # 训练指标
        if 'loss' in train_metrics:
            print(f"🔥 训练损失: {train_metrics['loss']:.4f}")
        if 'accuracy' in train_metrics:
            print(f"🎯 训练准确率: {train_metrics['accuracy']:.2%}")
        if 'top1' in train_metrics:
            print(f"🎯 训练Top-1: {train_metrics['top1']:.2%}")
        
        # 验证指标
        if val_metrics:
            if 'loss' in val_metrics:
                print(f"📊 验证损失: {val_metrics['loss']:.4f}")
            if 'accuracy' in val_metrics:
                print(f"✅ 验证准确率: {val_metrics['accuracy']:.2%}")
            if 'top1' in val_metrics:
                print(f"✅ 验证Top-1: {val_metrics['top1']:.2%}")
        
        if is_best:
            print(f"🌟 新的最佳模型！")
    
    def _print_training_summary(self, end_info: Dict[str, Any]) -> None:
        """打印训练摘要"""
        duration = end_info['total_duration']
        hours, remainder = divmod(duration, 3600)
        minutes, seconds = divmod(remainder, 60)
        
        print(f"\n🎉 训练完成！")
        print("=" * 60)
        print(f"⏱️ 总耗时: {int(hours)}小时{int(minutes)}分钟{int(seconds)}秒")
        print(f"📊 完成轮数: {end_info['total_epochs_completed']}")
        
        if self.best_performance:
            print(f"🏆 最佳性能: {self.best_performance}")
        
        # 统计结构变化
        structure_changes = len(end_info['structure_changes'])
        if structure_changes > 0:
            print(f"🔧 网络结构变化: {structure_changes} 次")
        
        print(f"📁 详细日志: {self.training_log}")
    
    def _check_best_performance(self, metrics: Dict[str, float]) -> bool:
        """检查是否是最佳性能"""
        # 根据不同指标判断最佳性能
        key_metric = None
        if 'accuracy' in metrics:
            key_metric = 'accuracy'
        elif 'top1' in metrics:
            key_metric = 'top1'
        elif 'f1' in metrics:
            key_metric = 'f1'
        elif 'loss' in metrics:
            key_metric = 'loss'
        
        if key_metric is None:
            return False
        
        current_value = metrics[key_metric]
        
        if self.best_performance is None:
            self.best_performance = {key_metric: current_value}
            return True
        
        # 对于loss，越小越好；对于其他指标，越大越好
        if key_metric == 'loss':
            is_better = current_value < self.best_performance.get(key_metric, float('inf'))
        else:
            is_better = current_value > self.best_performance.get(key_metric, 0.0)
        
        if is_better:
            self.best_performance[key_metric] = current_value
            return True
        
        return False
    
    def _save_intermediate_logs(self) -> None:
        """保存中间日志"""
        # 保存神经元统计
        if self.neuron_stats:
            with open(self.neuron_log, 'w', encoding='utf-8') as f:
                json.dump(self.neuron_stats, f, indent=2, ensure_ascii=False)
        
        # 保存结构变化
        if self.structure_changes:
            with open(self.structure_log, 'w', encoding='utf-8') as f:
                json.dump(self.structure_changes, f, indent=2, ensure_ascii=False)
    
    def _get_system_info(self) -> Dict[str, Any]:
        """获取系统信息"""
        import platform
        
        system_info = {
            'platform': platform.platform(),
            'python_version': platform.python_version(),
            'pytorch_version': torch.__version__ if torch else 'unknown'
        }
        
        # GPU信息
        if torch.cuda.is_available():
            system_info['gpu_count'] = torch.cuda.device_count()
            system_info['gpu_name'] = torch.cuda.get_device_name(0)
            system_info['gpu_memory'] = torch.cuda.get_device_properties(0).total_memory
        else:
            system_info['gpu_available'] = False
        
        return system_info

# 便捷函数
def create_enhanced_logger(log_dir: str = "logs", experiment_name: str = "lnn_experiment") -> EnhancedTrainingLogger:
    """创建增强训练日志记录器的便捷函数"""
    return EnhancedTrainingLogger(log_dir, experiment_name)

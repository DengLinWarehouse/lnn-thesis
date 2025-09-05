"""
准确率指导的日志记录和监控系统

提供专门针对准确率指导生命神经网络的日志记录和监控功能，包括：
- 准确率敏感性分析的详细日志
- 神经元进化过程的可视化监控
- 多目标优化指标的跟踪
- 实时性能监控和报警
"""
from __future__ import annotations

from typing import Dict, List, Optional, Any, Union
import time
import json
import logging
from pathlib import Path
from collections import defaultdict, deque
from dataclasses import dataclass, asdict
import threading
from datetime import datetime

import torch
import numpy as np

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    SummaryWriter = None

from ..models.layers.accuracy_guided_life_linear import AccuracyGuidedLifeLinear
from ..models.layers.accuracy_guided_life_sequential import AccuracyGuidedLifeSequential


@dataclass
class AccuracyGuidanceMetrics:
    """准确率指导指标数据类"""
    step: int
    timestamp: str
    
    # 基础指标
    train_loss: float
    train_accuracy: float
    val_accuracy: Optional[float] = None
    
    # 网络结构指标
    total_neurons: int = 0
    alive_neurons: int = 0
    alive_ratio: float = 0.0
    
    # 准确率指导指标
    avg_accuracy_weight: float = 0.0
    avg_gradient_weight: float = 0.0
    avg_sensitivity: float = 0.0
    sensitivity_std: float = 0.0
    
    # 性能指标
    sensitivity_analysis_time: Optional[float] = None
    surgery_time: Optional[float] = None
    
    # 层级详细信息
    layer_stats: Optional[Dict[str, Any]] = None


class AccuracyGuidanceLogger:
    """
    准确率指导的专用日志记录器
    
    提供全面的日志记录和监控功能，包括：
    1. 结构化的指标记录
    2. TensorBoard集成
    3. 实时性能监控
    4. 异常检测和报警
    5. 详细的分析报告
    """
    
    def __init__(
        self,
        log_dir: str = "./logs/accuracy_guidance",
        experiment_name: str = "accuracy_guided_experiment",
        enable_tensorboard: bool = True,
        enable_file_logging: bool = True,
        log_level: str = "INFO",
        # 监控配置
        enable_real_time_monitoring: bool = True,
        monitoring_window_size: int = 100,
        alert_thresholds: Optional[Dict[str, float]] = None,
        # 存储配置
        max_metrics_history: int = 10000,
        save_interval: int = 100,
    ):
        """
        初始化准确率指导日志记录器
        
        参数:
            log_dir: 日志目录
            experiment_name: 实验名称
            enable_tensorboard: 是否启用TensorBoard
            enable_file_logging: 是否启用文件日志
            log_level: 日志级别
            enable_real_time_monitoring: 是否启用实时监控
            monitoring_window_size: 监控窗口大小
            alert_thresholds: 报警阈值配置
            max_metrics_history: 最大指标历史记录数
            save_interval: 保存间隔
        """
        self.log_dir = Path(log_dir)
        self.experiment_name = experiment_name
        self.enable_tensorboard = enable_tensorboard and TENSORBOARD_AVAILABLE
        self.enable_file_logging = enable_file_logging
        self.enable_real_time_monitoring = enable_real_time_monitoring
        self.monitoring_window_size = monitoring_window_size
        self.max_metrics_history = max_metrics_history
        self.save_interval = save_interval
        
        # 创建日志目录
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        # 设置报警阈值
        self.alert_thresholds = alert_thresholds or {
            'alive_ratio_min': 0.3,           # 最小存活率
            'sensitivity_analysis_time_max': 120.0,  # 最大分析时间
            'accuracy_drop_max': 0.1,         # 最大准确率下降
            'sensitivity_change_rate_max': 2.0,  # 最大敏感性变化率
        }
        
        # 初始化日志记录器
        self._setup_logging(log_level)
        
        # 初始化TensorBoard
        self.tensorboard_writer = None
        if self.enable_tensorboard:
            try:
                tensorboard_dir = self.log_dir / "tensorboard" / experiment_name
                self.tensorboard_writer = SummaryWriter(str(tensorboard_dir))
                self.logger.info(f"TensorBoard logging enabled: {tensorboard_dir}")
            except Exception as e:
                self.logger.warning(f"Failed to initialize TensorBoard: {e}")
                self.enable_tensorboard = False
        
        # 指标存储
        self.metrics_history: List[AccuracyGuidanceMetrics] = []
        self.real_time_metrics: Dict[str, deque] = defaultdict(
            lambda: deque(maxlen=self.monitoring_window_size)
        )
        
        # 统计信息
        self.start_time = time.time()
        self.last_save_time = time.time()
        self.total_steps = 0
        self.alert_count = 0
        
        # 线程锁
        self._lock = threading.Lock()
        
        self.logger.info(f"AccuracyGuidanceLogger initialized for experiment: {experiment_name}")

    def _setup_logging(self, log_level: str):
        """设置文件日志记录"""
        self.logger = logging.getLogger(f"AccuracyGuidance_{self.experiment_name}")
        self.logger.setLevel(getattr(logging, log_level.upper()))
        
        # 避免重复添加handler
        if not self.logger.handlers:
            # 控制台handler
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            console_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            console_handler.setFormatter(console_formatter)
            self.logger.addHandler(console_handler)
            
            # 文件handler
            if self.enable_file_logging:
                log_file = self.log_dir / f"{self.experiment_name}.log"
                file_handler = logging.FileHandler(log_file)
                file_handler.setLevel(getattr(logging, log_level.upper()))
                file_formatter = logging.Formatter(
                    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
                )
                file_handler.setFormatter(file_formatter)
                self.logger.addHandler(file_handler)

    def log_training_step(
        self,
        step: int,
        train_loss: float,
        train_accuracy: float,
        model: Optional[torch.nn.Module] = None,
        val_accuracy: Optional[float] = None,
        additional_metrics: Optional[Dict[str, Any]] = None
    ):
        """
        记录训练步骤的指标
        
        参数:
            step: 训练步数
            train_loss: 训练损失
            train_accuracy: 训练准确率
            model: 模型（用于提取网络结构信息）
            val_accuracy: 验证准确率
            additional_metrics: 额外指标
        """
        with self._lock:
            timestamp = datetime.now().isoformat()
            
            # 提取网络结构信息
            network_stats = self._extract_network_stats(model) if model else {}
            
            # 创建指标对象
            metrics = AccuracyGuidanceMetrics(
                step=step,
                timestamp=timestamp,
                train_loss=train_loss,
                train_accuracy=train_accuracy,
                val_accuracy=val_accuracy,
                **network_stats
            )
            
            # 添加额外指标
            if additional_metrics:
                for key, value in additional_metrics.items():
                    if hasattr(metrics, key):
                        setattr(metrics, key, value)
            
            # 存储指标
            self.metrics_history.append(metrics)
            if len(self.metrics_history) > self.max_metrics_history:
                self.metrics_history.pop(0)
            
            # 更新实时指标
            if self.enable_real_time_monitoring:
                self._update_real_time_metrics(metrics)
            
            # 记录到TensorBoard
            if self.enable_tensorboard and self.tensorboard_writer:
                self._log_to_tensorboard(metrics)
            
            # 检查报警条件
            self._check_alerts(metrics)
            
            # 定期保存
            if step % self.save_interval == 0:
                self._save_metrics()
            
            self.total_steps += 1

    def log_sensitivity_analysis(
        self,
        step: int,
        analysis_result: Dict[str, Any],
        analysis_time: float
    ):
        """
        记录敏感性分析结果
        
        参数:
            step: 训练步数
            analysis_result: 分析结果
            analysis_time: 分析时间
        """
        self.logger.info(f"Step {step}: Sensitivity analysis completed in {analysis_time:.2f}s")
        
        # 提取关键信息
        if 'network_stats' in analysis_result:
            network_stats = analysis_result['network_stats']
            self.logger.info(f"  Network alive ratio: {network_stats.get('alive_neuron_ratio', 0):.3f}")
            self.logger.info(f"  Avg sensitivity: {network_stats.get('sensitivity_stats', {}).get('mean', 0):.4f}")
        
        if 'recommendations' in analysis_result:
            recommendations = analysis_result['recommendations']
            self.logger.info(f"  Recommendations ({len(recommendations)}):")
            for i, rec in enumerate(recommendations[:3]):  # 只显示前3个建议
                self.logger.info(f"    {i+1}. {rec}")
        
        # 记录到TensorBoard
        if self.enable_tensorboard and self.tensorboard_writer:
            self.tensorboard_writer.add_scalar('Analysis/Time', analysis_time, step)
            
            if 'network_stats' in analysis_result:
                stats = analysis_result['network_stats']
                if 'sensitivity_stats' in stats:
                    sens_stats = stats['sensitivity_stats']
                    self.tensorboard_writer.add_scalar('Sensitivity/Mean', sens_stats.get('mean', 0), step)
                    self.tensorboard_writer.add_scalar('Sensitivity/Std', sens_stats.get('std', 0), step)
                    self.tensorboard_writer.add_scalar('Sensitivity/Max', sens_stats.get('max', 0), step)

    def log_surgery_operation(
        self,
        step: int,
        surgery_result: Dict[str, Any],
        surgery_time: float
    ):
        """
        记录结构手术操作
        
        参数:
            step: 训练步数
            surgery_result: 手术结果
            surgery_time: 手术时间
        """
        self.logger.info(f"Step {step}: Surgery completed in {surgery_time:.2f}s")
        
        if surgery_result:
            self.logger.info(f"  Surgery details: {surgery_result}")
        
        # 记录到TensorBoard
        if self.enable_tensorboard and self.tensorboard_writer:
            self.tensorboard_writer.add_scalar('Surgery/Time', surgery_time, step)

    def log_accuracy_guidance_update(
        self,
        step: int,
        layer_updates: Dict[str, Any]
    ):
        """
        记录准确率指导的生命值更新
        
        参数:
            step: 训练步数
            layer_updates: 层级更新信息
        """
        total_alive = sum(len(alive) for alive, _ in layer_updates.values())
        total_dead = sum(len(dead) for _, dead in layer_updates.values())
        
        if total_dead > 0:
            self.logger.info(f"Step {step}: Accuracy-guided life update - {total_alive} alive, {total_dead} dead neurons")
            
            # 记录到TensorBoard
            if self.enable_tensorboard and self.tensorboard_writer:
                self.tensorboard_writer.add_scalar('LifeUpdate/AliveNeurons', total_alive, step)
                self.tensorboard_writer.add_scalar('LifeUpdate/DeadNeurons', total_dead, step)

    def _extract_network_stats(self, model: torch.nn.Module) -> Dict[str, Any]:
        """从模型中提取网络统计信息"""
        stats = {
            'total_neurons': 0,
            'alive_neurons': 0,
            'alive_ratio': 0.0,
            'avg_accuracy_weight': 0.0,
            'avg_gradient_weight': 0.0,
            'avg_sensitivity': 0.0,
            'sensitivity_std': 0.0,
            'layer_stats': {}
        }
        
        try:
            accuracy_weights = []
            gradient_weights = []
            sensitivities = []
            layer_stats = {}
            
            def _extract_from_module(module, prefix=""):
                nonlocal stats
                
                for name, child in module.named_children():
                    full_name = f"{prefix}.{name}" if prefix else name
                    
                    if isinstance(child, AccuracyGuidedLifeLinear):
                        # 基础统计
                        stats['total_neurons'] += child.out_features
                        alive_count = child.alive_mask.sum().item()
                        stats['alive_neurons'] += alive_count
                        
                        # 权重统计
                        accuracy_weights.append(child.accuracy_weight)
                        gradient_weights.append(child.gradient_weight)
                        
                        # 敏感性统计
                        if child.accuracy_sensitivity.numel() > 0:
                            layer_sensitivities = child.accuracy_sensitivity[child.alive_mask]
                            if len(layer_sensitivities) > 0:
                                sensitivities.extend(layer_sensitivities.tolist())
                        
                        # 层级统计
                        layer_stats[full_name] = {
                            'total_neurons': child.out_features,
                            'alive_neurons': alive_count,
                            'alive_ratio': alive_count / child.out_features,
                            'accuracy_weight': child.accuracy_weight,
                            'gradient_weight': child.gradient_weight,
                        }
                    
                    elif isinstance(child, AccuracyGuidedLifeSequential):
                        # 处理AccuracyGuidedLifeSequential
                        try:
                            network_stats = child.get_network_accuracy_guidance_stats()
                            if 'network_stats' in network_stats:
                                ns = network_stats['network_stats']
                                stats['total_neurons'] += ns.get('total_neurons', 0)
                                stats['alive_neurons'] += ns.get('total_alive_neurons', 0)
                        except Exception:
                            pass
                    
                    else:
                        # 递归处理子模块
                        _extract_from_module(child, full_name)
            
            _extract_from_module(model)
            
            # 计算平均值
            if stats['total_neurons'] > 0:
                stats['alive_ratio'] = stats['alive_neurons'] / stats['total_neurons']
            
            if accuracy_weights:
                stats['avg_accuracy_weight'] = np.mean(accuracy_weights)
                stats['avg_gradient_weight'] = np.mean(gradient_weights)
            
            if sensitivities:
                stats['avg_sensitivity'] = np.mean(sensitivities)
                stats['sensitivity_std'] = np.std(sensitivities)
            
            stats['layer_stats'] = layer_stats
            
        except Exception as e:
            self.logger.warning(f"Error extracting network stats: {e}")
        
        return stats

    def _update_real_time_metrics(self, metrics: AccuracyGuidanceMetrics):
        """更新实时指标"""
        self.real_time_metrics['train_loss'].append(metrics.train_loss)
        self.real_time_metrics['train_accuracy'].append(metrics.train_accuracy)
        self.real_time_metrics['alive_ratio'].append(metrics.alive_ratio)
        self.real_time_metrics['avg_sensitivity'].append(metrics.avg_sensitivity)
        
        if metrics.val_accuracy is not None:
            self.real_time_metrics['val_accuracy'].append(metrics.val_accuracy)

    def _log_to_tensorboard(self, metrics: AccuracyGuidanceMetrics):
        """记录到TensorBoard"""
        if not self.tensorboard_writer:
            return
        
        step = metrics.step
        
        # 基础指标
        self.tensorboard_writer.add_scalar('Loss/Train', metrics.train_loss, step)
        self.tensorboard_writer.add_scalar('Accuracy/Train', metrics.train_accuracy, step)
        
        if metrics.val_accuracy is not None:
            self.tensorboard_writer.add_scalar('Accuracy/Val', metrics.val_accuracy, step)
        
        # 网络结构指标
        self.tensorboard_writer.add_scalar('Network/TotalNeurons', metrics.total_neurons, step)
        self.tensorboard_writer.add_scalar('Network/AliveNeurons', metrics.alive_neurons, step)
        self.tensorboard_writer.add_scalar('Network/AliveRatio', metrics.alive_ratio, step)
        
        # 准确率指导指标
        self.tensorboard_writer.add_scalar('Guidance/AccuracyWeight', metrics.avg_accuracy_weight, step)
        self.tensorboard_writer.add_scalar('Guidance/GradientWeight', metrics.avg_gradient_weight, step)
        self.tensorboard_writer.add_scalar('Guidance/AvgSensitivity', metrics.avg_sensitivity, step)
        self.tensorboard_writer.add_scalar('Guidance/SensitivityStd', metrics.sensitivity_std, step)
        
        # 性能指标
        if metrics.sensitivity_analysis_time is not None:
            self.tensorboard_writer.add_scalar('Performance/SensitivityAnalysisTime', 
                                             metrics.sensitivity_analysis_time, step)
        
        if metrics.surgery_time is not None:
            self.tensorboard_writer.add_scalar('Performance/SurgeryTime', metrics.surgery_time, step)

    def _check_alerts(self, metrics: AccuracyGuidanceMetrics):
        """检查报警条件"""
        alerts = []
        
        # 检查存活率
        if metrics.alive_ratio < self.alert_thresholds['alive_ratio_min']:
            alerts.append(f"Low alive ratio: {metrics.alive_ratio:.3f}")
        
        # 检查分析时间
        if (metrics.sensitivity_analysis_time is not None and 
            metrics.sensitivity_analysis_time > self.alert_thresholds['sensitivity_analysis_time_max']):
            alerts.append(f"Long analysis time: {metrics.sensitivity_analysis_time:.2f}s")
        
        # 检查准确率下降
        if len(self.real_time_metrics['val_accuracy']) >= 2:
            recent_acc = list(self.real_time_metrics['val_accuracy'])
            if len(recent_acc) >= 2:
                acc_drop = recent_acc[-2] - recent_acc[-1]
                if acc_drop > self.alert_thresholds['accuracy_drop_max']:
                    alerts.append(f"Accuracy drop: {acc_drop:.3f}")
        
        # 记录报警
        if alerts:
            self.alert_count += len(alerts)
            for alert in alerts:
                self.logger.warning(f"ALERT at step {metrics.step}: {alert}")

    def _save_metrics(self):
        """保存指标到文件"""
        try:
            metrics_file = self.log_dir / f"{self.experiment_name}_metrics.json"
            
            # 转换为可序列化的格式
            serializable_metrics = []
            for metrics in self.metrics_history[-self.save_interval:]:  # 只保存最近的指标
                serializable_metrics.append(asdict(metrics))
            
            # 读取现有数据
            existing_data = []
            if metrics_file.exists():
                try:
                    with open(metrics_file, 'r', encoding='utf-8') as f:
                        existing_data = json.load(f)
                except Exception:
                    existing_data = []
            
            # 合并数据
            existing_data.extend(serializable_metrics)
            
            # 保存数据
            with open(metrics_file, 'w', encoding='utf-8') as f:
                json.dump(existing_data, f, indent=2, ensure_ascii=False)
            
            self.last_save_time = time.time()
            
        except Exception as e:
            self.logger.error(f"Error saving metrics: {e}")

    def get_training_summary(self) -> Dict[str, Any]:
        """获取训练摘要"""
        if not self.metrics_history:
            return {'message': 'No metrics available'}
        
        # 计算统计信息
        recent_metrics = self.metrics_history[-min(100, len(self.metrics_history)):]
        
        train_accuracies = [m.train_accuracy for m in recent_metrics]
        val_accuracies = [m.val_accuracy for m in recent_metrics if m.val_accuracy is not None]
        alive_ratios = [m.alive_ratio for m in recent_metrics]
        
        summary = {
            'experiment_info': {
                'name': self.experiment_name,
                'start_time': time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.start_time)),
                'duration': time.time() - self.start_time,
                'total_steps': self.total_steps,
            },
            'performance_summary': {
                'final_train_accuracy': train_accuracies[-1] if train_accuracies else 0,
                'final_val_accuracy': val_accuracies[-1] if val_accuracies else None,
                'best_val_accuracy': max(val_accuracies) if val_accuracies else None,
                'avg_train_accuracy': np.mean(train_accuracies) if train_accuracies else 0,
                'final_alive_ratio': alive_ratios[-1] if alive_ratios else 0,
                'avg_alive_ratio': np.mean(alive_ratios) if alive_ratios else 0,
            },
            'monitoring_summary': {
                'total_alerts': self.alert_count,
                'metrics_recorded': len(self.metrics_history),
                'tensorboard_enabled': self.enable_tensorboard,
            }
        }
        
        return summary

    def export_metrics(self, output_path: str, format: str = 'json'):
        """
        导出指标数据
        
        参数:
            output_path: 输出路径
            format: 输出格式 ('json', 'csv')
        """
        output_path = Path(output_path)
        
        if format == 'json':
            data = [asdict(metrics) for metrics in self.metrics_history]
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
        
        elif format == 'csv':
            import pandas as pd
            
            # 转换为DataFrame
            data = []
            for metrics in self.metrics_history:
                row = asdict(metrics)
                # 展平layer_stats
                if row.get('layer_stats'):
                    row.pop('layer_stats')  # CSV中不包含复杂嵌套结构
                data.append(row)
            
            df = pd.DataFrame(data)
            df.to_csv(output_path, index=False)
        
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        self.logger.info(f"Metrics exported to: {output_path}")

    def close(self):
        """关闭日志记录器"""
        # 最终保存
        self._save_metrics()
        
        # 关闭TensorBoard
        if self.tensorboard_writer:
            self.tensorboard_writer.close()
        
        # 记录摘要
        summary = self.get_training_summary()
        self.logger.info("Training summary:")
        self.logger.info(f"  Duration: {summary['experiment_info']['duration']:.2f}s")
        self.logger.info(f"  Total steps: {summary['experiment_info']['total_steps']}")
        self.logger.info(f"  Final train accuracy: {summary['performance_summary']['final_train_accuracy']:.4f}")
        if summary['performance_summary']['final_val_accuracy']:
            self.logger.info(f"  Final val accuracy: {summary['performance_summary']['final_val_accuracy']:.4f}")
        self.logger.info(f"  Final alive ratio: {summary['performance_summary']['final_alive_ratio']:.3f}")
        self.logger.info(f"  Total alerts: {summary['monitoring_summary']['total_alerts']}")
        
        self.logger.info("AccuracyGuidanceLogger closed")

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

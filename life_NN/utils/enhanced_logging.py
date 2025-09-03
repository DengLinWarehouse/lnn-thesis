"""
增强日志记录系统

专门针对生命神经网络的详细日志记录，特别关注：
1. 极端再生比例下的形状与补零路径
2. 结构手术的详细过程记录
3. 异常情况的自动检测和记录
4. 性能指标的细粒度监控

主要功能：
- 结构手术过程的完整记录
- 极端参数下的异常检测
- 自动化的问题排查信息收集
- 分层的日志级别管理
"""
import json
import logging
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import torch
import torch.nn as nn
import numpy as np


class EnhancedLNNLogger:
    """增强的LNN日志记录器"""
    
    def __init__(
        self, 
        log_dir: Path,
        experiment_name: str,
        enable_detailed_surgery_log: bool = True,
        enable_extreme_param_monitoring: bool = True,
        log_level: str = "INFO"
    ):
        """
        初始化增强日志记录器
        
        参数:
            log_dir: 日志目录
            experiment_name: 实验名称
            enable_detailed_surgery_log: 是否启用详细手术日志
            enable_extreme_param_monitoring: 是否启用极端参数监控
            log_level: 日志级别
        """
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.experiment_name = experiment_name
        self.enable_detailed_surgery_log = enable_detailed_surgery_log
        self.enable_extreme_param_monitoring = enable_extreme_param_monitoring
        
        # 设置日志记录器
        self.logger = self._setup_logger(log_level)
        
        # 初始化日志文件
        self.main_log_file = self.log_dir / f"{experiment_name}_enhanced.log"
        self.surgery_log_file = self.log_dir / f"{experiment_name}_surgery_detailed.json"
        self.anomaly_log_file = self.log_dir / f"{experiment_name}_anomalies.json"
        
        # 内存中的日志缓存
        self.surgery_logs = []
        self.anomaly_logs = []
        self.performance_history = []
        
        # 异常检测阈值
        self.anomaly_thresholds = {
            'max_kill_ratio': 0.8,      # 单次最大剪枝比例
            'min_alive_neurons': 10,    # 每层最少存活神经元
            'max_regrow_ratio': 0.5,    # 单次最大再生比例
            'life_variance_threshold': 5.0,  # 寿命方差异常阈值
            'gradient_explosion_threshold': 100.0,  # 梯度爆炸阈值
        }
        
        self.logger.info(f"Enhanced LNN Logger initialized for experiment: {experiment_name}")
        self.logger.info(f"Log directory: {self.log_dir}")
        self.logger.info(f"Detailed surgery logging: {enable_detailed_surgery_log}")
        self.logger.info(f"Extreme parameter monitoring: {enable_extreme_param_monitoring}")
    
    def _setup_logger(self, log_level: str) -> logging.Logger:
        """设置日志记录器"""
        logger = logging.getLogger(f"enhanced_lnn_{self.experiment_name}")
        logger.setLevel(getattr(logging, log_level.upper()))
        
        # 避免重复添加handler
        if not logger.handlers:
            # 文件handler
            file_handler = logging.FileHandler(
                self.log_dir / f"{self.experiment_name}_enhanced.log",
                encoding='utf-8'
            )
            file_handler.setLevel(logging.DEBUG)
            
            # 控制台handler
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            
            # 格式化器
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            file_handler.setFormatter(formatter)
            console_handler.setFormatter(formatter)
            
            logger.addHandler(file_handler)
            logger.addHandler(console_handler)
        
        return logger
    
    def log_surgery_start(
        self, 
        step: int, 
        epoch: int, 
        model_state: Dict[str, Any]
    ) -> str:
        """记录手术开始"""
        surgery_id = f"surgery_{step}_{int(time.time())}"
        
        surgery_record = {
            'surgery_id': surgery_id,
            'step': step,
            'epoch': epoch,
            'timestamp': datetime.now().isoformat(),
            'pre_surgery_state': model_state,
            'phase': 'start'
        }
        
        if self.enable_detailed_surgery_log:
            self.surgery_logs.append(surgery_record)
            self.logger.info(f"Surgery started: {surgery_id} at step {step}")
        
        return surgery_id
    
    def log_surgery_kill_phase(
        self,
        surgery_id: str,
        layer_name: str,
        pre_kill_info: Dict[str, Any],
        kill_indices: List[int],
        kill_reason: Dict[str, Any]
    ):
        """记录剪枝阶段详情"""
        if not self.enable_detailed_surgery_log:
            return
        
        kill_record = {
            'surgery_id': surgery_id,
            'phase': 'kill',
            'layer_name': layer_name,
            'timestamp': datetime.now().isoformat(),
            'pre_kill_neurons': pre_kill_info.get('total_neurons', 0),
            'killed_count': len(kill_indices),
            'killed_indices': kill_indices,
            'kill_ratio': len(kill_indices) / pre_kill_info.get('total_neurons', 1),
            'kill_reason': kill_reason,
            'life_stats': pre_kill_info.get('life_stats', {}),
            'weight_stats': pre_kill_info.get('weight_stats', {})
        }
        
        # 检测异常剪枝
        if kill_record['kill_ratio'] > self.anomaly_thresholds['max_kill_ratio']:
            self._log_anomaly(
                'excessive_kill_ratio',
                f"Layer {layer_name} kill ratio {kill_record['kill_ratio']:.3f} exceeds threshold",
                {'surgery_id': surgery_id, 'kill_record': kill_record}
            )
        
        remaining_neurons = pre_kill_info.get('total_neurons', 0) - len(kill_indices)
        if remaining_neurons < self.anomaly_thresholds['min_alive_neurons']:
            self._log_anomaly(
                'too_few_remaining_neurons',
                f"Layer {layer_name} has only {remaining_neurons} neurons remaining",
                {'surgery_id': surgery_id, 'kill_record': kill_record}
            )
        
        self.surgery_logs.append(kill_record)
        self.logger.debug(f"Kill phase logged for {layer_name}: {len(kill_indices)} neurons killed")
    
    def log_surgery_regrow_phase(
        self,
        surgery_id: str,
        layer_name: str,
        regrow_count: int,
        regrow_strategy: Dict[str, Any],
        post_regrow_info: Dict[str, Any]
    ):
        """记录再生阶段详情"""
        if not self.enable_detailed_surgery_log:
            return
        
        regrow_record = {
            'surgery_id': surgery_id,
            'phase': 'regrow',
            'layer_name': layer_name,
            'timestamp': datetime.now().isoformat(),
            'regrow_count': regrow_count,
            'regrow_strategy': regrow_strategy,
            'post_regrow_neurons': post_regrow_info.get('total_neurons', 0),
            'new_neuron_init_stats': post_regrow_info.get('new_neuron_stats', {}),
            'shape_changes': post_regrow_info.get('shape_changes', {}),
            'padding_info': post_regrow_info.get('padding_info', {})
        }
        
        # 检测异常再生
        if regrow_count > 0:
            regrow_ratio = regrow_count / post_regrow_info.get('total_neurons', 1)
            if regrow_ratio > self.anomaly_thresholds['max_regrow_ratio']:
                self._log_anomaly(
                    'excessive_regrow_ratio',
                    f"Layer {layer_name} regrow ratio {regrow_ratio:.3f} exceeds threshold",
                    {'surgery_id': surgery_id, 'regrow_record': regrow_record}
                )
        
        self.surgery_logs.append(regrow_record)
        self.logger.debug(f"Regrow phase logged for {layer_name}: {regrow_count} neurons added")
    
    def log_surgery_complete(
        self,
        surgery_id: str,
        final_model_state: Dict[str, Any],
        surgery_summary: Dict[str, Any],
        performance_impact: Optional[Dict[str, Any]] = None
    ):
        """记录手术完成"""
        completion_record = {
            'surgery_id': surgery_id,
            'phase': 'complete',
            'timestamp': datetime.now().isoformat(),
            'final_model_state': final_model_state,
            'surgery_summary': surgery_summary,
            'performance_impact': performance_impact or {},
            'total_duration': surgery_summary.get('duration_ms', 0)
        }
        
        if self.enable_detailed_surgery_log:
            self.surgery_logs.append(completion_record)
            self.logger.info(f"Surgery completed: {surgery_id}")
            self.logger.info(f"Summary: {surgery_summary}")
        
        # 定期保存手术日志
        if len(self.surgery_logs) % 10 == 0:
            self._save_surgery_logs()
    
    def log_extreme_parameter_state(
        self,
        step: int,
        model: nn.Module,
        optimizer_state: Dict[str, Any],
        loss_value: float,
        gradients: Optional[Dict[str, torch.Tensor]] = None
    ):
        """记录极端参数状态"""
        if not self.enable_extreme_param_monitoring:
            return
        
        # 收集模型统计信息
        model_stats = self._collect_model_stats(model)
        
        # 检测梯度异常
        if gradients:
            grad_stats = self._analyze_gradients(gradients)
            if grad_stats['max_grad_norm'] > self.anomaly_thresholds['gradient_explosion_threshold']:
                self._log_anomaly(
                    'gradient_explosion',
                    f"Gradient norm {grad_stats['max_grad_norm']:.3f} exceeds threshold at step {step}",
                    {'step': step, 'grad_stats': grad_stats}
                )
        
        # 检测寿命分布异常
        for layer_name, stats in model_stats.items():
            if 'life_variance' in stats and stats['life_variance'] > self.anomaly_thresholds['life_variance_threshold']:
                self._log_anomaly(
                    'life_variance_anomaly',
                    f"Layer {layer_name} life variance {stats['life_variance']:.3f} is unusually high at step {step}",
                    {'step': step, 'layer_stats': stats}
                )
        
        # 记录性能历史
        self.performance_history.append({
            'step': step,
            'loss': loss_value,
            'model_stats': model_stats,
            'timestamp': datetime.now().isoformat()
        })
        
        # 定期清理历史记录
        if len(self.performance_history) > 1000:
            self.performance_history = self.performance_history[-500:]
    
    def _collect_model_stats(self, model: nn.Module) -> Dict[str, Any]:
        """收集模型统计信息"""
        stats = {}
        
        for name, module in model.named_modules():
            if hasattr(module, 'life') and hasattr(module, 'out_features'):
                # 生命层统计
                life_values = module.life.detach().cpu().numpy()
                alive_mask = life_values > 0
                
                layer_stats = {
                    'total_neurons': module.out_features,
                    'alive_neurons': int(alive_mask.sum()),
                    'dead_neurons': int((~alive_mask).sum()),
                    'alive_ratio': float(alive_mask.mean()),
                    'life_mean': float(life_values[alive_mask].mean()) if alive_mask.any() else 0.0,
                    'life_std': float(life_values[alive_mask].std()) if alive_mask.any() else 0.0,
                    'life_variance': float(life_values[alive_mask].var()) if alive_mask.any() else 0.0,
                    'life_min': float(life_values[alive_mask].min()) if alive_mask.any() else 0.0,
                    'life_max': float(life_values[alive_mask].max()) if alive_mask.any() else 0.0
                }
                
                stats[name] = layer_stats
        
        return stats
    
    def _analyze_gradients(self, gradients: Dict[str, torch.Tensor]) -> Dict[str, Any]:
        """分析梯度统计"""
        grad_norms = []
        grad_stats = {}
        
        for name, grad in gradients.items():
            if grad is not None:
                grad_norm = grad.norm().item()
                grad_norms.append(grad_norm)
                grad_stats[name] = {
                    'norm': grad_norm,
                    'mean': grad.mean().item(),
                    'std': grad.std().item(),
                    'max': grad.max().item(),
                    'min': grad.min().item()
                }
        
        return {
            'max_grad_norm': max(grad_norms) if grad_norms else 0.0,
            'mean_grad_norm': np.mean(grad_norms) if grad_norms else 0.0,
            'layer_stats': grad_stats
        }
    
    def _log_anomaly(self, anomaly_type: str, message: str, context: Dict[str, Any]):
        """记录异常情况"""
        anomaly_record = {
            'type': anomaly_type,
            'message': message,
            'timestamp': datetime.now().isoformat(),
            'context': context
        }
        
        self.anomaly_logs.append(anomaly_record)
        self.logger.warning(f"ANOMALY DETECTED [{anomaly_type}]: {message}")
        
        # 立即保存严重异常
        if anomaly_type in ['gradient_explosion', 'too_few_remaining_neurons']:
            self._save_anomaly_logs()
    
    def _save_surgery_logs(self):
        """保存手术日志到文件"""
        try:
            with open(self.surgery_log_file, 'w', encoding='utf-8') as f:
                json.dump(self.surgery_logs, f, indent=2, ensure_ascii=False)
            self.logger.debug(f"Surgery logs saved: {len(self.surgery_logs)} records")
        except Exception as e:
            self.logger.error(f"Failed to save surgery logs: {e}")
    
    def _save_anomaly_logs(self):
        """保存异常日志到文件"""
        try:
            with open(self.anomaly_log_file, 'w', encoding='utf-8') as f:
                json.dump(self.anomaly_logs, f, indent=2, ensure_ascii=False)
            self.logger.debug(f"Anomaly logs saved: {len(self.anomaly_logs)} records")
        except Exception as e:
            self.logger.error(f"Failed to save anomaly logs: {e}")
    
    def generate_surgery_report(self) -> Dict[str, Any]:
        """生成手术报告"""
        if not self.surgery_logs:
            return {'message': 'No surgery logs available'}
        
        # 统计手术次数
        surgery_ids = set()
        kill_records = []
        regrow_records = []
        
        for record in self.surgery_logs:
            surgery_ids.add(record.get('surgery_id', ''))
            if record.get('phase') == 'kill':
                kill_records.append(record)
            elif record.get('phase') == 'regrow':
                regrow_records.append(record)
        
        # 计算统计信息
        total_surgeries = len(surgery_ids)
        total_kills = sum(r.get('killed_count', 0) for r in kill_records)
        total_regrows = sum(r.get('regrow_count', 0) for r in regrow_records)
        
        # 按层统计
        layer_stats = {}
        for record in kill_records + regrow_records:
            layer_name = record.get('layer_name', 'unknown')
            if layer_name not in layer_stats:
                layer_stats[layer_name] = {'kills': 0, 'regrows': 0}
            
            if record.get('phase') == 'kill':
                layer_stats[layer_name]['kills'] += record.get('killed_count', 0)
            elif record.get('phase') == 'regrow':
                layer_stats[layer_name]['regrows'] += record.get('regrow_count', 0)
        
        return {
            'total_surgeries': total_surgeries,
            'total_neurons_killed': total_kills,
            'total_neurons_regrown': total_regrows,
            'net_neuron_change': total_regrows - total_kills,
            'layer_statistics': layer_stats,
            'anomaly_count': len(self.anomaly_logs),
            'report_generated_at': datetime.now().isoformat()
        }
    
    def finalize(self):
        """完成日志记录，保存所有缓存的日志"""
        self._save_surgery_logs()
        self._save_anomaly_logs()
        
        # 生成最终报告
        final_report = self.generate_surgery_report()
        report_file = self.log_dir / f"{self.experiment_name}_final_report.json"
        
        try:
            with open(report_file, 'w', encoding='utf-8') as f:
                json.dump(final_report, f, indent=2, ensure_ascii=False)
            self.logger.info(f"Final report saved: {report_file}")
            self.logger.info(f"Surgery summary: {final_report}")
        except Exception as e:
            self.logger.error(f"Failed to save final report: {e}")


# 便捷函数
def create_enhanced_logger(
    log_dir: str,
    experiment_name: str,
    **kwargs
) -> EnhancedLNNLogger:
    """创建增强日志记录器的便捷函数"""
    return EnhancedLNNLogger(
        log_dir=Path(log_dir),
        experiment_name=experiment_name,
        **kwargs
    )


# 使用示例
if __name__ == "__main__":
    # 测试日志记录器
    logger = create_enhanced_logger(
        log_dir="test_logs",
        experiment_name="test_experiment",
        enable_detailed_surgery_log=True,
        enable_extreme_param_monitoring=True
    )
    
    # 模拟手术过程
    surgery_id = logger.log_surgery_start(
        step=100,
        epoch=5,
        model_state={'total_params': 1000000}
    )
    
    logger.log_surgery_kill_phase(
        surgery_id=surgery_id,
        layer_name="fc1",
        pre_kill_info={'total_neurons': 512, 'life_stats': {'mean': 2.5}},
        kill_indices=[1, 5, 10],
        kill_reason={'threshold': 2.0, 'method': 'life_based'}
    )
    
    logger.log_surgery_regrow_phase(
        surgery_id=surgery_id,
        layer_name="fc1",
        regrow_count=2,
        regrow_strategy={'method': 'random', 'life_init': 3.0},
        post_regrow_info={'total_neurons': 511}
    )
    
    logger.log_surgery_complete(
        surgery_id=surgery_id,
        final_model_state={'total_params': 999500},
        surgery_summary={'duration_ms': 150, 'net_change': -500}
    )
    
    # 完成日志记录
    logger.finalize()
    print("Enhanced logging test completed!")

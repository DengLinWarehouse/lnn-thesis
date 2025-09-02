"""
指标跟踪器

负责训练过程中的指标收集、计算和监控：
- 性能指标追踪
- 效率指标监控
- 内存使用监控
- 指标历史记录
"""
import time
import torch
import psutil
from typing import Dict, Any, List, Optional
from collections import defaultdict, deque


class MetricsTracker:
    """指标跟踪器"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化指标跟踪器
        
        参数:
            config: 训练配置
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 指标存储
        self.metrics_history: Dict[str, List[float]] = defaultdict(list)
        self.step_times: deque = deque(maxlen=100)  # 最近100步的时间
        
        # 时间追踪
        self.epoch_start_time = None
        self.step_start_time = None
        
        # 内存追踪
        self.max_memory_allocated = 0
        self.memory_snapshots = []
        
        # 性能基准
        self.baseline_metrics = {}
        
        print("指标跟踪器初始化完成")
    
    def setup(self, model: torch.nn.Module) -> None:
        """
        设置跟踪器
        
        参数:
            model: 要监控的模型
        """
        self.model = model
        
        # 重置GPU内存统计
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.empty_cache()
        
        print("指标跟踪器设置完成")
    
    def start_epoch(self) -> None:
        """开始新的epoch计时"""
        self.epoch_start_time = time.time()
        
        # 记录epoch开始时的内存状态
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            self.record_memory_snapshot('epoch_start')
    
    def end_epoch(self) -> Dict[str, float]:
        """
        结束epoch计时并返回epoch级别的指标
        
        返回:
            epoch指标字典
        """
        epoch_metrics = {}
        
        if self.epoch_start_time is not None:
            epoch_time = time.time() - self.epoch_start_time
            epoch_metrics['epoch_time_seconds'] = epoch_time
            epoch_metrics['epoch_time_minutes'] = epoch_time / 60
        
        # 内存指标
        memory_metrics = self.get_memory_metrics()
        epoch_metrics.update(memory_metrics)
        
        # 效率指标
        efficiency_metrics = self.get_efficiency_metrics()
        epoch_metrics.update(efficiency_metrics)
        
        return epoch_metrics
    
    def start_step(self) -> None:
        """开始新的step计时"""
        self.step_start_time = time.time()
        
        # GPU同步以获得准确的时间测量
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    
    def end_step(self) -> Dict[str, float]:
        """
        结束step计时并返回step级别的指标
        
        返回:
            step指标字典
        """
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        step_metrics = {}
        
        if self.step_start_time is not None:
            step_time = (time.time() - self.step_start_time) * 1000  # 转换为毫秒
            self.step_times.append(step_time)
            step_metrics['step_time_ms'] = step_time
        
        # 内存使用
        if torch.cuda.is_available():
            current_memory = torch.cuda.memory_allocated() / (1024**3)  # GB
            max_memory = torch.cuda.max_memory_allocated() / (1024**3)  # GB
            
            step_metrics['current_memory_gb'] = current_memory
            step_metrics['max_memory_gb'] = max_memory
            
            # 更新峰值内存
            self.max_memory_allocated = max(self.max_memory_allocated, max_memory)
        
        return step_metrics
    
    def record_metric(self, name: str, value: float) -> None:
        """
        记录单个指标
        
        参数:
            name: 指标名称
            value: 指标值
        """
        self.metrics_history[name].append(value)
    
    def record_metrics(self, metrics: Dict[str, float]) -> None:
        """
        批量记录指标
        
        参数:
            metrics: 指标字典
        """
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                self.record_metric(name, float(value))
    
    def get_memory_metrics(self) -> Dict[str, float]:
        """
        获取内存使用指标
        
        返回:
            内存指标字典
        """
        metrics = {}
        
        # GPU内存
        if torch.cuda.is_available():
            current_memory = torch.cuda.memory_allocated()
            peak_memory = torch.cuda.max_memory_allocated()
            
            metrics.update({
                'cuda_memory_allocated_mb': current_memory / (1024**2),
                'cuda_memory_peak_mb': peak_memory / (1024**2),
                'cuda_memory_allocated_gb': current_memory / (1024**3),
                'cuda_memory_peak_gb': peak_memory / (1024**3),
            })
        
        # 系统内存
        try:
            process = psutil.Process()
            memory_info = process.memory_info()
            
            metrics.update({
                'system_memory_rss_mb': memory_info.rss / (1024**2),
                'system_memory_vms_mb': memory_info.vms / (1024**2),
            })
        except Exception:
            pass  # psutil可能不可用
        
        return metrics
    
    def get_efficiency_metrics(self) -> Dict[str, float]:
        """
        获取效率指标
        
        返回:
            效率指标字典
        """
        metrics = {}
        
        # 步骤时间统计
        if self.step_times:
            step_times_list = list(self.step_times)
            metrics.update({
                'avg_step_time_ms': sum(step_times_list) / len(step_times_list),
                'min_step_time_ms': min(step_times_list),
                'max_step_time_ms': max(step_times_list),
                'p95_step_time_ms': sorted(step_times_list)[int(0.95 * len(step_times_list))],
            })
            
            # 计算吞吐量（假设批次大小已知）
            batch_size = self.config.get('train', {}).get('batch_size', 1)
            avg_step_time_s = metrics['avg_step_time_ms'] / 1000
            if avg_step_time_s > 0:
                metrics['throughput_samples_per_second'] = batch_size / avg_step_time_s
        
        return metrics
    
    def record_memory_snapshot(self, label: str) -> None:
        """
        记录内存快照
        
        参数:
            label: 快照标签
        """
        snapshot = {
            'label': label,
            'timestamp': time.time(),
        }
        
        if torch.cuda.is_available():
            snapshot.update({
                'cuda_allocated': torch.cuda.memory_allocated(),
                'cuda_cached': torch.cuda.memory_reserved(),
                'cuda_peak': torch.cuda.max_memory_allocated(),
            })
        
        self.memory_snapshots.append(snapshot)
    
    def get_metric_summary(self, metric_name: str) -> Dict[str, float]:
        """
        获取指标的统计摘要
        
        参数:
            metric_name: 指标名称
        
        返回:
            统计摘要
        """
        if metric_name not in self.metrics_history:
            return {}
        
        values = self.metrics_history[metric_name]
        if not values:
            return {}
        
        return {
            'count': len(values),
            'mean': sum(values) / len(values),
            'min': min(values),
            'max': max(values),
            'std': self._calculate_std(values),
            'latest': values[-1],
        }
    
    def get_all_metrics_summary(self) -> Dict[str, Dict[str, float]]:
        """
        获取所有指标的统计摘要
        
        返回:
            所有指标的摘要字典
        """
        summary = {}
        for metric_name in self.metrics_history:
            summary[metric_name] = self.get_metric_summary(metric_name)
        return summary
    
    def set_baseline(self, baseline_metrics: Dict[str, float]) -> None:
        """
        设置性能基准
        
        参数:
            baseline_metrics: 基准指标
        """
        self.baseline_metrics = baseline_metrics.copy()
        print(f"设置性能基准: {len(baseline_metrics)} 个指标")
    
    def compare_to_baseline(self, current_metrics: Dict[str, float]) -> Dict[str, float]:
        """
        与基准进行对比
        
        参数:
            current_metrics: 当前指标
        
        返回:
            对比结果（改善百分比）
        """
        comparison = {}
        
        for metric_name, current_value in current_metrics.items():
            if metric_name in self.baseline_metrics:
                baseline_value = self.baseline_metrics[metric_name]
                if baseline_value != 0:
                    improvement = (current_value - baseline_value) / abs(baseline_value) * 100
                    comparison[f'{metric_name}_improvement_percent'] = improvement
        
        return comparison
    
    def detect_anomalies(self) -> List[str]:
        """
        检测指标异常
        
        返回:
            异常描述列表
        """
        anomalies = []
        
        # 检查内存泄漏
        if 'cuda_memory_allocated_gb' in self.metrics_history:
            memory_values = self.metrics_history['cuda_memory_allocated_gb']
            if len(memory_values) > 10:
                recent_avg = sum(memory_values[-5:]) / 5
                early_avg = sum(memory_values[:5]) / 5
                if recent_avg > early_avg * 1.5:  # 增长50%以上
                    anomalies.append("疑似GPU内存泄漏")
        
        # 检查性能下降
        if 'step_time_ms' in self.metrics_history:
            step_times = self.metrics_history['step_time_ms']
            if len(step_times) > 20:
                recent_avg = sum(step_times[-10:]) / 10
                early_avg = sum(step_times[:10]) / 10
                if recent_avg > early_avg * 1.3:  # 增长30%以上
                    anomalies.append("训练速度明显下降")
        
        return anomalies
    
    def _calculate_std(self, values: List[float]) -> float:
        """计算标准差"""
        if len(values) < 2:
            return 0.0
        
        mean = sum(values) / len(values)
        variance = sum((x - mean) ** 2 for x in values) / (len(values) - 1)
        return variance ** 0.5
    
    def reset(self) -> None:
        """重置所有指标"""
        self.metrics_history.clear()
        self.step_times.clear()
        self.memory_snapshots.clear()
        self.max_memory_allocated = 0
        
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        
        print("指标跟踪器已重置")

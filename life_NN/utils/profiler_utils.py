"""
性能分析工具模块

提供训练过程中的性能监控和分析功能，替代原common.profiler模块。
"""

import time
import torch
from typing import Dict, Any, Optional
from contextlib import contextmanager

# 可选导入psutil
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False


class StepStats:
    """训练步骤统计信息"""
    
    def __init__(self):
        self.step_time = 0.0
        self.forward_time = 0.0
        self.backward_time = 0.0
        self.memory_used = 0.0
        self.gpu_memory_used = 0.0


@contextmanager
def step_timer():
    """
    训练步骤计时器上下文管理器
    
    Usage:
        with step_timer() as timer:
            # 训练代码
            pass
        print(f"Step time: {timer.elapsed:.4f}s")
    """
    class Timer:
        def __init__(self):
            self.start_time = time.time()
            self.elapsed = 0.0
            self.ms = 0.0
            self.max_cuda_mem = 0
            
            # 记录初始GPU内存
            if torch.cuda.is_available():
                self.initial_cuda_mem = torch.cuda.memory_allocated()
            else:
                self.initial_cuda_mem = 0
        
        def stop(self):
            self.elapsed = time.time() - self.start_time
            self.ms = self.elapsed * 1000.0  # 转换为毫秒
            
            # 记录峰值GPU内存
            if torch.cuda.is_available():
                self.max_cuda_mem = torch.cuda.max_memory_allocated()
                torch.cuda.reset_peak_memory_stats()  # 重置峰值统计
            else:
                self.max_cuda_mem = 0
    
    timer = Timer()
    try:
        yield timer
    finally:
        timer.stop()


class ProfilerManager:
    """性能分析管理器"""
    
    def __init__(self):
        self.stats_history = []
        self.current_stats = None
        
    def start_profiling(self) -> None:
        """开始性能分析"""
        self.current_stats = StepStats()
        self.current_stats.start_time = time.time()
        
    def stop_profiling(self) -> StepStats:
        """停止性能分析并返回统计信息"""
        if self.current_stats is None:
            raise RuntimeError("Profiling not started")
            
        self.current_stats.step_time = time.time() - self.current_stats.start_time
        self.current_stats.memory_used = self.get_memory_usage()
        
        if torch.cuda.is_available():
            self.current_stats.gpu_memory_used = torch.cuda.memory_allocated() / 1024**2  # MB
            
        self.stats_history.append(self.current_stats)
        stats = self.current_stats
        self.current_stats = None
        
        return stats
        
    def get_memory_usage(self) -> float:
        """
        获取当前内存使用情况
        
        Returns:
            float: 内存使用量 (MB)
        """
        if not HAS_PSUTIL:
            return 0.0  # 如果没有psutil，返回0
            
        process = psutil.Process()
        memory_info = process.memory_info()
        return memory_info.rss / 1024**2  # Convert to MB
        
    def get_average_stats(self, last_n: Optional[int] = None) -> Dict[str, float]:
        """
        获取平均统计信息
        
        Args:
            last_n: 计算最近N个步骤的平均值，None表示所有步骤
            
        Returns:
            Dict[str, float]: 平均统计信息
        """
        if not self.stats_history:
            return {}
            
        stats_to_analyze = self.stats_history[-last_n:] if last_n else self.stats_history
        
        avg_stats = {
            'avg_step_time': sum(s.step_time for s in stats_to_analyze) / len(stats_to_analyze),
            'avg_memory_used': sum(s.memory_used for s in stats_to_analyze) / len(stats_to_analyze),
        }
        
        if torch.cuda.is_available():
            avg_stats['avg_gpu_memory_used'] = sum(s.gpu_memory_used for s in stats_to_analyze) / len(stats_to_analyze)
            
        return avg_stats
        
    def reset_stats(self) -> None:
        """重置统计历史"""
        self.stats_history = []
        self.current_stats = None

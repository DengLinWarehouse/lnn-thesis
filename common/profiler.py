"""
轻量级计时器和CUDA内存统计工具

这个模块提供了简单而实用的性能监控工具：
- 计时器：测量训练步骤的执行时间
- 内存监控：跟踪GPU内存使用情况
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Iterator

import torch


@dataclass
class StepStats:
    """
    训练步骤的性能统计信息
    
    属性:
        ms: 执行时间（毫秒）
        max_cuda_mem: 峰值GPU内存使用量（字节）
    """
    ms: float           # 执行时间（毫秒）
    max_cuda_mem: int   # 峰值GPU内存使用量（字节）


@contextlib.contextmanager
def step_timer() -> Iterator[StepStats]:
    """
    上下文管理器，用于计时训练步骤并查询峰值CUDA内存使用量
    
    这个函数使用Python的with语句来自动管理计时和内存监控。
    在进入with块时开始计时和重置内存统计，退出时记录结果。
    
    使用示例:
        with step_timer() as stats:
            # 这里放训练代码
            loss.backward()
            optimizer.step()
        print(f"耗时: {stats.ms:.2f}ms, 峰值内存: {stats.max_cuda_mem}")
    
    返回:
        StepStats: 包含执行时间和峰值内存使用量的对象
    """
    # 如果GPU可用，重置内存统计并同步GPU操作
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()  # 重置峰值内存统计
        torch.cuda.synchronize()              # 等待所有GPU操作完成
    # 记录开始时间
    t0 = time.perf_counter()
    # 初始化统计对象
    stats = StepStats(ms=0.0, max_cuda_mem=0)
    try:
        # 返回统计对象供用户使用
        yield stats
    finally:
        # 无论是否发生异常，都要记录统计信息
        if torch.cuda.is_available():
            torch.cuda.synchronize()  # 等待GPU操作完成
            # 获取峰值内存使用量
            stats.max_cuda_mem = int(torch.cuda.max_memory_allocated())
        # 记录结束时间并计算耗时
        t1 = time.perf_counter()
        stats.ms = (t1 - t0) * 1000.0  # 转换为毫秒



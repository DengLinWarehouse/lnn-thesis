"""
Lightweight timers and CUDA memory stats helpers.
"""
from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from typing import Iterator

import torch


@dataclass
class StepStats:
    ms: float
    max_cuda_mem: int


@contextlib.contextmanager
def step_timer() -> Iterator[StepStats]:
    """Context manager to time a training step and query peak CUDA memory.

    Example:
        with step_timer() as stats:
            ... training code ...
        print(stats.ms, stats.max_cuda_mem)
    """
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    stats = StepStats(ms=0.0, max_cuda_mem=0)
    try:
        yield stats
    finally:
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            stats.max_cuda_mem = int(torch.cuda.max_memory_allocated())
        t1 = time.perf_counter()
        stats.ms = (t1 - t0) * 1000.0



# -*- coding: utf-8 -*-
"""工具模块"""

from .visualization import (
    plot_training_curves, 
    plot_confusion_matrix,
    ExperimentVisualizer,
    generate_comparison_report_visualizations
)
from .metrics import compute_metrics
from .experiment_logger import (
    ExperimentLogger, 
    ComparisonReportGenerator, 
    create_logger
)
from .early_stopping import EarlyStopping

# 新的实验记录系统
from .experiment_recorder import (
    ExperimentRecorder,
    EpochMetrics,
    ExperimentSummary,
    compare_experiments,
)

__all__ = [
    # 可视化
    'plot_training_curves', 
    'plot_confusion_matrix',
    'ExperimentVisualizer',
    'generate_comparison_report_visualizations',
    # 指标
    'compute_metrics',
    # 日志（旧版）
    'ExperimentLogger',
    'ComparisonReportGenerator',
    'create_logger',
    # 早停
    'EarlyStopping',
    # 新的实验记录系统
    'ExperimentRecorder',
    'EpochMetrics',
    'ExperimentSummary',
    'compare_experiments',
]

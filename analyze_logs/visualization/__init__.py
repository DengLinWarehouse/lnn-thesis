"""
可视化模块

包含训练结果的可视化功能：
- training_plots: 训练曲线和基础性能图表
- lnn_plots: LNN特有的结构变化图表
- comparison_plots: LNN与经典NN的对比图表
"""

from .training_plots import plot_training_curves, plot_validation_metrics, plot_loss_curves
from .lnn_plots import plot_lnn_stats, plot_neuron_changes, plot_life_statistics
from .comparison_plots import plot_model_comparison, plot_efficiency_comparison

__all__ = [
    'plot_training_curves', 'plot_validation_metrics', 'plot_loss_curves',
    'plot_lnn_stats', 'plot_neuron_changes', 'plot_life_statistics',
    'plot_model_comparison', 'plot_efficiency_comparison'
]

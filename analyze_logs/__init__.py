"""
训练日志分析和可视化工具包

这个包是项目的核心分析工具，用于处理和分析生命神经网络（LNN）和经典神经网络的训练日志。
提供了完整的实验数据管理、分析和可视化功能。

主要模块：
- core: 核心数据处理功能（日志加载、配置推断、元数据提取）
- analysis: 数据分析功能（性能分析、LNN特有分析、多种子聚合）
- storage: 数据存储管理（CSV管理、备份处理）
- visualization: 可视化功能（训练曲线、LNN结构图、对比图）

使用方式：
```python
from analyze_logs import analyze_and_plot, analyze_multiple_experiments

# 单一实验分析
analyze_and_plot("path/to/lnn_log.json", "path/to/classic_log.json")

# 批量实验分析
analyze_multiple_experiments(["life_NN/experiments/*/logs/*.json"])
```

命令行使用：
```bash
python -m analyze_logs                    # 默认模式
python -m analyze_logs --batch           # 批量分析
python -m analyze_logs --single          # 单一实验
python -m analyze_logs --aggregate-seeds # 种子聚合
```
"""

from .core.log_loader import load_log_data
from .core.config_inference import load_config_from_path
from .core.metadata_extractor import extract_experiment_metadata

from .analysis.performance_analyzer import analyze_training_results
from .analysis.lnn_analyzer import analyze_lnn_stats
from .analysis.aggregator import aggregate_seeds

from .storage.csv_manager import save_to_historical_csv
from .visualization.training_plots import plot_training_curves
from .visualization.lnn_plots import plot_lnn_stats

# 主要接口函数
def analyze_and_plot(lnn_log_path, classic_log_path=None, save_csv=True):
    """
    分析并绘制训练日志的主要接口函数
    
    参数:
        lnn_log_path: LNN训练日志路径
        classic_log_path: 经典NN训练日志路径（可选）
        save_csv: 是否保存结果到CSV文件
    """
    from .main_analyzer import analyze_and_plot as _analyze_and_plot
    return _analyze_and_plot(lnn_log_path, classic_log_path, save_csv)


def analyze_multiple_experiments(base_patterns, save_csv=True):
    """
    批量分析多个实验的接口函数
    
    参数:
        base_patterns: 基础路径模式列表
        save_csv: 是否保存到CSV
    """
    from .main_analyzer import analyze_multiple_experiments as _analyze_multiple
    return _analyze_multiple(base_patterns, save_csv)


__all__ = [
    # 核心功能
    'load_log_data',
    'load_config_from_path', 
    'extract_experiment_metadata',
    # 分析功能
    'analyze_training_results',
    'analyze_lnn_stats',
    'aggregate_seeds',
    # 存储功能
    'save_to_historical_csv',
    # 可视化功能
    'plot_training_curves',
    'plot_lnn_stats',
    # 主接口
    'analyze_and_plot',
    'analyze_multiple_experiments',
]

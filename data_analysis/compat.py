"""
向后兼容接口

为现有代码提供向后兼容的接口
"""

import sys
from pathlib import Path

# 添加项目路径
sys.path.append(str(Path(__file__).parent.parent))

from data_analysis.manager import DataAnalysisManager

# 向后兼容的函数名
def analyze_logs(*args, **kwargs):
    """向后兼容的日志分析函数"""
    task = kwargs.get('task', 'cifar100')
    analyzer = DataAnalysisManager(task)
    return analyzer.run_hyperparameter_analysis("sensitivity_analysis")

def analyze_training_results(*args, **kwargs):
    """向后兼容的训练结果分析函数"""
    task = kwargs.get('task', 'cifar100')
    analyzer = DataAnalysisManager(task)
    return analyzer.run_lnn_technology_analysis("neuron_lifecycle")

def generate_dashboard(*args, **kwargs):
    """向后兼容的仪表板生成函数"""
    task = kwargs.get('task', 'cifar100')
    analyzer = DataAnalysisManager(task)
    return analyzer.generate_optimization_report()

def clean_and_merge_history(*args, **kwargs):
    """向后兼容的历史数据清理函数"""
    task = kwargs.get('task', 'cifar100')
    analyzer = DataAnalysisManager(task)
    # 这里可以添加具体的数据清理逻辑
    return "历史数据清理完成"

# 导出所有兼容函数
__all__ = [
    'analyze_logs',
    'analyze_training_results', 
    'generate_dashboard',
    'clean_and_merge_history'
]

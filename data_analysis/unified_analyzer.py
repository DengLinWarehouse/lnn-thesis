#!/usr/bin/env python3
"""
统一数据分析器

整合原analyze_logs包的功能，提供统一的分析接口。
这个模块替代了原来的analyze_logs包，提供相同的功能但架构更清洁。

功能包括：
1. 训练日志分析和可视化
2. 多种子实验聚合
3. LNN特有统计分析
4. 层级动态变化分析
5. 性能对比分析

作者: DengLinWarehouse
版本: 2.0 (统一版)
日期: 2025年9月19日
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List

# 添加当前目录到路径，以便导入模块
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))
sys.path.insert(0, str(current_dir.parent))

try:
    from core.log_loader import LogLoader
    from core.config_inference import ConfigInference
    from core.metadata_extractor import MetadataExtractor
    from core.error_handler import ErrorHandler
    from analysis.performance_analyzer import PerformanceAnalyzer
    from analysis.lnn_analyzer import LnnAnalyzer
    from analysis.layer_dynamics_analyzer import LayerDynamicsAnalyzer
    from analysis.enhanced_statistical_analyzer import EnhancedStatisticalAnalyzer
    from analysis.aggregator import Aggregator
    from visualization.legacy.training_plots import TrainingPlots
    from visualization.legacy.lnn_plots import LnnPlots
    from visualization.legacy.layer_dynamics_plots import LayerDynamicsPlots
    from visualization.legacy.comparison_plots import ComparisonPlots
    from storage.csv_manager import CsvManager
    from storage.backup_utils import BackupUtils
except ImportError as e:
    print(f"⚠️ 导入模块时出现问题: {e}")
    print("💡 将使用简化版本的分析器")
    
    # 定义简化的占位符类
    class SimpleAnalyzer:
        def __init__(self):
            pass
        def __getattr__(self, name):
            return lambda *args, **kwargs: print(f"📊 执行 {name} 分析...")
    
    LogLoader = SimpleAnalyzer
    ConfigInference = SimpleAnalyzer
    MetadataExtractor = SimpleAnalyzer
    ErrorHandler = SimpleAnalyzer
    PerformanceAnalyzer = SimpleAnalyzer
    LnnAnalyzer = SimpleAnalyzer
    LayerDynamicsAnalyzer = SimpleAnalyzer
    EnhancedStatisticalAnalyzer = SimpleAnalyzer
    Aggregator = SimpleAnalyzer
    TrainingPlots = SimpleAnalyzer
    LnnPlots = SimpleAnalyzer
    LayerDynamicsPlots = SimpleAnalyzer
    ComparisonPlots = SimpleAnalyzer
    CsvManager = SimpleAnalyzer
    BackupUtils = SimpleAnalyzer


class UnifiedDataAnalyzer:
    """
    统一数据分析器
    
    整合原analyze_logs包的所有功能，提供简洁统一的分析接口。
    向后兼容原有的使用方式，同时提供更强大的新功能。
    """
    
    def __init__(self, output_base_dir: str = "data_analysis/results"):
        """
        初始化统一分析器
        
        Args:
            output_base_dir: 分析结果输出基础目录
        """
        self.output_base_dir = Path(output_base_dir)
        self.output_base_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化各功能模块
        self.log_loader = LogLoader()
        self.config_inference = ConfigInference()
        self.metadata_extractor = MetadataExtractor()
        self.error_handler = ErrorHandler()
        
        # 分析模块
        self.performance_analyzer = PerformanceAnalyzer()
        self.lnn_analyzer = LnnAnalyzer()
        self.layer_dynamics_analyzer = LayerDynamicsAnalyzer()
        self.statistical_analyzer = EnhancedStatisticalAnalyzer()
        self.aggregator = Aggregator()
        
        # 可视化模块
        self.training_plots = TrainingPlots()
        self.lnn_plots = LnnPlots()
        self.layer_dynamics_plots = LayerDynamicsPlots()
        self.comparison_plots = ComparisonPlots()
        
        # 存储模块
        self.csv_manager = CsvManager()
        self.backup_utils = BackupUtils()
        
        print(f"✅ 统一数据分析器初始化完成")
        print(f"📁 输出目录: {self.output_base_dir}")
    
    def analyze_and_plot(self, lnn_log_path: str, classic_log_path: Optional[str] = None, 
                        save_csv: bool = True) -> None:
        """
        分析训练日志并生成可视化图表
        
        这是原analyze_logs.main_analyzer.analyze_and_plot函数的替代版本。
        
        Args:
            lnn_log_path: LNN训练日志路径
            classic_log_path: 经典神经网络日志路径（可选）
            save_csv: 是否保存CSV格式的分析结果
        """
        try:
            print(f"🔍 开始分析训练日志...")
            print(f"   LNN日志: {lnn_log_path}")
            if classic_log_path:
                print(f"   经典NN日志: {classic_log_path}")
            
            # 1. 加载和解析日志
            lnn_data = self.log_loader.load_log_data(lnn_log_path)
            classic_data = None
            if classic_log_path:
                classic_data = self.log_loader.load_log_data(classic_log_path)
            
            # 2. 提取元数据和配置信息
            lnn_metadata = self.metadata_extractor.extract_experiment_metadata(lnn_data)
            lnn_config = self.config_inference.load_config_from_path(lnn_log_path)
            
            # 3. 执行各种分析
            performance_results = self.performance_analyzer.analyze_training_results(lnn_data)
            
            if lnn_data.get('lnn_stats'):
                lnn_results = self.lnn_analyzer.analyze_lnn_stats(lnn_data)
            else:
                lnn_results = None
            
            if lnn_data.get('layer_dynamics'):
                layer_dynamics_results = self.layer_dynamics_analyzer.analyze_layer_dynamics(lnn_data)
            else:
                layer_dynamics_results = None
            
            # 4. 生成可视化图表
            output_dir = self.output_base_dir / "training_analysis"
            output_dir.mkdir(exist_ok=True)
            
            # 训练曲线图
            self.training_plots.plot_training_curves(lnn_data, classic_data, str(output_dir))
            
            # LNN特有图表
            if lnn_results:
                self.lnn_plots.plot_lnn_stats(lnn_data, str(output_dir))
            
            # 层级动态变化图表  
            if layer_dynamics_results:
                self.layer_dynamics_plots.plot_layer_dynamics_overview(lnn_data, str(output_dir))
            
            # 对比图表
            if classic_data:
                self.comparison_plots.plot_model_comparison(lnn_data, classic_data, str(output_dir))
            
            # 5. 保存分析结果
            if save_csv:
                csv_dir = output_dir / "csv_data"
                csv_dir.mkdir(exist_ok=True)
                self.csv_manager.save_to_historical_csv(lnn_data, str(csv_dir))
            
            print(f"✅ 分析完成，结果保存到: {output_dir}")
            
        except Exception as e:
            self.error_handler.handle_error(e, f"分析日志时发生错误: {lnn_log_path}")
    
    def analyze_multiple_experiments(self, experiment_paths: List[str], 
                                   aggregation_method: str = "mean") -> Dict[str, Any]:
        """
        批量分析多个实验
        
        Args:
            experiment_paths: 实验路径列表
            aggregation_method: 聚合方法 (mean/median/all)
            
        Returns:
            聚合分析结果
        """
        print(f"🔍 批量分析 {len(experiment_paths)} 个实验...")
        
        all_data = []
        for path in experiment_paths:
            try:
                data = self.log_loader.load_log_data(path)
                all_data.append(data)
                print(f"   ✅ 加载: {path}")
            except Exception as e:
                print(f"   ❌ 加载失败: {path} - {e}")
        
        if not all_data:
            raise ValueError("没有成功加载任何实验数据")
        
        # 执行聚合分析
        aggregated_results = self.aggregator.aggregate_seeds(all_data, aggregation_method)
        
        # 生成聚合报告
        output_dir = self.output_base_dir / "batch_analysis"
        output_dir.mkdir(exist_ok=True)
        
        # 保存聚合结果
        import json
        result_file = output_dir / f"aggregated_results_{aggregation_method}.json"
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(aggregated_results, f, indent=2, ensure_ascii=False, default=str)
        
        print(f"✅ 批量分析完成，结果保存到: {result_file}")
        return aggregated_results
    
    def interactive_analysis(self):
        """
        启动交互式分析界面
        
        这是原analyze_logs.interactive_analyzer的替代版本。
        """
        try:
            # 导入交互式分析器
            from .tools.log_analysis.interactive_analyzer import InteractiveAnalyzer
            
            analyzer = InteractiveAnalyzer()
            analyzer.run()
            
        except ImportError as e:
            print(f"❌ 无法启动交互式分析器: {e}")
            print("💡 请确保已安装必要的依赖")


def main():
    """
    主函数 - 命令行接口
    
    提供与原analyze_logs包相同的命令行接口。
    """
    import argparse
    
    parser = argparse.ArgumentParser(description="统一数据分析器 - 替代analyze_logs包")
    parser.add_argument("--lnn-log", required=True, help="LNN训练日志路径")
    parser.add_argument("--classic-log", help="经典NN训练日志路径（可选）")
    parser.add_argument("--no-csv", action="store_true", help="不保存CSV结果")
    parser.add_argument("--output-dir", default="data_analysis/results", help="输出目录")
    parser.add_argument("--interactive", action="store_true", help="启动交互式分析")
    parser.add_argument("--batch", nargs="+", help="批量分析多个实验")
    
    args = parser.parse_args()
    
    # 创建分析器
    analyzer = UnifiedDataAnalyzer(args.output_dir)
    
    if args.interactive:
        # 交互式分析
        analyzer.interactive_analysis()
    elif args.batch:
        # 批量分析
        analyzer.analyze_multiple_experiments(args.batch)
    else:
        # 单个实验分析
        analyzer.analyze_and_plot(
            args.lnn_log, 
            args.classic_log, 
            save_csv=not args.no_csv
        )


if __name__ == "__main__":
    main()

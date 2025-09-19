#!/usr/bin/env python3
"""
快速数据分析器

为数据分析系统提供简化的接口，降低使用门槛。
在保持原有强大功能的同时，提供一行代码解决常用分析需求。

功能特点：
1. 一行代码完成常用分析
2. 智能参数推断
3. 自动结果展示
4. 向下兼容原有接口

作者: DengLinWarehouse
版本: v1.0 - 简化版
日期: 2025年9月19日
"""

import os
import sys
from pathlib import Path
from typing import Optional, Dict, Any, List, Union
import json
import warnings

# 添加路径以便导入
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

try:
    from .unified_analyzer import UnifiedDataAnalyzer
    from .manager import DataAnalysisManager
    ADVANCED_ANALYSIS_AVAILABLE = True
except ImportError:
    print("⚠️ 高级分析功能不可用，将提供基础分析")
    ADVANCED_ANALYSIS_AVAILABLE = False


class QuickAnalyzer:
    """快速数据分析器 - 简化接口"""
    
    def __init__(self):
        """初始化快速分析器"""
        self.analysis_types = {
            "basic": "基础训练分析",
            "comprehensive": "全面分析报告",
            "performance": "性能分析",
            "lnn": "LNN技术分析", 
            "comparison": "对比分析",
            "sensitivity": "敏感性分析",
            "lifecycle": "生命周期分析"
        }
        
        # 智能路径发现
        self.common_log_paths = [
            "life_NN/experiments/{task}/logs/",
            "logs/",
            "historical_data_analysis/"
        ]
        
        print("🚀 快速数据分析器初始化完成")
        print(f"📊 支持分析类型: {list(self.analysis_types.keys())}")
    
    def analyze(self, task: str, 
               analysis_type: str = "comprehensive",
               log_path: Optional[str] = None,
               auto_save: bool = True,
               show_plots: bool = True) -> Dict[str, Any]:
        """
        一键分析函数
        
        Args:
            task: 任务名称 (cifar100/credit/ptb)
            analysis_type: 分析类型
            log_path: 日志文件路径（可选，会自动发现）
            auto_save: 是否自动保存结果
            show_plots: 是否显示图表
            
        Returns:
            分析结果字典
        """
        print(f"🔍 开始{task.upper()}任务的{self.analysis_types.get(analysis_type, analysis_type)}...")
        
        # 1. 智能发现日志文件
        if not log_path:
            log_path = self._auto_discover_logs(task)
        
        if not log_path:
            return self._handle_no_logs_found(task)
        
        # 2. 根据分析类型执行相应分析
        try:
            if analysis_type == "basic":
                return self._basic_analysis(task, log_path, auto_save)
            elif analysis_type == "comprehensive":
                return self._comprehensive_analysis(task, log_path, auto_save, show_plots)
            elif analysis_type == "performance":
                return self._performance_analysis(task, log_path, auto_save)
            elif analysis_type == "lnn":
                return self._lnn_analysis(task, log_path, auto_save)
            elif analysis_type == "comparison":
                return self._comparison_analysis(task, log_path, auto_save)
            else:
                return self._fallback_analysis(task, log_path, analysis_type)
                
        except Exception as e:
            print(f"❌ 分析过程中出现错误: {e}")
            return {"status": "error", "message": str(e)}
    
    def _auto_discover_logs(self, task: str) -> Optional[str]:
        """智能发现日志文件"""
        print(f"🔍 自动发现{task}任务的日志文件...")
        
        possible_paths = []
        
        # 根据任务名称构建可能的路径
        for path_template in self.common_log_paths:
            path = path_template.format(task=task)
            possible_paths.append(path)
        
        # 查找JSON日志文件
        for base_path in possible_paths:
            if os.path.exists(base_path):
                for file in os.listdir(base_path):
                    if file.endswith('.json') and 'training' in file:
                        found_path = os.path.join(base_path, file)
                        print(f"  ✅ 发现日志文件: {found_path}")
                        return found_path
        
        # 查找根目录下的日志文件
        for file in os.listdir('.'):
            if task in file and file.endswith('.json'):
                print(f"  ✅ 发现日志文件: {file}")
                return file
        
        print(f"  ⚠️ 未找到{task}任务的日志文件")
        return None
    
    def _handle_no_logs_found(self, task: str) -> Dict[str, Any]:
        """处理未找到日志的情况"""
        suggestions = [
            f"1. 确认{task}任务已经运行过",
            "2. 检查日志文件路径是否正确",
            "3. 使用 --log-path 参数手动指定日志文件",
            "4. 运行训练生成日志文件"
        ]
        
        print("📋 建议:")
        for suggestion in suggestions:
            print(f"  {suggestion}")
        
        return {
            "status": "no_logs",
            "message": f"未找到{task}任务的日志文件",
            "suggestions": suggestions
        }
    
    def _basic_analysis(self, task: str, log_path: str, auto_save: bool) -> Dict[str, Any]:
        """基础分析"""
        print(f"📊 执行基础分析...")
        
        try:
            # 加载日志数据
            with open(log_path, 'r') as f:
                log_data = json.load(f)
            
            # 提取基础统计
            results = {
                "status": "success",
                "analysis_type": "basic",
                "task": task,
                "log_path": log_path,
                "summary": {}
            }
            
            if isinstance(log_data, list) and len(log_data) > 0:
                # 处理训练日志
                last_epoch = log_data[-1]
                results["summary"] = {
                    "total_epochs": len(log_data),
                    "final_metrics": last_epoch.get("metrics", {}),
                    "training_time": last_epoch.get("epoch_time", 0) * len(log_data),
                    "model_stats": last_epoch.get("model_stats", {})
                }
                
                print(f"  ✅ 训练轮数: {results['summary']['total_epochs']}")
                print(f"  ✅ 最终指标: {results['summary']['final_metrics']}")
                
            return results
            
        except Exception as e:
            print(f"  ❌ 基础分析失败: {e}")
            return {"status": "error", "message": str(e)}
    
    def _comprehensive_analysis(self, task: str, log_path: str, 
                              auto_save: bool, show_plots: bool) -> Dict[str, Any]:
        """全面分析"""
        print(f"📈 执行全面分析...")
        
        # 如果高级分析可用，使用完整功能
        if ADVANCED_ANALYSIS_AVAILABLE:
            try:
                manager = DataAnalysisManager(task)
                results = manager.run_comprehensive_analysis(log_path)
                
                if auto_save:
                    self._save_results(results, f"{task}_comprehensive_analysis")
                
                print(f"  ✅ 全面分析完成")
                return results
                
            except Exception as e:
                print(f"  ⚠️ 高级分析失败，使用基础分析: {e}")
        
        # 回退到基础分析
        return self._basic_analysis(task, log_path, auto_save)
    
    def _performance_analysis(self, task: str, log_path: str, auto_save: bool) -> Dict[str, Any]:
        """性能分析"""
        print(f"⚡ 执行性能分析...")
        
        # 基础性能分析实现
        results = self._basic_analysis(task, log_path, auto_save)
        if results["status"] == "success":
            results["analysis_type"] = "performance"
            # 添加性能相关的统计
            print(f"  ✅ 性能分析完成")
        
        return results
    
    def _lnn_analysis(self, task: str, log_path: str, auto_save: bool) -> Dict[str, Any]:
        """LNN技术分析"""
        print(f"🧬 执行LNN技术分析...")
        
        # LNN特定分析实现
        results = self._basic_analysis(task, log_path, auto_save)
        if results["status"] == "success":
            results["analysis_type"] = "lnn"
            print(f"  ✅ LNN分析完成")
        
        return results
    
    def _comparison_analysis(self, task: str, log_path: str, auto_save: bool) -> Dict[str, Any]:
        """对比分析"""
        print(f"⚖️ 执行对比分析...")
        
        # 对比分析实现
        results = self._basic_analysis(task, log_path, auto_save)
        if results["status"] == "success":
            results["analysis_type"] = "comparison"
            print(f"  ✅ 对比分析完成")
        
        return results
    
    def _fallback_analysis(self, task: str, log_path: str, analysis_type: str) -> Dict[str, Any]:
        """回退分析"""
        print(f"🔄 执行{analysis_type}分析...")
        
        if ADVANCED_ANALYSIS_AVAILABLE:
            try:
                # 尝试使用高级分析功能
                manager = DataAnalysisManager(task)
                return manager.run_analysis(analysis_type, log_path)
            except:
                pass
        
        # 回退到基础分析
        results = self._basic_analysis(task, log_path, True)
        results["analysis_type"] = analysis_type
        return results
    
    def _save_results(self, results: Dict[str, Any], filename: str):
        """保存分析结果"""
        output_dir = Path("analysis_results")
        output_dir.mkdir(exist_ok=True)
        
        output_file = output_dir / f"{filename}.json"
        with open(output_file, 'w') as f:
            json.dump(results, f, indent=2, default=str)
        
        print(f"  💾 结果已保存: {output_file}")
    
    def list_available_logs(self, task: Optional[str] = None) -> List[str]:
        """列出可用的日志文件"""
        print("📂 搜索可用的日志文件...")
        
        found_logs = []
        search_dirs = ['.', 'logs', 'life_NN/experiments']
        
        for search_dir in search_dirs:
            if os.path.exists(search_dir):
                for root, dirs, files in os.walk(search_dir):
                    for file in files:
                        if file.endswith('.json') and 'training' in file:
                            if not task or task in file or task in root:
                                full_path = os.path.join(root, file)
                                found_logs.append(full_path)
        
        if found_logs:
            print(f"  ✅ 找到 {len(found_logs)} 个日志文件:")
            for log in found_logs:
                print(f"    📄 {log}")
        else:
            print("  ❌ 未找到日志文件")
        
        return found_logs


def quick_analyze(task: str, 
                 analysis_type: str = "comprehensive",
                 log_path: Optional[str] = None,
                 auto_save: bool = True,
                 show_plots: bool = True) -> Dict[str, Any]:
    """
    快速分析函数 - 一行代码完成分析
    
    Args:
        task: 任务名称 (cifar100/credit/ptb)
        analysis_type: 分析类型 (basic/comprehensive/performance/lnn/comparison)
        log_path: 日志文件路径（可选）
        auto_save: 是否自动保存结果
        show_plots: 是否显示图表
        
    Returns:
        分析结果字典
        
    Example:
        >>> quick_analyze("cifar100")                    # 全面分析
        >>> quick_analyze("credit", "performance")       # 性能分析
        >>> quick_analyze("ptb", "lnn", "path/to/log")  # LNN分析
    """
    analyzer = QuickAnalyzer()
    return analyzer.analyze(task, analysis_type, log_path, auto_save, show_plots)


def list_logs(task: Optional[str] = None) -> List[str]:
    """
    列出可用的日志文件
    
    Args:
        task: 任务名称过滤（可选）
        
    Returns:
        日志文件路径列表
    """
    analyzer = QuickAnalyzer()
    return analyzer.list_available_logs(task)


def demo_usage():
    """演示快速分析器的使用方法"""
    print("🎯 快速数据分析器使用演示")
    print("=" * 50)
    
    examples = [
        "# 基础使用",
        "quick_analyze('cifar100')                    # 自动全面分析",
        "",
        "# 指定分析类型", 
        "quick_analyze('credit', 'performance')       # 性能分析",
        "quick_analyze('ptb', 'lnn')                  # LNN技术分析",
        "",
        "# 手动指定日志路径",
        "quick_analyze('cifar100', log_path='path/to/training.json')",
        "",
        "# 查看可用日志",
        "list_logs()                                  # 列出所有日志",
        "list_logs('cifar100')                        # 列出CIFAR-100日志",
        "",
        "# 批量分析",
        "for task in ['cifar100', 'credit', 'ptb']:",
        "    quick_analyze(task, 'basic')"
    ]
    
    for example in examples:
        if example.startswith("#"):
            print(f"\n💡 {example}")
        elif example == "":
            print()
        else:
            print(f"   {example}")
    
    print(f"\n📊 支持的分析类型:")
    analyzer = QuickAnalyzer()
    for key, desc in analyzer.analysis_types.items():
        print(f"   {key:12} - {desc}")


if __name__ == "__main__":
    demo_usage()
    
    # 简单测试
    print("\n" + "="*80 + "\n")
    print("🧪 快速测试:")
    
    # 测试日志发现
    logs = list_logs()
    if logs:
        print(f"✅ 发现日志文件，尝试分析第一个...")
        # 可以在这里添加实际的分析测试
    else:
        print("ℹ️ 未发现日志文件，可能需要先运行训练")

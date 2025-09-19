#!/usr/bin/env python3
"""
生命神经网络项目核心管理器

整合训练管理、工具管理、日志管理、数据分析管理的统一接口。
消除管理器模块间的功能重叠，提供简洁高效的管理体验。

作者: DengLinWarehouse
版本: v1.0 - 管理器整合版
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

from .training_module import TrainingModule
from .analysis_module import AnalysisModule  
from .monitoring_module import MonitoringModule


class CoreManager:
    """生命神经网络项目核心管理器"""
    
    def __init__(self, workspace_root: Optional[Path] = None):
        """
        初始化核心管理器
        
        Args:
            workspace_root: 工作空间根目录，默认为当前项目根目录
        """
        self.workspace_root = workspace_root or Path(__file__).parent.parent
        
        # 设置统一日志系统
        self._setup_unified_logging()
        
        # 初始化功能模块
        self.training = TrainingModule(self.workspace_root, self.logger)
        self.analysis = AnalysisModule(self.workspace_root, self.logger)
        self.monitoring = MonitoringModule(self.workspace_root, self.logger)
        
        self.logger.info("🚀 核心管理器初始化完成")
    
    def _setup_unified_logging(self):
        """设置统一的日志系统"""
        log_dir = self.workspace_root / "logs"
        log_dir.mkdir(exist_ok=True)
        
        log_file = log_dir / f"core_manager_{datetime.now().strftime('%Y%m%d')}.log"
        
        # 配置日志格式
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger("CoreManager")
    
    # === 训练管理接口 ===
    
    def list_available_tasks(self) -> Dict[str, Dict]:
        """列出可用的训练任务"""
        return self.training.list_available_tasks()
    
    def start_training(self, task_type: str, mode: str = "balanced", 
                      custom_params: Optional[Dict] = None, 
                      experiment_name: Optional[str] = None) -> Dict[str, Any]:
        """启动训练任务"""
        return self.training.start_training(task_type, mode, custom_params, experiment_name)
    
    def stop_training(self, experiment_name: str, task_type: str) -> Dict[str, Any]:
        """停止训练任务"""
        return self.training.stop_training(experiment_name, task_type)
    
    def get_training_status(self, experiment_name: Optional[str] = None) -> Dict[str, Any]:
        """获取训练状态"""
        return self.training.get_training_status(experiment_name)
    
    # === 分析管理接口 ===
    
    def run_data_analysis(self, task_type: str, analysis_type: str, 
                         sessions: Optional[List[str]] = None, **kwargs) -> str:
        """运行数据分析"""
        return self.analysis.run_data_analysis(task_type, analysis_type, sessions, **kwargs)
    
    def run_log_analysis(self, mode: str = "interactive", 
                        log_files: Optional[List[str]] = None,
                        output_dir: Optional[str] = None, **kwargs) -> Dict[str, Any]:
        """运行日志分析"""
        return self.analysis.run_log_analysis(mode, log_files, output_dir, **kwargs)
    
    def generate_comprehensive_report(self, task_type: str, 
                                    output_dir: Optional[str] = None) -> Dict[str, Any]:
        """生成综合分析报告"""
        return self.analysis.generate_comprehensive_report(task_type, output_dir)
    
    # === 监控管理接口 ===
    
    def monitor_training_progress(self, experiment_name: str, task_type: str) -> Dict[str, Any]:
        """监控训练进度"""
        return self.monitoring.monitor_training_progress(experiment_name, task_type)
    
    def find_training_logs(self, task_type: Optional[str] = None, 
                          limit: int = 10) -> List[Dict[str, str]]:
        """查找训练日志"""
        return self.monitoring.find_training_logs(task_type, limit)
    
    def cleanup_experiments(self, older_than_days: int = 30, 
                           keep_best: bool = True) -> Dict[str, Any]:
        """清理过期实验"""
        return self.monitoring.cleanup_experiments(older_than_days, keep_best)
    
    # === 系统管理接口 ===
    
    def get_system_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        return {
            "workspace_root": str(self.workspace_root),
            "training_status": self.training.get_system_status(),
            "analysis_status": self.analysis.get_system_status(),
            "monitoring_status": self.monitoring.get_system_status(),
            "status_check_time": datetime.now().isoformat()
        }
    
    def validate_environment(self) -> Dict[str, Any]:
        """验证整体环境"""
        self.logger.info("🔍 验证项目环境")
        
        validation_results = {
            "training": self.training.validate_environment(),
            "analysis": self.analysis.validate_environment(), 
            "monitoring": self.monitoring.validate_environment()
        }
        
        # 汇总验证结果
        all_valid = all(
            result.get("status") == "valid" 
            for result in validation_results.values()
        )
        
        return {
            "overall_status": "valid" if all_valid else "invalid",
            "modules": validation_results,
            "validation_time": datetime.now().isoformat()
        }
    
    # === 便捷工作流接口 ===
    
    def quick_experiment(self, task_type: str, mode: str = "balanced") -> Dict[str, Any]:
        """快速实验工作流：训练 + 分析"""
        self.logger.info(f"🚀 开始快速实验: {task_type} ({mode})")
        
        try:
            # 1. 启动训练
            training_result = self.start_training(task_type, mode)
            if not training_result.get("success"):
                return training_result
            
            experiment_name = training_result.get("experiment_name")
            
            # 2. 等待训练完成
            # 注意：这里简化处理，实际使用中可能需要异步监控
            
            # 3. 自动分析结果
            analysis_result = self.run_data_analysis(task_type, "report")
            
            return {
                "success": True,
                "experiment_name": experiment_name,
                "training_result": training_result,
                "analysis_result": analysis_result,
                "workflow": "completed"
            }
            
        except Exception as e:
            self.logger.error(f"❌ 快速实验失败: {str(e)}")
            return {
                "success": False,
                "error": str(e),
                "workflow": "failed"
            }
    
    def batch_experiment(self, experiments: List[Dict[str, Any]]) -> Dict[str, Any]:
        """批量实验工作流"""
        self.logger.info(f"🔄 开始批量实验: {len(experiments)} 个任务")
        
        results = []
        for i, exp_config in enumerate(experiments):
            self.logger.info(f"⏳ 执行实验 {i+1}/{len(experiments)}")
            
            task_type = exp_config["task_type"]
            mode = exp_config.get("mode", "balanced")
            
            result = self.quick_experiment(task_type, mode)
            results.append({
                "experiment_id": i+1,
                "config": exp_config,
                "result": result
            })
            
            if not result.get("success"):
                self.logger.warning(f"⚠️ 实验 {i+1} 失败，继续下一个")
        
        # 生成批量报告
        successful_count = sum(1 for r in results if r["result"].get("success"))
        
        return {
            "total_experiments": len(experiments),
            "successful_experiments": successful_count,
            "success_rate": successful_count / len(experiments),
            "results": results,
            "batch_completed_time": datetime.now().isoformat()
        }


def main():
    """命令行入口函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="生命神经网络项目核心管理器")
    
    # 训练相关命令
    parser.add_argument("--start-training", help="启动训练 (格式: task_type:mode)")
    parser.add_argument("--stop-training", help="停止训练 (格式: task_type/experiment_name)")
    parser.add_argument("--list-tasks", action="store_true", help="列出可用任务")
    parser.add_argument("--training-status", help="查看训练状态 (可选: experiment_name)")
    
    # 分析相关命令
    parser.add_argument("--run-analysis", help="运行分析 (格式: task_type:analysis_type)")
    parser.add_argument("--log-analysis", help="运行日志分析 (模式: interactive/batch)")
    parser.add_argument("--generate-report", help="生成报告 (任务类型)")
    
    # 监控相关命令
    parser.add_argument("--monitor", help="监控进度 (格式: task_type/experiment_name)")
    parser.add_argument("--find-logs", help="查找日志 (可选: task_type)")
    parser.add_argument("--cleanup", action="store_true", help="清理过期实验")
    
    # 系统相关命令
    parser.add_argument("--status", action="store_true", help="查看系统状态")
    parser.add_argument("--validate", action="store_true", help="验证环境")
    
    # 工作流命令
    parser.add_argument("--quick-experiment", help="快速实验 (格式: task_type:mode)")
    
    args = parser.parse_args()
    
    # 初始化管理器
    manager = CoreManager()
    
    if args.start_training:
        task_type, mode = args.start_training.split(':')
        result = manager.start_training(task_type, mode)
        print(f"🚀 训练启动结果: {'✅ 成功' if result['success'] else '❌ 失败'}")
        if result['success']:
            print(f"  实验名称: {result.get('experiment_name', 'N/A')}")
        else:
            print(f"  错误: {result.get('error', '未知错误')}")
    
    elif args.list_tasks:
        tasks = manager.list_available_tasks()
        print("🎯 可用训练任务:")
        for task_id, task_info in tasks.items():
            print(f"  • {task_id}: {task_info.get('name', task_id)}")
    
    elif args.status:
        status = manager.get_system_status()
        print("📊 系统状态:")
        print(f"  工作空间: {status['workspace_root']}")
        print(f"  状态检查时间: {status['status_check_time']}")
    
    elif args.validate:
        validation = manager.validate_environment()
        print(f"🔍 环境验证: {'✅ 有效' if validation['overall_status'] == 'valid' else '❌ 无效'}")
        
    elif args.quick_experiment:
        task_type, mode = args.quick_experiment.split(':')
        result = manager.quick_experiment(task_type, mode)
        print(f"⚡ 快速实验: {'✅ 完成' if result['success'] else '❌ 失败'}")
        if result['success']:
            print(f"  实验名称: {result.get('experiment_name', 'N/A')}")
        else:
            print(f"  错误: {result.get('error', '未知错误')}")
    
    else:
        print("使用 --help 查看可用选项")


if __name__ == "__main__":
    main()

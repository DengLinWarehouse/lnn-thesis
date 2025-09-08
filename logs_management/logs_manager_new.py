#!/usr/bin/env python3
"""
日志管理器主类（重构版）

规范化训练日志的格式、保存路径和管理机制。
提供统一的日志记录、读取、分析和清理功能。

这是原logs_manager.py的重构版本，功能被拆分到多个专门的模块中。
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Union, Tuple

from .log_finder import LogFinder
from .log_parser import LogParser
from .log_archiver import LogArchiver
from .log_saver import LogSaver
from .log_reporter import LogReporter


class LogsManager:
    """统一日志管理器（重构版）"""
    
    # 标准日志字段定义（保持兼容性）
    STANDARD_FIELDS = {
        "required": [
            "epoch", "step", "loss", "timestamp"
        ],
        "optional": [
            "accuracy", "val_accuracy", "learning_rate", 
            "train_time", "memory_usage"
        ],
        "lnn_specific": [
            "lnn_stats", "layer_dynamics", "surgery_events"
        ],
        "accuracy_guidance": [
            "sensitivity_analysis", "accuracy_guidance_stats", 
            "weight_evolution"
        ]
    }
    
    # 日志格式版本
    LOG_FORMAT_VERSION = "v2.0"
    
    def __init__(self, workspace_root: Optional[Path] = None):
        """
        初始化日志管理器
        
        Args:
            workspace_root: 工作空间根目录
        """
        self.workspace_root = workspace_root or Path(__file__).parent.parent
        
        # 设置日志系统
        self._setup_system_logging()
        
        # 初始化各个组件
        self.finder = LogFinder(self.workspace_root, self.logger)
        self.parser = LogParser(self.workspace_root, self.logger)
        self.archiver = LogArchiver(self.workspace_root, self.logger)
        self.saver = LogSaver(self.workspace_root, self.logger)
        self.reporter = LogReporter(self.workspace_root, self.logger)
    
    def _setup_system_logging(self):
        """设置系统日志"""
        log_dir = self.workspace_root / "logs"
        log_dir.mkdir(exist_ok=True)
        
        log_file = log_dir / f"logs_manager_{datetime.now().strftime('%Y%m%d')}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger("LogsManager")
    
    # === 日志结构管理接口 ===
    
    def create_experiment_log_structure(self, task_type: str, experiment_name: str) -> Dict[str, Path]:
        """创建实验日志目录结构"""
        return self.saver.create_experiment_log_structure(task_type, experiment_name)
    
    # === 日志验证接口 ===
    
    def validate_training_log_entry(self, log_entry: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """验证单个训练日志条目"""
        return self.finder.validate_training_log_entry(log_entry)
    
    # === 日志保存接口 ===
    
    def save_training_log(self, log_data: List[Dict[str, Any]], 
                         output_path: Union[str, Path],
                         format_type: str = "json",
                         append_mode: bool = False) -> bool:
        """保存训练日志"""
        return self.saver.save_training_log(log_data, output_path, format_type, append_mode)
    
    def create_training_log_entry(self, epoch: int, step: int, 
                                 metrics: Dict[str, Any],
                                 extra_data: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """创建标准的训练日志条目"""
        return self.saver.create_training_log_entry(epoch, step, metrics, extra_data)
    
    def save_experiment_summary(self, experiment_dir: Path,
                               training_summary: Dict[str, Any]) -> bool:
        """保存实验摘要"""
        return self.saver.save_experiment_summary(experiment_dir, training_summary)
    
    # === 日志读取接口 ===
    
    def load_training_log(self, log_file_path: Union[str, Path]) -> Optional[List[Dict[str, Any]]]:
        """加载训练日志文件"""
        return self.parser.load_training_log(log_file_path)
    
    def parse_log_metadata(self, log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """解析日志元数据"""
        return self.parser.parse_log_metadata(log_data)
    
    def extract_training_metrics(self, log_data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """提取训练指标摘要"""
        return self.parser.extract_training_metrics(log_data)
    
    # === 日志查找接口 ===
    
    def find_training_logs(self, task_type: Optional[str] = None,
                          date_range: Optional[Tuple[str, str]] = None,
                          include_archived: bool = False,
                          limit: int = 50) -> List[Dict[str, Any]]:
        """查找训练日志文件"""
        return self.finder.find_training_logs(task_type, date_range, include_archived, limit)
    
    # === 日志归档接口 ===
    
    def archive_old_logs(self, days_threshold: int = 30, 
                        compress: bool = True,
                        preserve_recent_count: int = 5) -> Dict[str, Any]:
        """归档旧的日志文件"""
        return self.archiver.archive_old_logs(days_threshold, compress, preserve_recent_count)
    
    def cleanup_temp_files(self, experiment_dir: Optional[Path] = None) -> int:
        """清理临时文件"""
        return self.archiver.cleanup_temp_files(experiment_dir)
    
    def restore_archived_log(self, archived_path: str, 
                           restore_location: Optional[str] = None) -> Dict[str, Any]:
        """恢复归档的日志文件"""
        return self.archiver.restore_archived_log(archived_path, restore_location)
    
    def list_archived_logs(self, task_type: Optional[str] = None) -> List[Dict[str, Any]]:
        """列出归档的日志文件"""
        return self.archiver.list_archived_logs(task_type)
    
    # === 日志报告接口 ===
    
    def generate_logs_report(self, output_path: Optional[str] = None) -> Dict[str, Any]:
        """生成日志系统报告"""
        return self.reporter.generate_logs_report(output_path)
    
    # === 便捷工作流接口 ===
    
    def quick_log_analysis(self, task_type: Optional[str] = None) -> Dict[str, Any]:
        """
        快速日志分析工作流
        
        Args:
            task_type: 任务类型过滤
            
        Returns:
            分析结果
        """
        self.logger.info(f"开始快速日志分析 - 任务类型: {task_type or '全部'}")
        
        analysis_result = {
            "workflow": "quick_log_analysis",
            "task_type": task_type,
            "timestamp": datetime.now().isoformat(),
            "steps": []
        }
        
        try:
            # 步骤1: 查找最新日志
            self.logger.info("步骤1: 查找最新日志文件")
            recent_logs = self.find_training_logs(task_type=task_type, limit=5)
            
            step1_result = {
                "step": "find_recent_logs",
                "success": len(recent_logs) > 0,
                "found_count": len(recent_logs),
                "logs": recent_logs[:3] if recent_logs else []
            }
            analysis_result["steps"].append(step1_result)
            
            if not recent_logs:
                analysis_result["summary"] = "没有找到相关的训练日志文件"
                return analysis_result
            
            # 步骤2: 分析最新日志
            self.logger.info("步骤2: 分析最新日志内容")
            latest_log = recent_logs[0]
            log_data = self.load_training_log(latest_log["path"])
            
            if log_data:
                metadata = self.parse_log_metadata(log_data)
                metrics = self.extract_training_metrics(log_data)
                validation = self.parser.validate_log_consistency(log_data)
                
                step2_result = {
                    "step": "analyze_latest_log",
                    "success": True,
                    "log_file": latest_log["name"],
                    "metadata": metadata,
                    "metrics": metrics,
                    "validation": validation
                }
            else:
                step2_result = {
                    "step": "analyze_latest_log",
                    "success": False,
                    "error": f"无法加载日志文件: {latest_log['path']}"
                }
            
            analysis_result["steps"].append(step2_result)
            
            # 步骤3: 生成摘要
            self.logger.info("步骤3: 生成分析摘要")
            if step2_result["success"]:
                analysis_result["summary"] = {
                    "latest_experiment": latest_log["name"],
                    "task_type": latest_log["task_type"],
                    "total_entries": metadata.get("total_entries", 0),
                    "training_progress": f"Epoch {metadata.get('end_epoch', 'N/A')}",
                    "final_metrics": {
                        "loss": metrics.get("loss", {}).get("final"),
                        "accuracy": metrics.get("accuracy", {}).get("final")
                    },
                    "log_quality": "良好" if validation.get("valid", False) else "需要检查"
                }
            else:
                analysis_result["summary"] = "日志分析失败"
            
            self.logger.info("快速日志分析完成")
            return analysis_result
            
        except Exception as e:
            error_msg = f"快速日志分析失败: {e}"
            self.logger.error(error_msg)
            analysis_result["error"] = error_msg
            return analysis_result
    
    def maintenance_workflow(self, auto_archive: bool = True,
                           cleanup_temp: bool = True) -> Dict[str, Any]:
        """
        日志维护工作流
        
        Args:
            auto_archive: 是否自动归档
            cleanup_temp: 是否清理临时文件
            
        Returns:
            维护结果
        """
        self.logger.info("开始日志维护工作流")
        
        maintenance_result = {
            "workflow": "maintenance",
            "timestamp": datetime.now().isoformat(),
            "operations": []
        }
        
        try:
            # 操作1: 清理临时文件
            if cleanup_temp:
                self.logger.info("操作1: 清理临时文件")
                cleaned_count = self.cleanup_temp_files()
                maintenance_result["operations"].append({
                    "operation": "cleanup_temp_files",
                    "success": True,
                    "cleaned_files": cleaned_count
                })
            
            # 操作2: 归档旧日志
            if auto_archive:
                self.logger.info("操作2: 归档旧日志文件")
                archive_result = self.archive_old_logs(days_threshold=30, compress=True)
                maintenance_result["operations"].append({
                    "operation": "archive_old_logs",
                    "success": len(archive_result.get("errors", [])) == 0,
                    "archived_count": len(archive_result.get("archived_files", [])),
                    "total_size_archived_mb": round(archive_result.get("total_size_archived", 0) / (1024*1024), 2),
                    "space_saved_mb": round(archive_result.get("total_size_saved", 0) / (1024*1024), 2)
                })
            
            # 操作3: 生成维护报告
            self.logger.info("操作3: 生成维护报告")
            report_path = f"./logs/maintenance_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            report_result = self.generate_logs_report(report_path)
            maintenance_result["operations"].append({
                "operation": "generate_report",
                "success": "error" not in report_result,
                "report_path": report_path
            })
            
            maintenance_result["summary"] = {
                "total_operations": len(maintenance_result["operations"]),
                "successful_operations": sum(1 for op in maintenance_result["operations"] if op["success"]),
                "maintenance_completed": True
            }
            
            self.logger.info("日志维护工作流完成")
            return maintenance_result
            
        except Exception as e:
            error_msg = f"日志维护工作流失败: {e}"
            self.logger.error(error_msg)
            maintenance_result["error"] = error_msg
            maintenance_result["summary"] = {"maintenance_completed": False}
            return maintenance_result
    
    # === 系统状态接口 ===
    
    def get_system_status(self) -> Dict[str, Any]:
        """
        获取日志系统状态
        
        Returns:
            系统状态信息
        """
        return {
            "workspace_root": str(self.workspace_root),
            "log_format_version": self.LOG_FORMAT_VERSION,
            "active_logs_count": len(self.find_training_logs(limit=100)),
            "archived_logs_count": len(self.list_archived_logs()),
            "archive_statistics": self.archiver.get_archive_statistics(),
            "status_check_time": datetime.now().isoformat()
        }


# 为了保持向后兼容，这里提供主入口函数
def main():
    """命令行入口函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="日志管理器")
    parser.add_argument("--find-logs", action="store_true", help="查找训练日志")
    parser.add_argument("--task-type", help="任务类型过滤")
    parser.add_argument("--archive", action="store_true", help="归档旧日志")
    parser.add_argument("--cleanup", action="store_true", help="清理临时文件")
    parser.add_argument("--generate-report", help="生成报告 (指定输出路径)")
    parser.add_argument("--quick-analysis", action="store_true", help="快速分析最新日志")
    parser.add_argument("--maintenance", action="store_true", help="执行维护工作流")
    
    args = parser.parse_args()
    
    # 初始化管理器
    manager = LogsManager()
    
    if args.find_logs:
        logs = manager.find_training_logs(task_type=args.task_type, limit=20)
        print(f"🔍 找到 {len(logs)} 个日志文件:")
        for log in logs[:10]:
            print(f"  • {log['name']} ({log['task_type']}, {log['size_mb']} MB)")
    
    elif args.archive:
        result = manager.archive_old_logs()
        print(f"📦 归档完成: {len(result['archived_files'])} 个文件")
        print(f"   节省空间: {result['total_size_saved']/(1024*1024):.1f} MB")
    
    elif args.cleanup:
        count = manager.cleanup_temp_files()
        print(f"🧹 清理完成: 删除了 {count} 个临时文件")
    
    elif args.generate_report:
        result = manager.generate_logs_report(args.generate_report)
        print(f"📊 报告生成完成: {args.generate_report}")
        print(f"   活跃日志: {result['summary']['total_active_logs']} 个")
        print(f"   归档日志: {result['summary']['total_archived_logs']} 个")
    
    elif args.quick_analysis:
        result = manager.quick_log_analysis(task_type=args.task_type)
        print("🚀 快速分析结果:")
        if "summary" in result and isinstance(result["summary"], dict):
            summary = result["summary"]
            print(f"  最新实验: {summary.get('latest_experiment', 'N/A')}")
            print(f"  任务类型: {summary.get('task_type', 'N/A')}")
            print(f"  训练进度: {summary.get('training_progress', 'N/A')}")
        else:
            print(f"  状态: {result.get('summary', '分析失败')}")
    
    elif args.maintenance:
        result = manager.maintenance_workflow()
        print("🔧 维护工作流结果:")
        summary = result.get("summary", {})
        print(f"  操作数量: {summary.get('total_operations', 0)}")
        print(f"  成功操作: {summary.get('successful_operations', 0)}")
        print(f"  完成状态: {'✅ 完成' if summary.get('maintenance_completed', False) else '❌ 失败'}")
    
    else:
        print("使用 --help 查看可用选项")


if __name__ == "__main__":
    main()

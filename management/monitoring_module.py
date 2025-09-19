#!/usr/bin/env python3
"""
监控管理模块

整合原logs_management的功能，提供日志和监控的统一管理。
"""

import shutil
from pathlib import Path
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple

# 导入原有组件（复用现有代码）
import sys
sys.path.append(str(Path(__file__).parent.parent))

from logs_management.log_finder import LogFinder
from logs_management.log_parser import LogParser
from logs_management.log_archiver import LogArchiver
from logs_management.log_saver import LogSaver
from logs_management.log_reporter import LogReporter


class MonitoringModule:
    """监控管理模块"""
    
    def __init__(self, workspace_root: Path, logger):
        self.workspace_root = workspace_root
        self.logger = logger
        
        # 初始化原有日志管理组件
        self.finder = LogFinder(workspace_root, logger)
        self.parser = LogParser(workspace_root, logger)
        self.archiver = LogArchiver(workspace_root, logger)
        self.saver = LogSaver(workspace_root, logger)
        self.reporter = LogReporter(workspace_root, logger)
        
        self.logger.info("📈 监控管理模块初始化完成")
    
    def monitor_training_progress(self, experiment_name: str, task_type: str) -> Dict[str, Any]:
        """监控训练进度"""
        try:
            # 查找实验日志
            experiment_dir = self.workspace_root / "life_NN" / "experiments" / task_type
            log_files = list(experiment_dir.glob(f"*{experiment_name}*/logs/*.json"))
            
            if not log_files:
                return {
                    "status": "not_found",
                    "message": f"未找到实验 {experiment_name} 的日志文件"
                }
            
            # 解析最新日志
            latest_log = max(log_files, key=lambda x: x.stat().st_mtime)
            log_data = self.parser.parse_training_log(latest_log)
            
            if not log_data:
                return {
                    "status": "no_data",
                    "message": "日志文件为空或格式错误"
                }
            
            # 提取进度信息
            latest_entry = log_data[-1] if log_data else {}
            
            return {
                "status": "running",
                "experiment_name": experiment_name,
                "task_type": task_type,
                "progress": {
                    "current_epoch": latest_entry.get("epoch", 0),
                    "current_step": latest_entry.get("step", 0),
                    "latest_metrics": {
                        "loss": latest_entry.get("loss"),
                        "accuracy": latest_entry.get("accuracy"),
                        "val_accuracy": latest_entry.get("val_accuracy")
                    },
                    "last_update": latest_entry.get("timestamp")
                },
                "log_file": str(latest_log)
            }
            
        except Exception as e:
            self.logger.error(f"❌ 监控训练进度失败: {str(e)}")
            return {
                "status": "error",
                "error": str(e)
            }
    
    def find_training_logs(self, task_type: Optional[str] = None, 
                          limit: int = 10) -> List[Dict[str, str]]:
        """查找训练日志"""
        return self.finder.find_training_logs(task_type, limit)
    
    def cleanup_experiments(self, older_than_days: int = 30, 
                           keep_best: bool = True) -> Dict[str, Any]:
        """清理过期实验"""
        try:
            cleanup_stats = {
                "total_cleaned": 0,
                "space_freed_mb": 0,
                "kept_experiments": [],
                "cleaned_experiments": []
            }
            
            cutoff_date = datetime.now() - timedelta(days=older_than_days)
            
            # 检查所有任务的实验目录
            experiments_base = self.workspace_root / "life_NN" / "experiments"
            
            for task_dir in experiments_base.iterdir():
                if not task_dir.is_dir():
                    continue
                
                for exp_dir in task_dir.iterdir():
                    if not exp_dir.is_dir():
                        continue
                    
                    # 检查实验创建时间
                    exp_time = datetime.fromtimestamp(exp_dir.stat().st_ctime)
                    
                    if exp_time < cutoff_date:
                        # 检查是否需要保留最佳实验
                        if keep_best and self._is_best_experiment(exp_dir):
                            cleanup_stats["kept_experiments"].append(str(exp_dir))
                            continue
                        
                        # 计算目录大小
                        dir_size = self._get_directory_size(exp_dir)
                        
                        # 删除实验目录
                        shutil.rmtree(exp_dir)
                        
                        cleanup_stats["total_cleaned"] += 1
                        cleanup_stats["space_freed_mb"] += dir_size / (1024 * 1024)
                        cleanup_stats["cleaned_experiments"].append(str(exp_dir))
            
            self.logger.info(f"✅ 清理完成: 删除 {cleanup_stats['total_cleaned']} 个实验")
            
            return {
                "success": True,
                "cleanup_stats": cleanup_stats,
                "cleanup_time": datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"❌ 清理实验失败: {str(e)}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def _is_best_experiment(self, exp_dir: Path) -> bool:
        """判断是否为最佳实验"""
        # 检查是否有 best_model.pth
        best_model = exp_dir / "checkpoints" / "best_model.pth"
        return best_model.exists()
    
    def _get_directory_size(self, path: Path) -> int:
        """计算目录大小"""
        total_size = 0
        for file in path.rglob('*'):
            if file.is_file():
                total_size += file.stat().st_size
        return total_size
    
    def create_experiment_log_structure(self, task_type: str, experiment_name: str) -> Dict[str, Path]:
        """创建实验日志结构"""
        return self.saver.create_experiment_log_structure(task_type, experiment_name)
    
    def archive_old_logs(self, older_than_days: int = 30) -> Dict[str, Any]:
        """归档旧日志"""
        return self.archiver.archive_old_logs(older_than_days)
    
    def generate_log_report(self, task_type: Optional[str] = None) -> Dict[str, Any]:
        """生成日志报告"""
        return self.reporter.generate_comprehensive_log_report(task_type)
    
    def get_system_status(self) -> Dict[str, Any]:
        """获取监控系统状态"""
        # 统计日志文件数量
        total_logs = len(self.find_training_logs(limit=1000))
        
        return {
            "total_log_files": total_logs,
            "finder_status": "active",
            "parser_status": "active",
            "archiver_status": "active",
            "saver_status": "active",
            "reporter_status": "active"
        }
    
    def validate_environment(self) -> Dict[str, Any]:
        """验证监控环境"""
        try:
            # 检查日志目录
            logs_dir = self.workspace_root / "logs"
            logs_exists = logs_dir.exists()
            
            # 检查实验目录
            experiments_dir = self.workspace_root / "life_NN" / "experiments"
            experiments_exists = experiments_dir.exists()
            
            # 检查日志文件数量
            log_files = self.find_training_logs(limit=100)
            has_logs = len(log_files) > 0
            
            is_valid = logs_exists and experiments_exists
            
            return {
                "status": "valid" if is_valid else "invalid",
                "details": {
                    "logs_directory": logs_exists,
                    "experiments_directory": experiments_exists,
                    "has_training_logs": has_logs,
                    "log_count": len(log_files)
                }
            }
            
        except Exception as e:
            return {
                "status": "invalid",
                "error": str(e)
            }

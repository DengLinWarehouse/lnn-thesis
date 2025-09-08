#!/usr/bin/env python3
"""
日志发现和验证模块

负责发现、扫描和验证训练日志文件。
"""

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple, Union
import logging


class LogFinder:
    """日志发现和验证器"""
    
    # 标准日志字段定义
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
    
    def __init__(self, workspace_root: Path, logger: logging.Logger):
        """
        初始化日志发现器
        
        Args:
            workspace_root: 工作空间根目录
            logger: 日志记录器
        """
        self.workspace_root = workspace_root
        self.logger = logger
    
    def find_training_logs(self, task_type: Optional[str] = None,
                          date_range: Optional[Tuple[str, str]] = None,
                          include_archived: bool = False,
                          limit: int = 50) -> List[Dict[str, Any]]:
        """
        查找训练日志文件
        
        Args:
            task_type: 任务类型过滤
            date_range: 日期范围过滤 (start_date, end_date)
            include_archived: 是否包含归档日志
            limit: 返回结果数量限制
            
        Returns:
            日志文件信息列表
        """
        self.logger.info(f"开始搜索训练日志 - 任务类型: {task_type or '全部'}")
        
        log_files = []
        
        # 搜索路径
        search_paths = [
            self.workspace_root / "life_NN" / "experiments",
            self.workspace_root / "logs",
            self.workspace_root / "experiments"
        ]
        
        # 如果包含归档日志，添加归档路径
        if include_archived:
            search_paths.extend([
                self.workspace_root / "archived_logs",
                self.workspace_root / "backup" / "logs"
            ])
        
        # 搜索日志文件
        for search_path in search_paths:
            if search_path.exists():
                found_files = self._scan_directory_for_logs(search_path)
                log_files.extend(found_files)
        
        # 过滤和排序
        filtered_logs = self._filter_logs(
            log_files, 
            task_type=task_type,
            date_range=date_range
        )
        
        # 按修改时间排序，最新的在前
        filtered_logs.sort(key=lambda x: x.get("modified_timestamp", 0), reverse=True)
        
        self.logger.info(f"找到 {len(filtered_logs)} 个符合条件的日志文件")
        return filtered_logs[:limit]
    
    def _scan_directory_for_logs(self, directory: Path) -> List[Dict[str, Any]]:
        """扫描目录中的日志文件"""
        log_files = []
        
        # 支持的日志文件模式
        log_patterns = [
            "*.json",
            "*training_log*.json", 
            "*experiment*.json",
            "*training*.jsonl"
        ]
        
        for pattern in log_patterns:
            for file_path in directory.rglob(pattern):
                if self._is_training_log_file(file_path):
                    log_info = self._extract_file_info(file_path)
                    if log_info:
                        log_files.append(log_info)
        
        return log_files
    
    def _is_training_log_file(self, file_path: Path) -> bool:
        """判断文件是否为训练日志文件"""
        file_name = file_path.name.lower()
        
        # 排除非日志文件
        exclude_patterns = [
            "config", "summary", "readme", "index", 
            "backup", "temp", "cache"
        ]
        
        if any(pattern in file_name for pattern in exclude_patterns):
            return False
        
        # 包含训练日志关键词
        include_patterns = [
            "training", "experiment", "log", "train", 
            "results", "metrics", "history"
        ]
        
        return any(pattern in file_name for pattern in include_patterns)
    
    def _extract_file_info(self, file_path: Path) -> Optional[Dict[str, Any]]:
        """提取文件信息"""
        try:
            stat = file_path.stat()
            
            file_info = {
                "path": str(file_path),
                "name": file_path.name,
                "task_type": self._extract_task_type(file_path),
                "size_mb": round(stat.st_size / (1024 * 1024), 2),
                "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                "modified_timestamp": stat.st_mtime,
                "format": self._detect_log_format(file_path)
            }
            
            # 尝试提取日志元数据
            metadata = self._extract_log_metadata(file_path)
            if metadata:
                file_info.update(metadata)
            
            return file_info
            
        except Exception as e:
            self.logger.warning(f"无法提取文件信息 {file_path}: {e}")
            return None
    
    def _extract_task_type(self, log_file: Path) -> str:
        """从日志文件路径提取任务类型"""
        file_path_str = str(log_file).lower()
        
        if "cifar100" in file_path_str or "cifar-100" in file_path_str:
            return "cifar100"
        elif "ptb" in file_path_str or "penn" in file_path_str:
            return "ptb"
        elif "credit" in file_path_str or "fraud" in file_path_str:
            return "creditcardfraud"
        else:
            return "unknown"
    
    def _detect_log_format(self, file_path: Path) -> str:
        """检测日志文件格式"""
        if file_path.suffix == ".json":
            return "json"
        elif file_path.suffix == ".jsonl":
            return "jsonl"
        elif file_path.suffix == ".csv":
            return "csv"
        else:
            return "unknown"
    
    def _extract_log_metadata(self, log_file: Path) -> Optional[Dict[str, Any]]:
        """提取日志元数据"""
        try:
            if log_file.suffix == ".json":
                with open(log_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                if isinstance(data, list) and len(data) > 0:
                    first_entry = data[0]
                    last_entry = data[-1]
                    
                    metadata = {
                        "total_entries": len(data),
                        "start_timestamp": first_entry.get("timestamp"),
                        "end_timestamp": last_entry.get("timestamp"),
                        "has_lnn_stats": "lnn_stats" in first_entry,
                        "has_accuracy_guidance": "accuracy_guidance_stats" in first_entry,
                        "has_layer_dynamics": "layer_dynamics" in first_entry
                    }
                    
                    # 提取实验信息
                    if "experiment_name" in first_entry:
                        metadata["experiment_name"] = first_entry["experiment_name"]
                    
                    return metadata
                    
        except Exception as e:
            self.logger.debug(f"无法提取元数据 {log_file}: {e}")
        
        return None
    
    def _filter_logs(self, log_files: List[Dict[str, Any]], 
                    task_type: Optional[str] = None,
                    date_range: Optional[Tuple[str, str]] = None) -> List[Dict[str, Any]]:
        """过滤日志文件"""
        filtered = log_files
        
        # 任务类型过滤
        if task_type:
            filtered = [log for log in filtered if log.get("task_type") == task_type]
        
        # 日期范围过滤
        if date_range:
            start_date, end_date = date_range
            start_timestamp = datetime.strptime(start_date, "%Y-%m-%d").timestamp()
            end_timestamp = datetime.strptime(end_date, "%Y-%m-%d").timestamp()
            
            filtered = [
                log for log in filtered 
                if start_timestamp <= log.get("modified_timestamp", 0) <= end_timestamp
            ]
        
        return filtered
    
    def validate_training_log_entry(self, log_entry: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        验证单个训练日志条目
        
        Args:
            log_entry: 日志条目
            
        Returns:
            (是否有效, 错误信息列表)
        """
        errors = []
        
        # 检查必需字段
        for field in self.STANDARD_FIELDS["required"]:
            if field not in log_entry:
                errors.append(f"缺少必需字段: {field}")
        
        # 检查数据类型
        if "epoch" in log_entry and not isinstance(log_entry["epoch"], int):
            errors.append("epoch字段必须是整数")
        
        if "step" in log_entry and not isinstance(log_entry["step"], int):
            errors.append("step字段必须是整数")
        
        if "loss" in log_entry and not isinstance(log_entry["loss"], (int, float)):
            errors.append("loss字段必须是数值")
        
        # 检查LNN特有字段
        if "lnn_stats" in log_entry:
            lnn_errors = self._validate_lnn_stats(log_entry["lnn_stats"])
            errors.extend(lnn_errors)
        
        return len(errors) == 0, errors
    
    def _validate_lnn_stats(self, lnn_stats: Dict[str, Any]) -> List[str]:
        """验证LNN统计数据"""
        errors = []
        
        required_lnn_fields = ["total_neurons", "alive_neurons", "dead_neurons"]
        for field in required_lnn_fields:
            if field not in lnn_stats:
                errors.append(f"LNN统计缺少字段: {field}")
        
        # 检查数值合理性
        if "total_neurons" in lnn_stats and "alive_neurons" in lnn_stats:
            total = lnn_stats["total_neurons"]
            alive = lnn_stats["alive_neurons"]
            
            if total < alive:
                errors.append("总神经元数不能小于存活神经元数")
            
            if alive < 0 or total < 0:
                errors.append("神经元数量不能为负数")
        
        return errors

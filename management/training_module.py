#!/usr/bin/env python3
"""
训练管理模块

整合原training_management的功能，提供训练任务的统一管理。
"""

import subprocess
import json
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple

# 导入原有组件（复用现有代码）
import sys
sys.path.append(str(Path(__file__).parent.parent))

from training_management.task_config import TaskConfigManager
from training_management.task_executor import TaskExecutor
from training_management.task_monitor import TaskMonitor


class TrainingModule:
    """训练管理模块"""
    
    def __init__(self, workspace_root: Path, logger):
        self.workspace_root = workspace_root
        self.logger = logger
        
        # 初始化原有组件
        self.config_manager = TaskConfigManager(workspace_root, logger)
        self.executor = TaskExecutor(workspace_root, logger)
        self.monitor = TaskMonitor(workspace_root, logger)
        
        self.logger.info("📋 训练管理模块初始化完成")
    
    def list_available_tasks(self) -> Dict[str, Dict]:
        """列出可用的训练任务"""
        return self.config_manager.list_available_tasks()
    
    def start_training(self, task_type: str, mode: str = "balanced", 
                      custom_params: Optional[Dict] = None,
                      experiment_name: Optional[str] = None) -> Dict[str, Any]:
        """启动训练任务"""
        try:
            # 生成实验名称
            if experiment_name is None:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                experiment_name = f"{task_type}_{mode}_{timestamp}"
            
            # 获取配置文件路径
            config_path = self._get_config_path(task_type, mode)
            if not config_path.exists():
                return {
                    "success": False,
                    "error": f"配置文件不存在: {config_path}"
                }
            
            # 启动训练
            result = self.executor.start_training(
                str(config_path), 
                experiment_name, 
                background=True
            )
            
            if result.get("success"):
                result["experiment_name"] = experiment_name
                result["task_type"] = task_type
                result["mode"] = mode
                
                self.logger.info(f"✅ 训练任务启动成功: {experiment_name}")
            else:
                self.logger.error(f"❌ 训练任务启动失败: {result.get('error')}")
            
            return result
            
        except Exception as e:
            self.logger.error(f"❌ 启动训练时发生错误: {str(e)}")
            return {
                "success": False,
                "error": str(e)
            }
    
    def stop_training(self, experiment_name: str, task_type: str) -> Dict[str, Any]:
        """停止训练任务"""
        return self.executor.stop_training(experiment_name, task_type)
    
    def get_training_status(self, experiment_name: Optional[str] = None) -> Dict[str, Any]:
        """获取训练状态"""
        if experiment_name:
            # 获取特定实验状态
            return self.monitor.get_experiment_status(experiment_name)
        else:
            # 获取所有运行中实验状态
            return {
                "running_experiments": self.executor.get_running_experiments(),
                "status_time": datetime.now().isoformat()
            }
    
    def _get_config_path(self, task_type: str, mode: str) -> Path:
        """获取配置文件路径"""
        # 优先使用模式特定配置
        mode_config = self.workspace_root / "config" / "templates" / mode / f"{task_type}_{mode}.yaml"
        if mode_config.exists():
            return mode_config
        
        # 回退到任务默认配置
        task_config = self.workspace_root / "life_NN" / "configs" / "tasks" / f"{task_type}.yaml"
        return task_config
    
    def get_system_status(self) -> Dict[str, Any]:
        """获取训练系统状态"""
        return {
            "available_tasks": len(self.list_available_tasks()),
            "running_experiments": len(self.executor.get_running_experiments()),
            "config_manager_status": "active",
            "executor_status": "active",
            "monitor_status": "active"
        }
    
    def validate_environment(self) -> Dict[str, Any]:
        """验证训练环境"""
        try:
            # 检查配置目录
            config_dir = self.workspace_root / "life_NN" / "configs"
            config_exists = config_dir.exists()
            
            # 检查实验目录
            exp_dir = self.workspace_root / "life_NN" / "experiments"
            exp_exists = exp_dir.exists()
            
            # 检查可用任务
            tasks = self.list_available_tasks()
            task_count = len(tasks)
            
            is_valid = config_exists and exp_exists and task_count > 0
            
            return {
                "status": "valid" if is_valid else "invalid",
                "details": {
                    "config_directory": config_exists,
                    "experiment_directory": exp_exists,
                    "available_tasks": task_count
                }
            }
            
        except Exception as e:
            return {
                "status": "invalid",
                "error": str(e)
            }

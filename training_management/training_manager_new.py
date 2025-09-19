#!/usr/bin/env python3
"""
训练任务管理器主类（重构版）

提供统一的训练任务配置、启动、监控和分析管理功能。
支持生命神经网络和经典神经网络的训练任务。

这是原training_manager.py的重构版本，功能被拆分到多个专门的模块中。
"""

import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple

from .task_config import TaskConfigManager
from .task_executor import TaskExecutor
from .task_monitor import TaskMonitor


class TrainingTaskManager:
    """训练任务管理器（重构版）"""
    
    def __init__(self, workspace_root: Optional[Path] = None):
        """
        初始化训练任务管理器
        
        Args:
            workspace_root: 工作空间根目录，默认为当前文件所在的项目根目录
        """
        self.workspace_root = workspace_root or Path(__file__).parent.parent
        self.tasks_config_dir = self.workspace_root / "life_NN" / "configs" / "tasks"
        self.experiments_dir = self.workspace_root / "life_NN" / "experiments"
        
        # 配置日志
        self._setup_logging()
        
        # 初始化各个组件
        self.config_manager = TaskConfigManager(self.workspace_root, self.logger)
        self.executor = TaskExecutor(self.workspace_root, self.logger)
        self.monitor = TaskMonitor(self.workspace_root, self.logger)
    
    def _setup_logging(self):
        """配置日志系统"""
        log_dir = self.workspace_root / "logs"
        log_dir.mkdir(exist_ok=True)
        
        log_file = log_dir / f"training_manager_{datetime.now().strftime('%Y%m%d')}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger("TrainingTaskManager")
    
    # === 任务和配置管理接口 ===
    
    def list_available_tasks(self) -> Dict[str, Dict]:
        """列出所有可用的训练任务"""
        return self.config_manager.list_available_tasks()
    
    def list_available_configs(self, task_type: Optional[str] = None) -> List[Dict]:
        """列出可用的配置文件"""
        return self.config_manager.list_available_configs(task_type)
    
    def validate_config(self, config_path: str) -> Tuple[bool, List[str]]:
        """验证配置文件"""
        return self.config_manager.validate_config(config_path)
    
    def check_task_dependencies(self, task_type: str) -> Tuple[bool, List[str]]:
        """检查任务依赖"""
        return self.config_manager.check_task_dependencies(task_type)
    
    def create_config_from_template(self, task_type: str, mode: str, 
                                   custom_params: Optional[Dict] = None) -> Tuple[bool, str]:
        """从模板创建配置文件"""
        return self.config_manager.create_config_from_template(task_type, mode, custom_params)
    
    # === 训练环境和执行接口 ===
    
    def prepare_training_environment(self, task_type: str, experiment_name: str) -> Dict[str, Path]:
        """准备训练环境"""
        return self.executor.prepare_training_environment(task_type, experiment_name)
    
    def start_training(self, config_path: str, experiment_name: Optional[str] = None, 
                      background: bool = False, extra_args: Optional[List[str]] = None) -> Dict[str, Any]:
        """启动训练任务"""
        return self.executor.start_training(config_path, experiment_name, background, extra_args)
    
    def stop_training(self, experiment_name: str, task_type: str) -> Dict[str, Any]:
        """停止训练任务"""
        return self.executor.stop_training(experiment_name, task_type)
    
    def get_running_experiments(self) -> List[Dict[str, Any]]:
        """获取正在运行的实验列表"""
        return self.executor.get_running_experiments()
    
    # === 训练监控和分析接口 ===
    
    def monitor_training_progress(self, experiment_name: str, task_type: str) -> Dict[str, Any]:
        """监控训练进度"""
        return self.monitor.monitor_training_progress(experiment_name, task_type)
    
    def run_analysis(self, experiment_name: str, task_type: str, analysis_type: str = "full") -> Dict[str, Any]:
        """运行实验分析"""
        return self.monitor.run_analysis(experiment_name, task_type, analysis_type)
    
    def cleanup_experiment(self, experiment_name: str, task_type: str, keep_logs: bool = True) -> bool:
        """清理实验文件"""
        return self.monitor.cleanup_experiment(experiment_name, task_type, keep_logs)
    
    def export_experiment_summary(self, experiment_name: str, task_type: str,
                                 output_path: Optional[str] = None) -> Dict[str, Any]:
        """导出实验摘要"""
        return self.monitor.export_experiment_summary(experiment_name, task_type, output_path)
    
    # === 便捷工作流接口 ===
    
    def quick_start_workflow(self, task_type: str, mode: str = "beginner",
                           custom_params: Optional[Dict] = None) -> Dict[str, Any]:
        """
        快速启动工作流
        
        自动执行完整的训练启动流程：
        1. 检查依赖
        2. 创建配置
        3. 启动训练
        
        Args:
            task_type: 任务类型
            mode: 配置模式
            custom_params: 自定义参数
            
        Returns:
            工作流执行结果
        """
        self.logger.info(f"启动快速训练工作流 - 任务: {task_type}, 模式: {mode}")
        
        workflow_result = {
            "workflow": "quick_start",
            "task_type": task_type,
            "mode": mode,
            "timestamp": datetime.now().isoformat(),
            "steps": [],
            "success": True
        }
        
        try:
            # 步骤1: 检查依赖
            self.logger.info("步骤1: 检查任务依赖")
            deps_ok, deps_errors = self.check_task_dependencies(task_type)
            
            step1_result = {
                "step": "check_dependencies",
                "success": deps_ok,
                "errors": deps_errors
            }
            workflow_result["steps"].append(step1_result)
            
            if not deps_ok:
                workflow_result["success"] = False
                workflow_result["error"] = f"依赖检查失败: {deps_errors}"
                return workflow_result
            
            # 步骤2: 创建配置
            self.logger.info("步骤2: 创建训练配置")
            config_created, config_path = self.create_config_from_template(
                task_type, mode, custom_params
            )
            
            step2_result = {
                "step": "create_config",
                "success": config_created,
                "config_path": config_path if config_created else None
            }
            workflow_result["steps"].append(step2_result)
            
            if not config_created:
                workflow_result["success"] = False
                workflow_result["error"] = f"配置创建失败: {config_path}"
                return workflow_result
            
            # 步骤3: 启动训练
            self.logger.info("步骤3: 启动训练任务")
            experiment_name = f"{task_type}_{mode}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            
            training_result = self.start_training(
                config_path=config_path,
                experiment_name=experiment_name,
                background=True  # 后台运行
            )
            
            step3_result = {
                "step": "start_training",
                "success": training_result.get("success", False),
                "experiment_name": experiment_name,
                "details": training_result
            }
            workflow_result["steps"].append(step3_result)
            
            if not training_result.get("success", False):
                workflow_result["success"] = False
                workflow_result["error"] = f"训练启动失败: {training_result.get('error', '未知错误')}"
                return workflow_result
            
            # 生成工作流摘要
            workflow_result["summary"] = {
                "task_type": task_type,
                "mode": mode,
                "experiment_name": experiment_name,
                "config_path": config_path,
                "training_started": True,
                "process_id": training_result.get("process_id"),
                "experiment_dir": training_result.get("experiment_dir")
            }
            
            self.logger.info("快速启动工作流完成")
            return workflow_result
            
        except Exception as e:
            error_msg = f"快速启动工作流失败: {e}"
            self.logger.error(error_msg)
            workflow_result["success"] = False
            workflow_result["error"] = error_msg
            workflow_result["exception"] = str(e)
            return workflow_result
    
    def batch_experiment_workflow(self, experiments_config: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        批量实验工作流
        
        Args:
            experiments_config: 实验配置列表
            
        Returns:
            批量实验结果
        """
        self.logger.info(f"启动批量实验工作流 - {len(experiments_config)} 个实验")
        
        batch_result = {
            "workflow": "batch_experiments",
            "total_experiments": len(experiments_config),
            "timestamp": datetime.now().isoformat(),
            "experiments": [],
            "summary": {}
        }
        
        success_count = 0
        
        for i, exp_config in enumerate(experiments_config, 1):
            self.logger.info(f"启动实验 {i}/{len(experiments_config)}: {exp_config}")
            
            try:
                # 启动单个实验
                result = self.quick_start_workflow(
                    task_type=exp_config["task_type"],
                    mode=exp_config.get("mode", "balanced"),
                    custom_params=exp_config.get("custom_params")
                )
                
                exp_result = {
                    "experiment_index": i,
                    "config": exp_config,
                    "result": result,
                    "success": result.get("success", False)
                }
                
                if result.get("success", False):
                    success_count += 1
                
                batch_result["experiments"].append(exp_result)
                
            except Exception as e:
                self.logger.error(f"批量实验 {i} 失败: {e}")
                exp_result = {
                    "experiment_index": i,
                    "config": exp_config,
                    "success": False,
                    "error": str(e)
                }
                batch_result["experiments"].append(exp_result)
        
        # 生成批量实验摘要
        batch_result["summary"] = {
            "total_experiments": len(experiments_config),
            "successful_experiments": success_count,
            "failed_experiments": len(experiments_config) - success_count,
            "success_rate": success_count / len(experiments_config) if experiments_config else 0,
            "completed_at": datetime.now().isoformat()
        }
        
        self.logger.info(f"批量实验工作流完成 - 成功: {success_count}/{len(experiments_config)}")
        return batch_result
    
    def monitoring_dashboard_data(self) -> Dict[str, Any]:
        """
        获取监控仪表板数据
        
        Returns:
            仪表板数据
        """
        dashboard_data = {
            "timestamp": datetime.now().isoformat(),
            "running_experiments": [],
            "recent_experiments": [],
            "system_status": {},
            "summary": {}
        }
        
        try:
            # 获取运行中的实验
            running_experiments = self.get_running_experiments()
            dashboard_data["running_experiments"] = running_experiments
            
            # 获取最近的实验
            recent_experiments = self._get_recent_experiments(limit=10)
            dashboard_data["recent_experiments"] = recent_experiments
            
            # 获取系统状态
            dashboard_data["system_status"] = self._get_system_status()
            
            # 生成摘要
            dashboard_data["summary"] = {
                "total_running": len(running_experiments),
                "total_recent": len(recent_experiments),
                "available_tasks": len(self.list_available_tasks()),
                "available_configs": len(self.list_available_configs())
            }
            
        except Exception as e:
            self.logger.error(f"获取仪表板数据失败: {e}")
            dashboard_data["error"] = str(e)
        
        return dashboard_data
    
    def get_system_status(self) -> Dict[str, Any]:
        """获取系统状态 - 公共接口"""
        return self._get_system_status()
    
    def analyze_training_results(self, experiment_name: str, task_type: str) -> Dict[str, Any]:
        """分析训练结果 - 公共接口别名"""
        return self.run_analysis(experiment_name, task_type, "full")
    
    def _get_recent_experiments(self, limit: int = 10) -> List[Dict[str, Any]]:
        """获取最近的实验列表"""
        recent_experiments = []
        
        if not self.experiments_dir.exists():
            return recent_experiments
        
        try:
            # 扫描所有实验目录
            all_experiments = []
            
            for task_dir in self.experiments_dir.iterdir():
                if task_dir.is_dir():
                    for experiment_dir in task_dir.iterdir():
                        if experiment_dir.is_dir():
                            try:
                                stat = experiment_dir.stat()
                                all_experiments.append({
                                    "experiment_name": experiment_dir.name,
                                    "task_type": task_dir.name,
                                    "experiment_dir": str(experiment_dir),
                                    "created_time": datetime.fromtimestamp(stat.st_mtime),
                                    "created_timestamp": stat.st_mtime
                                })
                            except Exception as e:
                                self.logger.debug(f"获取实验信息失败 {experiment_dir}: {e}")
            
            # 按创建时间排序，最新的在前
            all_experiments.sort(key=lambda x: x["created_timestamp"], reverse=True)
            
            # 添加详细状态信息
            for exp in all_experiments[:limit]:
                try:
                    # 获取实验状态
                    progress_info = self.monitor_training_progress(
                        exp["experiment_name"], exp["task_type"]
                    )
                    exp["status"] = progress_info.get("status", "unknown")
                    exp["progress"] = progress_info.get("progress", {})
                    
                except Exception as e:
                    self.logger.debug(f"获取实验状态失败: {e}")
                    exp["status"] = "unknown"
                
                recent_experiments.append(exp)
                
        except Exception as e:
            self.logger.error(f"获取最近实验失败: {e}")
        
        return recent_experiments
    
    def _get_system_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        try:
            # 检查工作空间
            workspace_status = {
                "workspace_root": str(self.workspace_root),
                "experiments_dir_exists": self.experiments_dir.exists(),
                "configs_dir_exists": self.tasks_config_dir.exists()
            }
            
            # 检查可用磁盘空间
            if self.workspace_root.exists():
                import shutil
                total, used, free = shutil.disk_usage(self.workspace_root)
                workspace_status["disk_space"] = {
                    "total_gb": round(total / (1024**3), 1),
                    "used_gb": round(used / (1024**3), 1),
                    "free_gb": round(free / (1024**3), 1),
                    "usage_percent": round((used / total) * 100, 1)
                }
            
            # 检查支持的任务
            supported_tasks = self.list_available_tasks()
            task_status = {}
            for task_type in supported_tasks:
                deps_ok, _ = self.check_task_dependencies(task_type)
                task_status[task_type] = "ready" if deps_ok else "missing_deps"
            
            return {
                "workspace": workspace_status,
                "tasks": task_status,
                "python_version": sys.version,
                "status_check_time": datetime.now().isoformat()
            }
            
        except Exception as e:
            self.logger.error(f"获取系统状态失败: {e}")
            return {"error": str(e)}


# 为了保持向后兼容，这里提供主入口函数
def main():
    """命令行入口函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="训练任务管理器")
    parser.add_argument("--list-tasks", action="store_true", help="列出可用任务")
    parser.add_argument("--list-configs", help="列出配置文件 (可选指定任务类型)")
    parser.add_argument("--validate-config", help="验证配置文件")
    parser.add_argument("--start-training", help="启动训练 (指定配置文件路径)")
    parser.add_argument("--experiment-name", help="实验名称")
    parser.add_argument("--background", action="store_true", help="后台运行")
    parser.add_argument("--monitor", help="监控实验进度 (格式: task_type/experiment_name)")
    parser.add_argument("--stop", help="停止训练 (格式: task_type/experiment_name)")
    parser.add_argument("--running", action="store_true", help="列出运行中的实验")
    parser.add_argument("--quick-start", help="快速启动 (格式: task_type:mode)")
    
    args = parser.parse_args()
    
    # 初始化管理器
    manager = TrainingTaskManager()
    
    if args.list_tasks:
        tasks = manager.list_available_tasks()
        print("🎯 可用训练任务:")
        for task_id, task_info in tasks.items():
            print(f"  • {task_id}: {task_info['name']} ({task_info['data_type']})")
    
    elif args.list_configs is not None:
        configs = manager.list_available_configs(task_type=args.list_configs or None)
        print(f"📄 可用配置文件 ({len(configs)} 个):")
        for config in configs[:10]:
            print(f"  • {config['name']} ({config['task_type']}) - {config['description']}")
    
    elif args.validate_config:
        is_valid, errors = manager.validate_config(args.validate_config)
        print(f"🔍 配置验证结果: {'✅ 有效' if is_valid else '❌ 无效'}")
        if errors:
            print("  错误信息:")
            for error in errors:
                print(f"    • {error}")
    
    elif args.start_training:
        result = manager.start_training(
            config_path=args.start_training,
            experiment_name=args.experiment_name,
            background=args.background
        )
        print("🚀 训练启动结果:")
        print(f"  状态: {'✅ 成功' if result['success'] else '❌ 失败'}")
        if result['success']:
            print(f"  实验目录: {result.get('experiment_dir', 'N/A')}")
            if 'process_id' in result:
                print(f"  进程ID: {result['process_id']}")
        else:
            print(f"  错误: {result.get('error', '未知错误')}")
    
    elif args.monitor:
        task_type, experiment_name = args.monitor.split('/')
        progress = manager.monitor_training_progress(experiment_name, task_type)
        print(f"📊 训练进度监控 - {experiment_name}:")
        print(f"  状态: {progress.get('status', 'unknown')}")
        if 'progress' in progress:
            prog = progress['progress']
            print(f"  轮次: {prog.get('current_epoch', 0)}")
            print(f"  步数: {prog.get('current_step', 0)}")
            print(f"  最新指标: {prog.get('latest_metrics', {})}")
    
    elif args.stop:
        task_type, experiment_name = args.stop.split('/')
        result = manager.stop_training(experiment_name, task_type)
        print(f"🛑 停止训练结果: {'✅ 成功' if result['success'] else '❌ 失败'}")
        if not result['success']:
            print(f"  错误: {result.get('error', '未知错误')}")
    
    elif args.running:
        experiments = manager.get_running_experiments()
        print(f"🏃 运行中的实验 ({len(experiments)} 个):")
        for exp in experiments:
            print(f"  • {exp['experiment_name']} ({exp['task_type']}) - PID: {exp['pid']}")
    
    elif args.quick_start:
        task_type, mode = args.quick_start.split(':')
        result = manager.quick_start_workflow(task_type, mode)
        print("🚀 快速启动结果:")
        print(f"  状态: {'✅ 成功' if result['success'] else '❌ 失败'}")
        if result['success']:
            summary = result.get('summary', {})
            print(f"  实验名称: {summary.get('experiment_name', 'N/A')}")
            print(f"  配置路径: {summary.get('config_path', 'N/A')}")
        else:
            print(f"  错误: {result.get('error', '未知错误')}")
    
    else:
        print("使用 --help 查看可用选项")


if __name__ == "__main__":
    main()

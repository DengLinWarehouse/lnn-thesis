#!/usr/bin/env python3
"""
训练执行器模块

负责启动和执行训练任务。
"""

import subprocess
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime


class TaskExecutor:
    """训练任务执行器"""
    
    def __init__(self, workspace_root: Path, logger: logging.Logger):
        """
        初始化训练执行器
        
        Args:
            workspace_root: 工作空间根目录
            logger: 日志记录器
        """
        self.workspace_root = workspace_root
        self.logger = logger
        self.experiments_dir = workspace_root / "life_NN" / "experiments"
    
    def prepare_training_environment(self, task_type: str, experiment_name: str) -> Dict[str, Path]:
        """
        准备训练环境
        
        Args:
            task_type: 任务类型
            experiment_name: 实验名称
            
        Returns:
            创建的目录路径字典
        """
        self.logger.info(f"准备训练环境 - 任务: {task_type}, 实验: {experiment_name}")
        
        # 创建实验目录结构
        experiment_dir = self.experiments_dir / task_type / experiment_name
        
        subdirs = {
            "base": experiment_dir,
            "logs": experiment_dir / "logs",
            "checkpoints": experiment_dir / "checkpoints", 
            "outputs": experiment_dir / "outputs",
            "configs": experiment_dir / "configs",
            "analysis": experiment_dir / "analysis"
        }
        
        # 创建所有目录
        for name, path in subdirs.items():
            path.mkdir(parents=True, exist_ok=True)
            self.logger.debug(f"创建目录: {path}")
        
        # 创建实验元数据
        self._create_experiment_metadata(experiment_dir, task_type, experiment_name)
        
        self.logger.info(f"训练环境准备完成: {experiment_dir}")
        return subdirs
    
    def _create_experiment_metadata(self, experiment_dir: Path, task_type: str, experiment_name: str):
        """创建实验元数据文件"""
        metadata = {
            "experiment_name": experiment_name,
            "task_type": task_type,
            "created_at": datetime.now().isoformat(),
            "status": "initialized",
            "workspace_root": str(self.workspace_root),
            "experiment_dir": str(experiment_dir)
        }
        
        metadata_file = experiment_dir / "experiment_metadata.json"
        with open(metadata_file, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
    
    def start_training(self, config_path: str, experiment_name: Optional[str] = None, 
                      background: bool = False, extra_args: Optional[List[str]] = None) -> Dict[str, Any]:
        """
        启动训练任务
        
        Args:
            config_path: 配置文件路径
            experiment_name: 实验名称（可选）
            background: 是否后台运行
            extra_args: 额外的命令行参数
            
        Returns:
            训练启动结果
        """
        config_file = Path(config_path)
        
        if not config_file.exists():
            return {
                "success": False,
                "error": f"配置文件不存在: {config_path}"
            }
        
        try:
            # 从配置文件推断任务类型
            task_type = self._infer_task_type_from_config(config_file)
            
            # 获取训练脚本路径
            trainer_script = self._get_trainer_script_path(task_type)
            if not trainer_script:
                return {
                    "success": False,
                    "error": f"找不到任务 {task_type} 的训练脚本"
                }
            
            # 生成实验名称
            if not experiment_name:
                experiment_name = self._generate_experiment_name(task_type)
            
            # 准备训练环境
            env_dirs = self.prepare_training_environment(task_type, experiment_name)
            
            # 构建训练命令
            training_cmd = self._build_training_command(
                trainer_script, config_path, experiment_name, extra_args
            )
            
            self.logger.info(f"启动训练命令: {' '.join(training_cmd)}")
            
            # 执行训练
            if background:
                return self._start_background_training(training_cmd, env_dirs)
            else:
                return self._start_foreground_training(training_cmd, env_dirs)
                
        except Exception as e:
            error_msg = f"启动训练失败: {e}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg,
                "exception": str(e)
            }
    
    def _infer_task_type_from_config(self, config_file: Path) -> str:
        """从配置文件推断任务类型"""
        try:
            import yaml
            with open(config_file, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
            
            # 尝试从配置数据中获取任务类型
            if "dataset" in config_data and "name" in config_data["dataset"]:
                dataset_name = config_data["dataset"]["name"].lower()
                if "cifar100" in dataset_name:
                    return "cifar100"
                elif "ptb" in dataset_name:
                    return "ptb"
                elif "credit" in dataset_name:
                    return "creditcardfraud"
            
            # 从文件名推断
            filename = config_file.name.lower()
            if "cifar100" in filename:
                return "cifar100"
            elif "ptb" in filename:
                return "ptb"
            elif "credit" in filename:
                return "creditcardfraud"
            
            return "unknown"
            
        except Exception as e:
            self.logger.warning(f"推断任务类型失败: {e}")
            return "unknown"
    
    def _get_trainer_script_path(self, task_type: str) -> Optional[str]:
        """获取训练脚本路径"""
        trainer_scripts = {
            "cifar100": "life_NN/trainers/cifar100.py",
            "ptb": "life_NN/trainers/ptb.py",
            "creditcardfraud": "life_NN/trainers/credit.py"
        }
        
        if task_type in trainer_scripts:
            script_path = self.workspace_root / trainer_scripts[task_type]
            if script_path.exists():
                return str(script_path)
        
        return None
    
    def _generate_experiment_name(self, task_type: str) -> str:
        """生成实验名称"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return f"{task_type}_experiment_{timestamp}"
    
    def _build_training_command(self, trainer_script: str, config_path: str, 
                               experiment_name: str, extra_args: Optional[List[str]] = None) -> List[str]:
        """构建训练命令"""
        cmd = [
            sys.executable,  # Python解释器
            trainer_script,
            "--config", config_path,
            "--experiment-name", experiment_name
        ]
        
        # 添加额外参数
        if extra_args:
            cmd.extend(extra_args)
        
        return cmd
    
    def _start_background_training(self, training_cmd: List[str], env_dirs: Dict[str, Path]) -> Dict[str, Any]:
        """启动后台训练"""
        try:
            # 设置日志输出
            log_dir = env_dirs["logs"]
            stdout_log = log_dir / "training_stdout.log"
            stderr_log = log_dir / "training_stderr.log"
            
            # 启动后台进程
            with open(stdout_log, 'w', encoding='utf-8') as stdout_file, \
                 open(stderr_log, 'w', encoding='utf-8') as stderr_file:
                
                process = subprocess.Popen(
                    training_cmd,
                    cwd=self.workspace_root,
                    stdout=stdout_file,
                    stderr=stderr_file,
                    text=True
                )
            
            # 保存进程信息
            process_info = {
                "pid": process.pid,
                "command": ' '.join(training_cmd),
                "started_at": datetime.now().isoformat(),
                "stdout_log": str(stdout_log),
                "stderr_log": str(stderr_log),
                "experiment_dir": str(env_dirs["base"])
            }
            
            process_file = env_dirs["base"] / "training_process.json"
            with open(process_file, 'w', encoding='utf-8') as f:
                json.dump(process_info, f, ensure_ascii=False, indent=2)
            
            return {
                "success": True,
                "mode": "background",
                "process_id": process.pid,
                "experiment_dir": str(env_dirs["base"]),
                "stdout_log": str(stdout_log),
                "stderr_log": str(stderr_log),
                "command": ' '.join(training_cmd)
            }
            
        except Exception as e:
            error_msg = f"启动后台训练失败: {e}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg
            }
    
    def _start_foreground_training(self, training_cmd: List[str], env_dirs: Dict[str, Path]) -> Dict[str, Any]:
        """启动前台训练"""
        try:
            start_time = datetime.now()
            
            # 执行训练命令
            result = subprocess.run(
                training_cmd,
                cwd=self.workspace_root,
                capture_output=True,
                text=True,
                timeout=None  # 不设置超时
            )
            
            end_time = datetime.now()
            duration = (end_time - start_time).total_seconds()
            
            # 保存训练日志
            log_dir = env_dirs["logs"]
            
            if result.stdout:
                stdout_log = log_dir / "training_stdout.log"
                with open(stdout_log, 'w', encoding='utf-8') as f:
                    f.write(result.stdout)
            
            if result.stderr:
                stderr_log = log_dir / "training_stderr.log"
                with open(stderr_log, 'w', encoding='utf-8') as f:
                    f.write(result.stderr)
            
            # 构建结果
            training_result = {
                "success": result.returncode == 0,
                "mode": "foreground",
                "return_code": result.returncode,
                "duration_seconds": round(duration, 2),
                "experiment_dir": str(env_dirs["base"]),
                "command": ' '.join(training_cmd),
                "started_at": start_time.isoformat(),
                "completed_at": end_time.isoformat()
            }
            
            if result.returncode == 0:
                training_result["message"] = "训练成功完成"
                self.logger.info(f"训练成功完成，耗时 {duration:.1f} 秒")
            else:
                training_result["error"] = "训练失败"
                training_result["stderr"] = result.stderr
                self.logger.error(f"训练失败，退出码: {result.returncode}")
            
            # 保存训练结果
            result_file = env_dirs["base"] / "training_result.json"
            with open(result_file, 'w', encoding='utf-8') as f:
                json.dump(training_result, f, ensure_ascii=False, indent=2)
            
            return training_result
            
        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "error": "训练超时",
                "timeout": True
            }
        except Exception as e:
            error_msg = f"执行训练失败: {e}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg
            }
    
    def stop_training(self, experiment_name: str, task_type: str) -> Dict[str, Any]:
        """
        停止训练任务
        
        Args:
            experiment_name: 实验名称
            task_type: 任务类型
            
        Returns:
            停止操作结果
        """
        try:
            experiment_dir = self.experiments_dir / task_type / experiment_name
            process_file = experiment_dir / "training_process.json"
            
            if not process_file.exists():
                return {
                    "success": False,
                    "error": "未找到训练进程信息"
                }
            
            # 读取进程信息
            with open(process_file, 'r', encoding='utf-8') as f:
                process_info = json.load(f)
            
            pid = process_info.get("pid")
            if not pid:
                return {
                    "success": False,
                    "error": "无效的进程ID"
                }
            
            # 尝试终止进程
            import psutil
            try:
                process = psutil.Process(pid)
                process.terminate()
                process.wait(timeout=10)  # 等待最多10秒
                
                # 更新进程状态
                process_info["stopped_at"] = datetime.now().isoformat()
                process_info["status"] = "terminated"
                
                with open(process_file, 'w', encoding='utf-8') as f:
                    json.dump(process_info, f, ensure_ascii=False, indent=2)
                
                self.logger.info(f"训练进程已停止: PID {pid}")
                return {
                    "success": True,
                    "message": f"训练进程已停止: PID {pid}",
                    "pid": pid
                }
                
            except psutil.NoSuchProcess:
                return {
                    "success": False,
                    "error": f"进程不存在: PID {pid}"
                }
            except psutil.TimeoutExpired:
                # 强制杀死进程
                process.kill()
                return {
                    "success": True,
                    "message": f"训练进程已强制停止: PID {pid}",
                    "pid": pid,
                    "forced": True
                }
                
        except ImportError:
            return {
                "success": False,
                "error": "需要安装psutil包来管理进程"
            }
        except Exception as e:
            error_msg = f"停止训练失败: {e}"
            self.logger.error(error_msg)
            return {
                "success": False,
                "error": error_msg
            }
    
    def get_running_experiments(self) -> List[Dict[str, Any]]:
        """
        获取正在运行的实验列表
        
        Returns:
            运行中的实验信息列表
        """
        running_experiments = []
        
        if not self.experiments_dir.exists():
            return running_experiments
        
        try:
            import psutil
            
            # 扫描所有实验目录
            for task_dir in self.experiments_dir.iterdir():
                if task_dir.is_dir():
                    for experiment_dir in task_dir.iterdir():
                        if experiment_dir.is_dir():
                            process_file = experiment_dir / "training_process.json"
                            
                            if process_file.exists():
                                try:
                                    with open(process_file, 'r', encoding='utf-8') as f:
                                        process_info = json.load(f)
                                    
                                    pid = process_info.get("pid")
                                    if pid and psutil.pid_exists(pid):
                                        process = psutil.Process(pid)
                                        if process.is_running():
                                            running_experiments.append({
                                                "experiment_name": experiment_dir.name,
                                                "task_type": task_dir.name,
                                                "pid": pid,
                                                "started_at": process_info.get("started_at"),
                                                "command": process_info.get("command"),
                                                "experiment_dir": str(experiment_dir)
                                            })
                                            
                                except Exception as e:
                                    self.logger.debug(f"检查实验状态失败 {experiment_dir}: {e}")
            
        except ImportError:
            self.logger.warning("无法检查运行状态，需要安装psutil包")
        
        return running_experiments

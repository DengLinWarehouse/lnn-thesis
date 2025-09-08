#!/usr/bin/env python3
"""
任务配置管理模块

负责训练任务的配置发现、验证和管理。
"""

import yaml
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from datetime import datetime


class TaskConfigManager:
    """任务配置管理器"""
    
    def __init__(self, workspace_root: Path, logger: logging.Logger):
        """
        初始化任务配置管理器
        
        Args:
            workspace_root: 工作空间根目录
            logger: 日志记录器
        """
        self.workspace_root = workspace_root
        self.logger = logger
        self.tasks_config_dir = workspace_root / "life_NN" / "configs" / "tasks"
        self.templates_dir = workspace_root / "config" / "templates"
        self.experiments_dir = workspace_root / "life_NN" / "experiments"
        
        # 支持的任务类型
        self.supported_tasks = {
            "cifar100": {
                "name": "CIFAR-100图像分类",
                "data_type": "image",
                "default_config": "cifar100.yaml",
                "trainer_script": "life_NN/trainers/cifar100.py"
            },
            "ptb": {
                "name": "Penn Treebank语言模型",
                "data_type": "text",
                "default_config": "ptb.yaml", 
                "trainer_script": "life_NN/trainers/ptb.py"
            },
            "creditcardfraud": {
                "name": "信用卡欺诈检测",
                "data_type": "tabular",
                "default_config": "creditcardfraud.yaml",
                "trainer_script": "life_NN/trainers/credit.py"
            }
        }
    
    def list_available_tasks(self) -> Dict[str, Dict]:
        """
        列出所有可用的训练任务
        
        Returns:
            任务信息字典
        """
        return self.supported_tasks
    
    def list_available_configs(self, task_type: Optional[str] = None) -> List[Dict]:
        """
        列出可用的配置文件
        
        Args:
            task_type: 任务类型过滤
            
        Returns:
            配置文件信息列表
        """
        config_files = []
        
        # 搜索任务配置目录
        if self.tasks_config_dir.exists():
            for config_file in self.tasks_config_dir.glob("*.yaml"):
                config_info = self._extract_config_info(config_file, "tasks")
                
                # 任务类型过滤
                if task_type and config_info.get("task_type") != task_type:
                    continue
                
                config_files.append(config_info)
        
        # 搜索配置模板目录
        if self.templates_dir.exists():
            for mode_dir in self.templates_dir.iterdir():
                if mode_dir.is_dir():
                    for config_file in mode_dir.glob("*.yaml"):
                        config_info = self._extract_config_info(config_file, "template", mode_dir.name)
                        
                        # 任务类型过滤
                        if task_type and config_info.get("task_type") != task_type:
                            continue
                        
                        config_files.append(config_info)
        
        # 按任务类型和模式排序
        config_files.sort(key=lambda x: (x.get("task_type", ""), x.get("mode", "")))
        
        return config_files
    
    def _extract_config_info(self, config_file: Path, config_type: str, mode: str = None) -> Dict:
        """提取配置文件信息"""
        config_info = {
            "path": str(config_file),
            "name": config_file.name,
            "type": config_type,
            "task_type": self._infer_task_type(config_file.name),
            "size_kb": round(config_file.stat().st_size / 1024, 1),
            "modified": datetime.fromtimestamp(config_file.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        }
        
        if mode:
            config_info["mode"] = mode
            config_info["mode_type"] = self._infer_mode_type(config_file.name)
        
        # 尝试读取配置内容生成描述
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
            config_info["description"] = self._generate_config_description(config_data)
        except Exception as e:
            self.logger.debug(f"无法读取配置文件 {config_file}: {e}")
            config_info["description"] = "无法读取配置描述"
        
        return config_info
    
    def _infer_task_type(self, filename: str) -> str:
        """从文件名推断任务类型"""
        filename_lower = filename.lower()
        if "cifar100" in filename_lower:
            return "cifar100"
        elif "ptb" in filename_lower:
            return "ptb"  
        elif "credit" in filename_lower:
            return "creditcardfraud"
        else:
            return "unknown"
    
    def _infer_mode_type(self, filename: str) -> str:
        """从文件名推断模式类型"""
        filename_lower = filename.lower()
        if "beginner" in filename_lower:
            return "beginner"
        elif "balanced" in filename_lower:
            return "balanced"
        elif "advanced" in filename_lower:
            return "advanced"
        else:
            return "custom"
    
    def _generate_config_description(self, config_data: Dict) -> str:
        """生成配置描述"""
        if not config_data:
            return "空配置文件"
        
        description_parts = []
        
        # 提取关键信息
        if "experiment" in config_data:
            exp_name = config_data["experiment"].get("name", "未命名实验")
            description_parts.append(f"实验: {exp_name}")
        
        if "model" in config_data:
            model_info = config_data["model"]
            if "backbone" in model_info:
                description_parts.append(f"模型: {model_info['backbone']}")
        
        if "training" in config_data:
            training_info = config_data["training"]
            if "epochs" in training_info:
                description_parts.append(f"轮次: {training_info['epochs']}")
            if "batch_size" in training_info:
                description_parts.append(f"批次: {training_info['batch_size']}")
        
        # LNN特有信息
        if "lnn" in config_data:
            description_parts.append("🧠 LNN")
        
        if "accuracy_guidance" in config_data:
            if config_data["accuracy_guidance"].get("enabled", False):
                description_parts.append("🎯 准确率指导")
        
        return " | ".join(description_parts) if description_parts else "标准配置"
    
    def validate_config(self, config_path: str) -> Tuple[bool, List[str]]:
        """
        验证配置文件
        
        Args:
            config_path: 配置文件路径
            
        Returns:
            (是否有效, 错误信息列表)
        """
        errors = []
        config_file = Path(config_path)
        
        # 检查文件存在性
        if not config_file.exists():
            errors.append(f"配置文件不存在: {config_path}")
            return False, errors
        
        try:
            # 尝试解析YAML
            with open(config_file, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
            
            if not config_data:
                errors.append("配置文件为空或无效")
                return False, errors
            
            # 验证必需的顶级字段
            required_sections = ["experiment", "dataset", "model", "training"]
            for section in required_sections:
                if section not in config_data:
                    errors.append(f"缺少必需的配置节: {section}")
            
            # 验证实验配置
            if "experiment" in config_data:
                exp_config = config_data["experiment"]
                if "name" not in exp_config:
                    errors.append("实验配置缺少名称")
                if "output_dir" not in exp_config:
                    errors.append("实验配置缺少输出目录")
            
            # 验证数据集配置
            if "dataset" in config_data:
                dataset_config = config_data["dataset"]
                if "name" not in dataset_config:
                    errors.append("数据集配置缺少名称")
                if "path" not in dataset_config:
                    errors.append("数据集配置缺少路径")
            
            # 验证模型配置
            if "model" in config_data:
                model_config = config_data["model"]
                if "backbone" not in model_config:
                    errors.append("模型配置缺少主干网络")
            
            # 验证训练配置
            if "training" in config_data:
                training_config = config_data["training"]
                required_training_fields = ["epochs", "batch_size", "learning_rate"]
                for field in required_training_fields:
                    if field not in training_config:
                        errors.append(f"训练配置缺少字段: {field}")
                
                # 验证数值合理性
                if "epochs" in training_config:
                    epochs = training_config["epochs"]
                    if not isinstance(epochs, int) or epochs <= 0:
                        errors.append("训练轮次必须是正整数")
                
                if "batch_size" in training_config:
                    batch_size = training_config["batch_size"]
                    if not isinstance(batch_size, int) or batch_size <= 0:
                        errors.append("批次大小必须是正整数")
                
                if "learning_rate" in training_config:
                    lr = training_config["learning_rate"]
                    if not isinstance(lr, (int, float)) or lr <= 0:
                        errors.append("学习率必须是正数")
            
            # 验证LNN特有配置
            if "lnn" in config_data:
                lnn_config = config_data["lnn"]
                lnn_fields = ["life_init", "life_decay", "death_threshold"]
                for field in lnn_fields:
                    if field not in lnn_config:
                        errors.append(f"LNN配置缺少字段: {field}")
            
            # 验证准确率指导配置
            if "accuracy_guidance" in config_data:
                ag_config = config_data["accuracy_guidance"]
                if ag_config.get("enabled", False):
                    if "sensitivity_analysis" not in ag_config:
                        errors.append("准确率指导配置缺少敏感性分析设置")
            
            self.logger.info(f"配置验证完成: {len(errors)} 个错误")
            return len(errors) == 0, errors
            
        except yaml.YAMLError as e:
            errors.append(f"YAML解析错误: {str(e)}")
            return False, errors
        except Exception as e:
            errors.append(f"配置验证失败: {str(e)}")
            return False, errors
    
    def get_task_trainer_script(self, task_type: str) -> Optional[str]:
        """
        获取任务的训练脚本路径
        
        Args:
            task_type: 任务类型
            
        Returns:
            训练脚本路径，未找到时返回None
        """
        if task_type in self.supported_tasks:
            script_path = self.supported_tasks[task_type]["trainer_script"]
            full_path = self.workspace_root / script_path
            
            if full_path.exists():
                return str(full_path)
            else:
                self.logger.warning(f"训练脚本不存在: {full_path}")
                return None
        else:
            self.logger.error(f"不支持的任务类型: {task_type}")
            return None
    
    def check_task_dependencies(self, task_type: str) -> Tuple[bool, List[str]]:
        """
        检查任务依赖
        
        Args:
            task_type: 任务类型
            
        Returns:
            (依赖是否满足, 错误信息列表)
        """
        errors = []
        
        if task_type not in self.supported_tasks:
            errors.append(f"不支持的任务类型: {task_type}")
            return False, errors
        
        task_info = self.supported_tasks[task_type]
        
        # 检查训练脚本
        trainer_script = self.workspace_root / task_info["trainer_script"]
        if not trainer_script.exists():
            errors.append(f"训练脚本不存在: {trainer_script}")
        
        # 检查默认配置
        default_config = self.tasks_config_dir / task_info["default_config"]
        if not default_config.exists():
            errors.append(f"默认配置不存在: {default_config}")
        
        # 检查数据集目录
        dataset_dir = self.workspace_root / "dataset"
        if task_type == "cifar100":
            cifar_dir = dataset_dir / "CIFAR-100"
            if not cifar_dir.exists():
                errors.append("CIFAR-100数据集目录不存在")
        elif task_type == "ptb":
            ptb_dir = dataset_dir / "PTB"
            if not ptb_dir.exists():
                errors.append("PTB数据集目录不存在")
        elif task_type == "creditcardfraud":
            credit_file = dataset_dir / "creditcardfraud" / "creditcardfraud.csv"
            if not credit_file.exists():
                errors.append("信用卡欺诈数据集文件不存在")
        
        return len(errors) == 0, errors
    
    def create_config_from_template(self, task_type: str, mode: str, 
                                   custom_params: Optional[Dict] = None) -> Tuple[bool, str]:
        """
        从模板创建配置文件
        
        Args:
            task_type: 任务类型
            mode: 配置模式 (beginner, balanced, advanced)
            custom_params: 自定义参数
            
        Returns:
            (创建是否成功, 配置文件路径或错误信息)
        """
        try:
            # 查找模板文件
            template_file = self.templates_dir / mode / f"{task_type}_{mode}.yaml"
            
            if not template_file.exists():
                return False, f"模板文件不存在: {template_file}"
            
            # 读取模板
            with open(template_file, 'r', encoding='utf-8') as f:
                config_data = yaml.safe_load(f)
            
            # 应用自定义参数
            if custom_params:
                self._apply_custom_params(config_data, custom_params)
            
            # 生成新配置文件名
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            new_config_name = f"{task_type}_{mode}_custom_{timestamp}.yaml"
            new_config_path = self.tasks_config_dir / new_config_name
            
            # 确保目录存在
            new_config_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 保存新配置
            with open(new_config_path, 'w', encoding='utf-8') as f:
                yaml.dump(config_data, f, default_flow_style=False, allow_unicode=True)
            
            self.logger.info(f"从模板创建配置成功: {new_config_path}")
            return True, str(new_config_path)
            
        except Exception as e:
            error_msg = f"从模板创建配置失败: {e}"
            self.logger.error(error_msg)
            return False, error_msg
    
    def _apply_custom_params(self, config_data: Dict, custom_params: Dict):
        """应用自定义参数到配置数据"""
        for key, value in custom_params.items():
            if "." in key:
                # 支持嵌套参数，如 "training.epochs"
                keys = key.split(".")
                current = config_data
                for k in keys[:-1]:
                    if k not in current:
                        current[k] = {}
                    current = current[k]
                current[keys[-1]] = value
            else:
                # 顶级参数
                config_data[key] = value

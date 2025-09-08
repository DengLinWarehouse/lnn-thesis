#!/usr/bin/env python3
"""
工具发现和配置模块

负责发现可用的分析工具、检查依赖关系和管理工具配置。
"""

import logging
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from datetime import datetime


class ToolDiscovery:
    """工具发现和配置管理器"""
    
    def __init__(self, workspace_root: Optional[Path] = None):
        """
        初始化工具发现器
        
        Args:
            workspace_root: 工作空间根目录
        """
        self.workspace_root = workspace_root or Path(__file__).parent.parent
        self.analyze_logs_dir = self.workspace_root / "analyze_logs"
        self.historical_analysis_dir = self.workspace_root / "historical_data_analysis"
        
        # 配置日志
        self._setup_logging()
        
        # 工具配置
        self.tools_config = {
            "analyze_logs": {
                "name": "训练日志分析工具",
                "description": "分析单次或多次训练的日志文件，生成图表和统计报告",
                "script_path": "analyze_logs/__main__.py",
                "modes": {
                    "interactive": "交互式分析（推荐新手）",
                    "single": "单一实验分析",
                    "batch": "批量分析",
                    "aggregate": "多种子聚合分析"
                }
            },
            "historical_analysis": {
                "name": "历史数据分析工具",
                "description": "分析历史实验数据，生成趋势分析和对比报告",
                "script_path": "historical_data_analysis/run_dashboard.py",
                "modes": {
                    "dashboard": "交互式仪表板",
                    "insights": "数据洞察分析",
                    "comparison": "配置对比分析"
                }
            }
        }
    
    def _setup_logging(self):
        """设置日志系统"""
        log_dir = self.workspace_root / "logs"
        log_dir.mkdir(exist_ok=True)
        
        log_file = log_dir / f"tools_manager_{datetime.now().strftime('%Y%m%d')}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file, encoding='utf-8'),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger("ToolDiscovery")
    
    def list_available_tools(self) -> Dict[str, Dict]:
        """
        列出所有可用的分析工具
        
        Returns:
            工具信息字典
        """
        return self.tools_config
    
    def check_tool_dependencies(self, tool_name: str) -> Tuple[bool, List[str]]:
        """
        检查工具依赖
        
        Args:
            tool_name: 工具名称
            
        Returns:
            (依赖是否满足, 错误信息列表)
        """
        errors = []
        
        if tool_name not in self.tools_config:
            errors.append(f"未知工具: {tool_name}")
            return False, errors
        
        tool_config = self.tools_config[tool_name]
        
        # 检查脚本文件是否存在
        script_path = self.workspace_root / tool_config["script_path"]
        if not script_path.exists():
            errors.append(f"工具脚本不存在: {script_path}")
        
        # 检查工具目录
        if tool_name == "analyze_logs":
            if not self.analyze_logs_dir.exists():
                errors.append(f"分析工具目录不存在: {self.analyze_logs_dir}")
            
            # 检查关键模块
            required_modules = [
                "analyze_logs/__main__.py",
                "analyze_logs/main_analyzer.py",
                "analyze_logs/interactive_analyzer.py"
            ]
            
            for module in required_modules:
                module_path = self.workspace_root / module
                if not module_path.exists():
                    errors.append(f"缺少关键模块: {module}")
        
        elif tool_name == "historical_analysis":
            if not self.historical_analysis_dir.exists():
                errors.append(f"历史分析工具目录不存在: {self.historical_analysis_dir}")
            
            # 检查关键模块
            required_modules = [
                "historical_data_analysis/run_dashboard.py",
                "historical_data_analysis/interactive_dashboard.py"
            ]
            
            for module in required_modules:
                module_path = self.workspace_root / module
                if not module_path.exists():
                    errors.append(f"缺少关键模块: {module}")
        
        return len(errors) == 0, errors
    
    def find_training_logs(self, task_type: Optional[str] = None, 
                          limit: int = 10) -> List[Dict[str, str]]:
        """
        查找训练日志文件
        
        Args:
            task_type: 任务类型过滤 (cifar100, ptb, creditcardfraud)
            limit: 返回的最大文件数量
            
        Returns:
            日志文件信息列表
        """
        log_files = []
        
        # 搜索路径
        search_paths = [
            self.workspace_root / "life_NN" / "experiments",
            self.workspace_root / "logs",
            self.workspace_root / "experiments"
        ]
        
        # 扩展搜索到子目录
        for base_path in search_paths:
            if base_path.exists():
                # 递归搜索JSON日志文件
                for json_file in base_path.rglob("*.json"):
                    if "training_log" in json_file.name or "experiment" in json_file.name:
                        # 提取任务名称
                        detected_task = self._extract_task_name(json_file)
                        
                        # 任务类型过滤
                        if task_type and detected_task != task_type:
                            continue
                        
                        log_info = {
                            "path": str(json_file),
                            "name": json_file.name,
                            "task_type": detected_task,
                            "size_mb": round(json_file.stat().st_size / (1024 * 1024), 2),
                            "modified": datetime.fromtimestamp(json_file.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
                        }
                        log_files.append(log_info)
        
        # 按修改时间排序，最新的在前
        log_files.sort(key=lambda x: x["modified"], reverse=True)
        
        self.logger.info(f"找到 {len(log_files)} 个训练日志文件")
        if task_type:
            self.logger.info(f"任务类型过滤: {task_type}")
        
        return log_files[:limit]
    
    def _extract_task_name(self, log_file: Path) -> str:
        """从日志文件路径提取任务名称"""
        file_path_str = str(log_file).lower()
        
        if "cifar100" in file_path_str:
            return "cifar100"
        elif "ptb" in file_path_str:
            return "ptb"
        elif "credit" in file_path_str:
            return "creditcardfraud"
        else:
            return "unknown"
    
    def show_usage_guide(self) -> str:
        """
        生成使用指南
        
        Returns:
            使用指南文本
        """
        guide = """
🔧 分析工具使用指南

📊 可用工具:
"""
        
        for tool_name, config in self.tools_config.items():
            guide += f"\n🔹 {config['name']}\n"
            guide += f"   描述: {config['description']}\n"
            guide += f"   可用模式:\n"
            
            for mode, desc in config['modes'].items():
                guide += f"     • {mode}: {desc}\n"
        
        guide += """
🚀 快速开始:
  1. tools_manager.list_available_tools()     # 查看可用工具
  2. tools_manager.find_training_logs()       # 查找训练日志
  3. tools_manager.run_analyze_logs()         # 运行日志分析
  4. tools_manager.run_historical_analysis()  # 运行历史分析

📝 示例:
  # 交互式日志分析
  tools_manager.run_analyze_logs(mode="interactive")
  
  # 批量分析CIFAR100实验
  tools_manager.run_analyze_logs(mode="batch", task_filter="cifar100")
  
  # 启动历史数据仪表板
  tools_manager.run_historical_analysis(mode="dashboard")

💡 提示: 
  - 使用interactive模式获得最佳新手体验
  - 确保训练日志格式正确 (JSON格式)
  - 大量数据分析可能需要较长时间
"""
        
        return guide

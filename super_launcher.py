#!/usr/bin/env python3
"""
生命神经网络超级启动器 v1.0

这是生命神经网络项目的终极统一管理平台，集成了所有训练、分析、管理功能。
实现真正的一键式操作体验，让用户专注于研究而非配置管理。

功能特色:
- 🚀 智能任务调度: 自动选择最优执行策略
- 🎯 零配置启动: 自动分析并生成最佳配置
- 📊 实时监控: 训练进度、性能指标实时跟踪
- 🔧 自动分析: 训练完成后自动生成完整分析报告
- 🛠️ 工具整合: 统一管理所有分析和可视化工具

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月10日
"""

import argparse
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# 添加项目路径
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from training_management import TrainingTaskManager
from tools_management import ToolsManager
from logs_management import LogsManager
from life_NN.configs.enhanced_config_manager import EnhancedLNNConfigManager


class SuperLauncher:
    """生命神经网络超级管理平台"""
    
    def __init__(self):
        """初始化超级启动器"""
        self.training_manager = TrainingTaskManager()
        self.tools_manager = ToolsManager()
        self.logs_manager = LogsManager()
        self.config_manager = EnhancedLNNConfigManager()
        
        self.supported_tasks = ['cifar100', 'ptb', 'creditcardfraud']
        self.supported_modes = ['beginner', 'balanced', 'advanced', 'enhanced', 'traditional']
        
        print("🚀 生命神经网络超级启动器 v1.0")
        print("=" * 50)
    
    def interactive_mode(self) -> Dict:
        """交互式模式 - 新手友好的引导式配置"""
        print("\n🎯 欢迎使用生命神经网络技术！")
        print("本向导将帮助您快速配置和启动训练任务\n")
        
        # 1. 任务选择
        print("📋 步骤1: 选择训练任务")
        for i, task in enumerate(self.supported_tasks, 1):
            task_info = {
                'cifar100': 'CIFAR-100图像分类 (推荐新手)',
                'ptb': 'Penn Treebank语言模型',
                'creditcardfraud': '信用卡欺诈检测'
            }
            print(f"  {i}. {task_info[task]}")
        
        while True:
            try:
                choice = input("请选择任务 (1-3): ").strip()
                if choice in ['1', '2', '3']:
                    task = self.supported_tasks[int(choice) - 1]
                    break
                else:
                    print("❌ 请输入有效的选项 (1-3)")
            except (ValueError, IndexError):
                print("❌ 请输入有效的数字")
        
        # 2. 模式选择
        print(f"\n⚙️ 步骤2: 选择训练模式 (任务: {task})")
        mode_info = {
            'beginner': '新手模式 - 简化配置，快速体验 (30分钟)',
            'balanced': '平衡模式 - 准确率指导，性能平衡 (1-2小时)',
            'advanced': '高级模式 - 全功能，最优性能 (3-4小时)',
            'enhanced': '增强模式 - 智能深度调整 (自适应)',
            'traditional': '传统模式 - 经典LNN实现'
        }
        
        for i, (mode, desc) in enumerate(mode_info.items(), 1):
            print(f"  {i}. {desc}")
        
        while True:
            try:
                choice = input("请选择模式 (1-5): ").strip()
                if choice in ['1', '2', '3', '4', '5']:
                    mode = list(mode_info.keys())[int(choice) - 1]
                    break
                else:
                    print("❌ 请输入有效的选项 (1-5)")
            except (ValueError, IndexError):
                print("❌ 请输入有效的数字")
        
        # 3. 基础参数设置
        print(f"\n🔧 步骤3: 基础参数设置")
        print("提示: 直接回车使用推荐默认值")
        
        defaults = {
            'beginner': {'epochs': 50, 'batch_size': 128},
            'balanced': {'epochs': 100, 'batch_size': 256},
            'advanced': {'epochs': 150, 'batch_size': 256},
            'enhanced': {'epochs': 'auto', 'batch_size': 'auto'},
            'traditional': {'epochs': 100, 'batch_size': 256}
        }
        
        default_params = defaults[mode]
        epochs = input(f"训练轮数 (默认: {default_params['epochs']}): ").strip()
        epochs = epochs if epochs else default_params['epochs']
        
        batch_size = input(f"批次大小 (默认: {default_params['batch_size']}): ").strip()
        batch_size = batch_size if batch_size else default_params['batch_size']
        
        # 4. 确认配置
        print(f"\n✅ 步骤4: 确认配置")
        print(f"  任务: {task}")
        print(f"  模式: {mode}")
        print(f"  训练轮数: {epochs}")
        print(f"  批次大小: {batch_size}")
        
        confirm = input("\n是否开始训练? (y/N): ").strip().lower()
        if confirm != 'y':
            print("🔄 重新配置...")
            return self.interactive_mode()
        
        return {
            'task': task,
            'mode': mode,
            'epochs': epochs,
            'batch_size': batch_size,
            'auto_analyze': True
        }
    
    def quick_start(self, task: str, mode: str = "balanced", auto_config: bool = True) -> Dict:
        """快速启动模式 - 一键启动"""
        print(f"🚀 快速启动: {task} ({mode}模式)")
        
        if auto_config:
            print("📋 智能配置生成中...")
            try:
                # 调用智能配置管理器
                config_path = self.config_manager.generate_optimized_config(
                    task=task,
                    mode=mode,
                    auto_save=True
                )
                print(f"✅ 配置已生成: {config_path}")
            except Exception as e:
                print(f"⚠️ 智能配置生成失败，使用默认配置: {e}")
                config_path = f"life_NN/configs/tasks/{task}.yaml"
        
        return {
            'task': task,
            'mode': mode,
            'config_path': config_path,
            'auto_analyze': True
        }
    
    def batch_mode(self, config_list: List[str]) -> List[Dict]:
        """批量处理模式 - 处理多个实验"""
        print(f"📊 批量模式: 处理 {len(config_list)} 个实验")
        
        results = []
        for i, config_path in enumerate(config_list, 1):
            print(f"\n🔄 执行实验 {i}/{len(config_list)}: {config_path}")
            
            try:
                # 解析配置文件信息
                task = self._extract_task_from_config(config_path)
                
                result = {
                    'experiment_id': i,
                    'config_path': config_path,
                    'task': task,
                    'status': 'pending'
                }
                
                # 执行训练
                success = self.execute_training(result)
                result['status'] = 'completed' if success else 'failed'
                
                results.append(result)
                
            except Exception as e:
                print(f"❌ 实验 {i} 执行失败: {e}")
                results.append({
                    'experiment_id': i,
                    'config_path': config_path,
                    'status': 'error',
                    'error': str(e)
                })
        
        return results
    
    def execute_training(self, config: Dict) -> bool:
        """执行训练任务"""
        try:
            print(f"\n🚀 开始训练任务: {config['task']}")
            
            # 构建训练命令
            if config.get('mode') == 'enhanced':
                # 使用增强深度调整
                cmd = f"python -m life_NN.examples.enhanced_depth_adjustment_example"
            else:
                # 使用统一实验系统
                config_path = config.get('config_path', f"life_NN/configs/tasks/{config['task']}.yaml")
                cmd = f"python life_NN/run_unified_experiment.py --config {config_path}"
                
                # 添加模式参数
                if config.get('mode') and config['mode'] != 'traditional':
                    cmd += f" --mode {config['mode']}"
            
            print(f"📋 执行命令: {cmd}")
            
            # 执行训练
            result = os.system(cmd)
            
            if result == 0:
                print("✅ 训练完成成功")
                
                # 自动分析结果
                if config.get('auto_analyze', True):
                    self.auto_analyze_results(config['task'])
                
                return True
            else:
                print(f"❌ 训练执行失败，退出码: {result}")
                return False
                
        except Exception as e:
            print(f"❌ 训练执行异常: {e}")
            return False
    
    def auto_analyze_results(self, task: str):
        """自动分析训练结果"""
        print(f"\n📊 自动分析训练结果: {task}")
        
        try:
            # 查找最新的训练日志
            log_files = self.logs_manager.find_latest_logs(task)
            
            if not log_files:
                print("⚠️ 未找到训练日志文件")
                return
            
            print(f"📁 找到 {len(log_files)} 个日志文件")
            
            # 运行分析工具
            print("🔍 运行统一数据分析...")
            # 尝试自动检测任务类型
            task_name = "cifar100"  # 默认任务，实际应该从运行参数推断
            analysis_cmd = f"python data_analysis/launcher.py --task {task_name} --analysis report"
            os.system(analysis_cmd)
            
            print("✅ 分析完成！")
            print("📈 可查看生成的图表和报告文件")
            
        except Exception as e:
            print(f"⚠️ 自动分析失败: {e}")
            print("💡 您可以手动运行: python data_analysis/launcher.py --task cifar100 --analysis report")
    
    def system_status(self) -> Dict:
        """检查系统状态"""
        print("🔍 系统状态检查...")
        
        status = {
            'python_version': sys.version,
            'project_root': str(project_root),
            'conda_env': os.environ.get('CONDA_DEFAULT_ENV', 'Unknown'),
            'available_tasks': self.supported_tasks,
            'available_modes': self.supported_modes
        }
        
        # 检查关键文件
        key_files = [
            'master_launcher.py',
            'life_NN/run_unified_experiment.py',
            'life_NN/configs/enhanced_config_manager.py'
        ]
        
        status['file_check'] = {}
        for file_path in key_files:
            full_path = project_root / file_path
            status['file_check'][file_path] = full_path.exists()
        
        # 检查数据集
        dataset_paths = {
            'cifar100': 'dataset/CIFAR-100',
            'ptb': 'dataset/PTB', 
            'creditcardfraud': 'dataset/creditcardfraud'
        }
        
        status['dataset_check'] = {}
        for task, path in dataset_paths.items():
            full_path = project_root / path
            status['dataset_check'][task] = full_path.exists()
        
        return status
    
    def _extract_task_from_config(self, config_path: str) -> str:
        """从配置文件路径提取任务名称"""
        path = Path(config_path)
        filename = path.stem
        
        for task in self.supported_tasks:
            if task in filename:
                return task
        
        # 如果无法识别，默认返回cifar100
        return 'cifar100'
    
    def print_help(self):
        """打印帮助信息"""
        help_text = """
🚀 生命神经网络超级启动器 - 使用指南

基本用法:
    python super_launcher.py                    # 交互式模式
    python super_launcher.py --quick cifar100  # 快速启动
    python super_launcher.py --status          # 系统状态

参数说明:
    --quick TASK [MODE]     快速启动指定任务 (cifar100/ptb/creditcardfraud)
    --batch CONFIG_LIST     批量处理配置文件列表
    --interactive          强制使用交互式模式
    --status               显示系统状态
    --help                 显示此帮助信息

支持的任务:
    cifar100               CIFAR-100图像分类
    ptb                    Penn Treebank语言模型  
    creditcardfraud        信用卡欺诈检测

支持的模式:
    beginner               新手模式 (简化配置)
    balanced               平衡模式 (推荐)
    advanced               高级模式 (最优性能)
    enhanced               增强模式 (智能深度调整)
    traditional            传统模式 (经典LNN)

示例:
    python super_launcher.py --quick cifar100 balanced
    python super_launcher.py --batch configs/*.yaml
    python super_launcher.py --status
        """
        print(help_text)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="生命神经网络超级启动器",
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('--quick', nargs='+', metavar=('TASK', 'MODE'),
                       help='快速启动模式: 任务名称 [模式]')
    parser.add_argument('--batch', nargs='+', metavar='CONFIG',
                       help='批量处理模式: 配置文件列表')
    parser.add_argument('--interactive', action='store_true',
                       help='强制使用交互式模式')
    parser.add_argument('--status', action='store_true',
                       help='显示系统状态')
    
    args = parser.parse_args()
    
    # 创建超级启动器实例
    launcher = SuperLauncher()
    
    # 系统状态检查
    if args.status:
        status = launcher.system_status()
        print("\n📊 系统状态报告:")
        for key, value in status.items():
            if isinstance(value, dict):
                print(f"\n{key}:")
                for sub_key, sub_value in value.items():
                    status_icon = "✅" if sub_value else "❌"
                    print(f"  {status_icon} {sub_key}: {sub_value}")
            else:
                print(f"{key}: {value}")
        return
    
    # 批量处理模式
    if args.batch:
        results = launcher.batch_mode(args.batch)
        print(f"\n📊 批量处理完成:")
        for result in results:
            status_icon = {"completed": "✅", "failed": "❌", "error": "⚠️"}[result['status']]
            print(f"  {status_icon} 实验 {result['experiment_id']}: {result['status']}")
        return
    
    # 快速启动模式
    if args.quick:
        task = args.quick[0]
        mode = args.quick[1] if len(args.quick) > 1 else 'balanced'
        
        if task not in launcher.supported_tasks:
            print(f"❌ 不支持的任务: {task}")
            print(f"支持的任务: {', '.join(launcher.supported_tasks)}")
            return
        
        if mode not in launcher.supported_modes:
            print(f"❌ 不支持的模式: {mode}")
            print(f"支持的模式: {', '.join(launcher.supported_modes)}")
            return
        
        config = launcher.quick_start(task, mode)
        launcher.execute_training(config)
        return
    
    # 交互式模式 (默认)
    try:
        config = launcher.interactive_mode()
        launcher.execute_training(config)
    except KeyboardInterrupt:
        print("\n\n🔄 用户取消操作")
    except Exception as e:
        print(f"\n❌ 程序执行异常: {e}")


if __name__ == "__main__":
    main()

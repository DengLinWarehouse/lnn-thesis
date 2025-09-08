#!/usr/bin/env python3
"""
生命神经网络技术 - 统一训练启动器

这是生命神经网络技术的主要入口文件，提供：
1. 新手友好的交互式配置选择
2. 统一的训练任务启动
3. 自动化的配置管理
4. 清晰的使用流程指导

作者：DengLinWarehouse
版本：v2.0 - 新手友好版
"""

import argparse
import sys
import json
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import yaml

# 项目路径配置
PROJECT_ROOT = Path(__file__).parent
sys.path.append(str(PROJECT_ROOT))

# 导入配置管理器
from life_NN.configs.config_manager import LNNConfigManager


class MasterLauncher:
    """生命神经网络技术统一启动器"""
    
    def __init__(self):
        self.config_manager = LNNConfigManager()
        self.available_tasks = {
            "cifar100": "CIFAR-100图像分类 (推荐新手)",
            "ptb": "Penn Treebank语言模型",
            "creditcardfraud": "信用卡欺诈检测"
        }
        self.available_modes = {
            "beginner": "新手模式 - 简化配置，快速上手",
            "balanced": "平衡模式 - 性能与易用性平衡",
            "advanced": "高级模式 - 全功能开启",
            "traditional": "传统模式 - 原始LNN无准确率指导"
        }
        
    def show_welcome(self):
        """显示欢迎信息"""
        print("=" * 80)
        print("🧠 生命神经网络技术 - 统一训练启动器")
        print("   Life Neural Network Technology - Master Launcher")
        print("=" * 80)
        print()
        print("🎯 技术特色：")
        print("  • 神经元级进化：训练中动态剪枝和再生神经元")
        print("  • 网络层级进化：自适应调整网络深度")
        print("  • 准确率指导：基于准确率敏感性的智能进化")
        print("  • 多目标优化：准确率、效率、泛化性综合优化")
        print()
        print("🚀 新手提示：选择'新手模式'可快速体验技术效果")
        print("📚 详细文档：请参考 '准确率指导LNN新手指南.md'")
        print()
    
    def interactive_mode(self) -> Dict:
        """交互式配置模式"""
        print("🔧 交互式配置向导")
        print("-" * 40)
        
        # 1. 选择任务
        print("\n📊 请选择训练任务：")
        for i, (task_id, description) in enumerate(self.available_tasks.items(), 1):
            print(f"  {i}. {description}")
        
        while True:
            try:
                choice = input("\n请输入选择 (1-3) [默认:1]: ").strip()
                if not choice:
                    choice = "1"
                task_index = int(choice) - 1
                if 0 <= task_index < len(self.available_tasks):
                    selected_task = list(self.available_tasks.keys())[task_index]
                    break
                else:
                    print("❌ 请输入有效的选择 (1-3)")
            except ValueError:
                print("❌ 请输入数字")
        
        print(f"✅ 已选择：{self.available_tasks[selected_task]}")
        
        # 2. 选择模式
        print("\n🎛️ 请选择训练模式：")
        for i, (mode_id, description) in enumerate(self.available_modes.items(), 1):
            print(f"  {i}. {description}")
        
        while True:
            try:
                choice = input("\n请输入选择 (1-4) [默认:1]: ").strip()
                if not choice:
                    choice = "1"
                mode_index = int(choice) - 1
                if 0 <= mode_index < len(self.available_modes):
                    selected_mode = list(self.available_modes.keys())[mode_index]
                    break
                else:
                    print("❌ 请输入有效的选择 (1-4)")
            except ValueError:
                print("❌ 请输入数字")
        
        print(f"✅ 已选择：{self.available_modes[selected_mode]}")
        
        # 3. 基础参数设置
        print("\n⚙️ 基础参数设置 (可直接回车使用默认值)：")
        
        # 训练轮数
        default_epochs = 50 if selected_mode == "beginner" else 100
        while True:
            try:
                epochs_input = input(f"训练轮数 [默认:{default_epochs}]: ").strip()
                epochs = int(epochs_input) if epochs_input else default_epochs
                if epochs > 0:
                    break
                else:
                    print("❌ 训练轮数必须大于0")
            except ValueError:
                print("❌ 请输入有效数字")
        
        # 批次大小
        default_batch_size = 128
        while True:
            try:
                batch_input = input(f"批次大小 [默认:{default_batch_size}]: ").strip()
                batch_size = int(batch_input) if batch_input else default_batch_size
                if batch_size > 0:
                    break
                else:
                    print("❌ 批次大小必须大于0")
            except ValueError:
                print("❌ 请输入有效数字")
        
        # 设备选择
        print("\n🖥️ 计算设备选择：")
        print("  1. 自动选择 (推荐)")
        print("  2. 强制使用CPU")
        print("  3. 强制使用GPU")
        
        while True:
            device_choice = input("请选择 (1-3) [默认:1]: ").strip()
            if not device_choice:
                device_choice = "1"
            if device_choice == "1":
                device = "auto"
                break
            elif device_choice == "2":
                device = "cpu"
                break
            elif device_choice == "3":
                device = "cuda"
                break
            else:
                print("❌ 请输入有效选择 (1-3)")
        
        return {
            "task": selected_task,
            "mode": selected_mode,
            "epochs": epochs,
            "batch_size": batch_size,
            "device": device
        }
    
    def quick_mode(self, task: str, mode: str = "beginner") -> Dict:
        """快速模式配置"""
        return {
            "task": task,
            "mode": mode,
            "epochs": 50 if mode == "beginner" else 100,
            "batch_size": 128,
            "device": "auto"
        }
    
    def generate_config(self, params: Dict) -> Path:
        """生成配置文件"""
        print(f"\n📝 正在生成配置文件...")
        
        # 创建配置
        if params["mode"] == "traditional":
            # 传统LNN模式
            config_path = PROJECT_ROOT / "life_NN" / "configs" / "tasks" / f"{params['task']}.yaml"
        else:
            # 准确率指导模式
            config_path = self.config_manager.create_accuracy_guided_config(
                task=params["task"],
                mode=params["mode"],
                output_dir=str(PROJECT_ROOT / "life_NN" / "configs" / "tasks")
            )
        
        # 应用自定义参数
        self._apply_custom_params(config_path, params)
        
        print(f"✅ 配置文件已生成：{config_path}")
        return config_path
    
    def _apply_custom_params(self, config_path: Path, params: Dict):
        """应用自定义参数到配置文件"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # 更新基础参数
        if 'train' in config:
            config['train']['epochs'] = params['epochs']
            config['train']['batch_size'] = params['batch_size']
        elif 'training' in config:
            config['training']['epochs'] = params['epochs']
        
        if 'data' in config:
            config['data']['batch_size'] = params['batch_size']
        
        # 保存更新后的配置
        with open(config_path, 'w', encoding='utf-8') as f:
            yaml.dump(config, f, default_flow_style=False, allow_unicode=True, indent=2)
    
    def run_training(self, config_path: Path, device: str = "auto") -> bool:
        """运行训练"""
        print(f"\n🚀 开始训练...")
        print(f"配置文件：{config_path}")
        print(f"计算设备：{device}")
        print("-" * 60)
        
        try:
            # 使用统一训练脚本
            cmd = [
                sys.executable,
                str(PROJECT_ROOT / "life_NN" / "run_unified_experiment.py"),
                "--config", str(config_path),
                "--device", device
            ]
            
            # 运行训练
            result = subprocess.run(cmd, cwd=PROJECT_ROOT)
            
            if result.returncode == 0:
                print("\n✅ 训练完成！")
                return True
            else:
                print(f"\n❌ 训练失败，退出码：{result.returncode}")
                return False
                
        except Exception as e:
            print(f"\n💥 训练过程出错：{e}")
            return False
    
    def show_next_steps(self, task: str):
        """显示后续步骤指引"""
        print("\n" + "=" * 80)
        print("🎉 后续步骤指引")
        print("=" * 80)
        
        print(f"\n📊 查看训练结果：")
        print(f"  • 训练日志：life_NN/experiments/{task}/logs/")
        print(f"  • 模型检查点：life_NN/experiments/{task}/checkpoints/")
        
        print(f"\n📈 分析训练结果：")
        print(f"  python -m analyze_logs")
        print(f"  (选择交互式分析，自动发现您的训练日志)")
        
        print(f"\n🔍 高级分析：")
        print(f"  python historical_data_analysis/run_dashboard.py")
        print(f"  (启动交互式仪表板，查看详细分析)")
        
        print(f"\n📚 更多功能：")
        print(f"  • 准确率指导配置：查看 '准确率指导LNN新手指南.md'")
        print(f"  • 层级动态变化：查看 'analyze_logs/LAYER_DYNAMICS_ANALYSIS_GUIDE.md'")
        print(f"  • 训练模式详解：查看 '训练模式操作手册.md'")
        
        print(f"\n💡 技术支持：")
        print(f"  • 项目文档：查看 'life_neural_network.md'")
        print(f"  • 常见问题：查看 'log.md' 和相关文档")
        print(f"  • 技术对比：查看 '技术对比要点.md'")
    
    def run(self, args):
        """主运行方法"""
        try:
            # 显示欢迎信息
            self.show_welcome()
            
            # 根据参数选择模式
            if args.interactive:
                params = self.interactive_mode()
            elif args.task:
                params = self.quick_mode(args.task, args.mode)
            else:
                # 默认进入交互模式
                params = self.interactive_mode()
            
            # 显示配置摘要
            print(f"\n📋 配置摘要：")
            print(f"  任务：{self.available_tasks[params['task']]}")
            print(f"  模式：{self.available_modes[params['mode']]}")
            print(f"  训练轮数：{params['epochs']}")
            print(f"  批次大小：{params['batch_size']}")
            print(f"  计算设备：{params['device']}")
            
            # 确认开始
            if not args.yes:
                confirm = input(f"\n是否开始训练？(y/N): ").strip().lower()
                if confirm not in ['y', 'yes', '是']:
                    print("❌ 已取消训练")
                    return False
            
            # 生成配置并运行训练
            config_path = self.generate_config(params)
            success = self.run_training(config_path, params['device'])
            
            if success:
                self.show_next_steps(params['task'])
                return True
            else:
                return False
                
        except KeyboardInterrupt:
            print("\n\n⏹️ 用户中断操作")
            return False
        except Exception as e:
            print(f"\n💥 意外错误：{e}")
            import traceback
            traceback.print_exc()
            return False


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="生命神经网络技术统一启动器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 交互式模式 (推荐新手)
  python master_launcher.py
  
  # 快速启动CIFAR-100新手模式
  python master_launcher.py --task cifar100 --mode beginner --yes
  
  # 快速启动平衡模式
  python master_launcher.py --task cifar100 --mode balanced
  
  # 传统LNN模式
  python master_launcher.py --task cifar100 --mode traditional
  
  # 强制交互模式
  python master_launcher.py --interactive

技术模式说明:
  beginner      新手模式 - 简化配置，训练50轮，快速体验
  balanced      平衡模式 - 准确率指导开启，性能与易用性平衡
  advanced      高级模式 - 全功能开启，包括敏感性分析
  traditional   传统模式 - 原始LNN，无准确率指导

支持任务:
  cifar100         CIFAR-100图像分类 (推荐新手)
  ptb              Penn Treebank语言模型  
  creditcardfraud  信用卡欺诈检测
        """
    )
    
    # 基础参数
    parser.add_argument("--interactive", action="store_true", 
                       help="强制进入交互式配置模式")
    parser.add_argument("--task", choices=["cifar100", "ptb", "creditcardfraud"],
                       help="选择训练任务")
    parser.add_argument("--mode", choices=["beginner", "balanced", "advanced", "traditional"],
                       default="beginner", help="选择训练模式")
    parser.add_argument("--yes", "-y", action="store_true",
                       help="自动确认，跳过交互确认")
    
    # 隐藏的高级参数
    parser.add_argument("--config-only", action="store_true",
                       help="仅生成配置文件，不运行训练")
    parser.add_argument("--dry-run", action="store_true",
                       help="干运行模式，仅验证配置")
    
    args = parser.parse_args()
    
    # 创建并运行启动器
    launcher = MasterLauncher()
    
    if args.config_only:
        # 仅生成配置
        params = launcher.quick_mode(args.task, args.mode)
        config_path = launcher.generate_config(params)
        print(f"✅ 配置文件已生成：{config_path}")
        return 0
    
    # 正常运行
    success = launcher.run(args)
    return 0 if success else 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)

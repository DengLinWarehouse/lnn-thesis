#!/usr/bin/env python3
"""
新手友好的交互式分析器
提供用户友好的界面和引导式操作
"""

import os
import sys
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import json

try:
    import colorama
    from colorama import Fore, Back, Style
    colorama.init(autoreset=True)
    HAS_COLOR = True
except ImportError:
    # 如果没有colorama，使用空字符串
    class _FakeColor:
        RED = GREEN = YELLOW = BLUE = MAGENTA = CYAN = WHITE = ""
        RESET = BRIGHT = ""
        RESET_ALL = ""
    
    Fore = Back = Style = _FakeColor()
    HAS_COLOR = False

from .main_analyzer import analyze_and_plot, analyze_multiple_experiments
from .core.log_loader import load_log_data
from .core.config_inference import load_config_from_path
from .core.error_handler import error_handler, safe_execute, check_file_exists


class InteractiveAnalyzer:
    """交互式分析器 - 新手友好版本"""
    
    def __init__(self):
        self.title = "🧠 Life Neural Network 训练日志分析工具"
        self.version = "v2.0 - 新手友好版"
        
    def run(self):
        """运行交互式分析器"""
        # 首先检查环境
        self.check_environment()
        
        self.show_welcome()
        
        while True:
            choice = self.show_main_menu()
            
            if choice == "1":
                self.quick_analysis()
            elif choice == "2":
                self.guided_analysis()
            elif choice == "3":
                self.batch_analysis()
            elif choice == "4":
                self.view_help()
            elif choice == "5":
                self.show_examples()
            elif choice == "6":
                self.check_environment()
            elif choice == "0":
                self.show_goodbye()
                break
            else:
                self.print_error("❌ 无效选择，请重试！")
                
    def check_environment(self):
        """检查运行环境"""
        print(f"\n{Fore.BLUE}{Style.BRIGHT}🔍 环境检查")
        print("-" * 40)
        
        results = error_handler.validate_environment()
        error_handler.print_environment_report(results)
        
        if not results["overall_status"]:
            print(f"\n{Fore.YELLOW}⚠️ 建议先解决环境问题再继续使用")
            input(f"{Fore.CYAN}按回车键继续...")
        else:
            print(f"\n{Fore.GREEN}✅ 环境检查通过，可以正常使用！")
            if len(sys.argv) == 1:  # 只在默认启动时暂停
                input(f"{Fore.CYAN}按回车键继续...")
                
    def show_welcome(self):
        """显示欢迎信息"""
        print("\n" + "="*80)
        print(f"{Fore.CYAN}{Style.BRIGHT}{self.title}")
        print(f"{Fore.GREEN}{self.version}")
        print("="*80)
        print(f"{Fore.YELLOW}🎯 这个工具可以帮助您分析生命神经网络的训练日志")
        print(f"{Fore.YELLOW}📊 自动生成性能图表、压缩统计和对比分析")
        print(f"{Fore.YELLOW}🚀 支持CIFAR-100、PTB、信用卡欺诈检测等任务")
        print("="*80)
        
    def show_main_menu(self) -> str:
        """显示主菜单并获取用户选择"""
        print(f"\n{Fore.BLUE}{Style.BRIGHT}📋 请选择您想要的操作：")
        print(f"{Fore.WHITE}[1] 🚀 快速分析 (推荐新手)")
        print(f"{Fore.WHITE}[2] 🎯 引导式分析 (自定义选项)")
        print(f"{Fore.WHITE}[3] 📁 批量分析 (处理多个实验)")
        print(f"{Fore.WHITE}[4] ❓ 帮助文档")
        print(f"{Fore.WHITE}[5] 📚 查看示例")
        print(f"{Fore.WHITE}[6] 🔍 环境检查")
        print(f"{Fore.WHITE}[0] 🚪 退出")
        print("-" * 40)
        
        choice = input(f"{Fore.CYAN}请输入选择 (0-6): {Style.RESET_ALL}").strip()
        return choice
    
    def quick_analysis(self):
        """快速分析模式 - 适合新手"""
        print(f"\n{Fore.GREEN}{Style.BRIGHT}🚀 快速分析模式")
        print(f"{Fore.YELLOW}这个模式会自动寻找最新的训练日志并进行全面分析")
        print("-" * 50)
        
        # 自动搜索实验日志
        log_files = self.auto_discover_logs()
        
        if not log_files:
            self.print_error("❌ 未找到任何训练日志文件")
            print(f"{Fore.YELLOW}💡 请确保您在项目根目录下运行此工具")
            print(f"{Fore.YELLOW}💡 训练日志应该位于 life_NN/experiments/*/logs/ 目录下")
            return
            
        print(f"\n{Fore.GREEN}✅ 发现 {len(log_files)} 个实验日志:")
        for i, (task, path) in enumerate(log_files, 1):
            print(f"{Fore.WHITE}  {i}. {task}: {path}")
            
        print(f"\n{Fore.BLUE}📊 开始分析...")
        
        # 处理每个发现的日志
        success_count = 0
        for task, log_path in log_files:
            print(f"\n{Fore.CYAN}🔍 分析 {task} 任务...")
            
            # 首先检查文件
            file_ok, file_msg = check_file_exists(log_path)
            if not file_ok:
                self.print_error(file_msg)
                continue
            
            # 安全执行分析
            success, result, error_msg = safe_execute(
                analyze_and_plot,
                log_path,
                save_csv=True,
                context=f"快速分析 - {task}任务",
                file_path=log_path
            )
            
            if success:
                success_count += 1
                print(f"{Fore.GREEN}✅ {task} 分析完成！")
            else:
                print(error_msg)
                
        # 显示结果摘要
        print(f"\n{Fore.GREEN}{Style.BRIGHT}🎉 快速分析完成！")
        print(f"{Fore.WHITE}成功分析: {success_count}/{len(log_files)} 个实验")
        
        if success_count > 0:
            print(f"\n{Fore.YELLOW}📁 分析结果保存位置:")
            print(f"{Fore.WHITE}  - CSV文件: historical_data_analysis/")
            print(f"{Fore.WHITE}  - 图表: life_NN/experiments/*/logs/")
            print(f"{Fore.WHITE}  - 摘要: life_NN/experiments/*/logs/analysis_summary.json")
            
        input(f"\n{Fore.CYAN}按回车键返回主菜单...")
        
    def guided_analysis(self):
        """引导式分析模式"""
        print(f"\n{Fore.GREEN}{Style.BRIGHT}🎯 引导式分析模式")
        print(f"{Fore.YELLOW}我将引导您完成自定义分析设置")
        print("-" * 50)
        
        # 步骤1: 选择分析类型
        analysis_type = self.select_analysis_type()
        if not analysis_type:
            return
            
        # 步骤2: 选择日志文件
        log_files = self.select_log_files(analysis_type)
        if not log_files:
            return
            
        # 步骤3: 选择输出选项
        output_options = self.select_output_options()
        
        # 步骤4: 执行分析
        self.execute_guided_analysis(analysis_type, log_files, output_options)
        
    def select_analysis_type(self) -> Optional[str]:
        """选择分析类型"""
        print(f"\n{Fore.BLUE}📊 步骤1: 选择分析类型")
        print(f"{Fore.WHITE}[1] 单个实验分析 (分析特定实验的详细信息)")
        print(f"{Fore.WHITE}[2] 对比分析 (LNN vs 经典神经网络)")
        print(f"{Fore.WHITE}[3] 趋势分析 (多次实验的性能趋势)")
        
        choice = input(f"{Fore.CYAN}请选择 (1-3): {Style.RESET_ALL}").strip()
        
        type_map = {"1": "single", "2": "comparison", "3": "trend"}
        return type_map.get(choice)
        
    def select_log_files(self, analysis_type: str) -> List[Tuple[str, str]]:
        """选择日志文件"""
        print(f"\n{Fore.BLUE}📁 步骤2: 选择要分析的日志文件")
        
        # 发现可用的日志文件
        available_logs = self.discover_all_logs()
        
        if not available_logs:
            self.print_error("❌ 未找到任何日志文件")
            return []
            
        print(f"{Fore.GREEN}发现以下日志文件:")
        for i, (task, model_type, path) in enumerate(available_logs, 1):
            print(f"{Fore.WHITE}  [{i}] {task} ({model_type}): {path}")
            
        if analysis_type == "single":
            choice = input(f"{Fore.CYAN}请选择一个文件 (1-{len(available_logs)}): {Style.RESET_ALL}").strip()
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(available_logs):
                    selected = available_logs[idx]
                    return [(selected[0], selected[2])]  # (task, path)
            except ValueError:
                pass
            self.print_error("❌ 无效选择")
            return []
            
        elif analysis_type == "comparison":
            print(f"{Fore.YELLOW}💡 请选择LNN和经典NN的对应实验")
            # 简化：让用户选择任务，自动匹配LNN和经典NN
            tasks = list(set(log[0] for log in available_logs))
            print(f"{Fore.WHITE}可用任务:")
            for i, task in enumerate(tasks, 1):
                print(f"{Fore.WHITE}  [{i}] {task}")
                
            choice = input(f"{Fore.CYAN}请选择任务 (1-{len(tasks)}): {Style.RESET_ALL}").strip()
            try:
                idx = int(choice) - 1
                if 0 <= idx < len(tasks):
                    selected_task = tasks[idx]
                    # 找到该任务的LNN和经典NN日志
                    task_logs = [(log[0], log[2]) for log in available_logs if log[0] == selected_task]
                    return task_logs
            except ValueError:
                pass
            self.print_error("❌ 无效选择")
            return []
            
        else:  # trend
            print(f"{Fore.YELLOW}💡 选择多个文件进行趋势分析")
            choices = input(f"{Fore.CYAN}请输入文件编号，用逗号分隔 (如: 1,3,5): {Style.RESET_ALL}").strip()
            try:
                indices = [int(x.strip()) - 1 for x in choices.split(',')]
                selected = []
                for idx in indices:
                    if 0 <= idx < len(available_logs):
                        log = available_logs[idx]
                        selected.append((log[0], log[2]))  # (task, path)
                return selected
            except ValueError:
                self.print_error("❌ 无效输入格式")
                return []
                
    def select_output_options(self) -> Dict[str, bool]:
        """选择输出选项"""
        print(f"\n{Fore.BLUE}⚙️ 步骤3: 选择输出选项")
        
        options = {}
        
        # CSV保存
        choice = input(f"{Fore.CYAN}保存到CSV文件? (y/n, 默认: y): {Style.RESET_ALL}").strip().lower()
        options['save_csv'] = choice != 'n'
        
        # 图表生成
        choice = input(f"{Fore.CYAN}生成可视化图表? (y/n, 默认: y): {Style.RESET_ALL}").strip().lower()
        options['generate_plots'] = choice != 'n'
        
        # 详细报告
        choice = input(f"{Fore.CYAN}生成详细分析报告? (y/n, 默认: y): {Style.RESET_ALL}").strip().lower()
        options['detailed_report'] = choice != 'n'
        
        return options
        
    def execute_guided_analysis(self, analysis_type: str, log_files: List[Tuple[str, str]], options: Dict[str, bool]):
        """执行引导式分析"""
        print(f"\n{Fore.GREEN}{Style.BRIGHT}🚀 开始执行分析...")
        print(f"{Fore.YELLOW}分析类型: {analysis_type}")
        print(f"{Fore.YELLOW}文件数量: {len(log_files)}")
        
        try:
            if analysis_type == "single":
                task, log_path = log_files[0]
                analyze_and_plot(log_path, save_csv=options['save_csv'])
                
            elif analysis_type == "comparison":
                # 找到LNN和经典NN文件
                lnn_file = None
                classic_file = None
                
                for task, path in log_files:
                    if "life_NN" in path:
                        lnn_file = path
                    elif "classic_NN" in path:
                        classic_file = path
                        
                if lnn_file:
                    analyze_and_plot(lnn_file, classic_file, save_csv=options['save_csv'])
                else:
                    self.print_error("❌ 未找到LNN文件进行对比")
                    return
                    
            elif analysis_type == "trend":
                # 批量分析多个文件
                patterns = [path for task, path in log_files]
                analyze_multiple_experiments(patterns, save_csv=options['save_csv'])
                
            print(f"\n{Fore.GREEN}{Style.BRIGHT}✅ 分析完成！")
            
            if options['detailed_report']:
                print(f"\n{Fore.BLUE}📄 生成详细报告...")
                self.generate_summary_report(log_files)
                
        except Exception as e:
            self.print_error(f"❌ 分析失败: {str(e)}")
            
        input(f"\n{Fore.CYAN}按回车键返回主菜单...")
        
    def batch_analysis(self):
        """批量分析模式"""
        print(f"\n{Fore.GREEN}{Style.BRIGHT}📁 批量分析模式")
        print(f"{Fore.YELLOW}自动分析所有可用的实验日志")
        print("-" * 50)
        
        # 确认操作
        confirm = input(f"{Fore.CYAN}这将分析所有找到的日志文件，是否继续? (y/n): {Style.RESET_ALL}").strip().lower()
        if confirm != 'y':
            return
            
        patterns = [
            "life_NN/experiments/*/logs/training_data_*.json",
            "classic_NN/experiments/*/logs/training_data_*.json",
        ]
        
        print(f"\n{Fore.BLUE}🔍 搜索实验日志...")
        
        try:
            analyze_multiple_experiments(patterns, save_csv=True)
            print(f"\n{Fore.GREEN}{Style.BRIGHT}✅ 批量分析完成！")
        except Exception as e:
            self.print_error(f"❌ 批量分析失败: {str(e)}")
            
        input(f"\n{Fore.CYAN}按回车键返回主菜单...")
        
    def view_help(self):
        """查看帮助文档"""
        print(f"\n{Fore.GREEN}{Style.BRIGHT}❓ 帮助文档")
        print("="*60)
        
        help_sections = [
            ("🎯 工具简介", [
                "这是一个用于分析生命神经网络训练日志的工具",
                "支持性能分析、神经元压缩统计、层级动态变化分析",
                "自动生成图表和CSV报告，便于论文撰写和结果展示"
            ]),
            ("📁 文件要求", [
                "训练日志格式: JSON (training_data_*.json)",
                "存放位置: life_NN/experiments/<task>/logs/",
                "支持任务: cifar100, ptb, creditcardfraud",
                "配置文件: 自动从同目录推断"
            ]),
            ("📊 分析内容", [
                "基础性能: 准确率、损失、训练曲线",
                "LNN特性: 神经元压缩率、生命周期统计",
                "层级动态: 网络结构变化、层级生长/死亡",
                "效率指标: 训练速度、内存使用、吞吐量"
            ]),
            ("🚀 使用建议", [
                "新手推荐: 使用'快速分析'模式",
                "自定义需求: 使用'引导式分析'",
                "批量处理: 使用'批量分析'模式",
                "问题排查: 查看生成的error.log文件"
            ])
        ]
        
        for title, items in help_sections:
            print(f"\n{Fore.BLUE}{Style.BRIGHT}{title}")
            for item in items:
                print(f"{Fore.WHITE}  • {item}")
                
        input(f"\n{Fore.CYAN}按回车键返回主菜单...")
        
    def show_examples(self):
        """显示使用示例"""
        print(f"\n{Fore.GREEN}{Style.BRIGHT}📚 使用示例")
        print("="*60)
        
        examples = [
            ("快速分析CIFAR-100实验", [
                "1. 选择菜单选项 [1] 快速分析",
                "2. 工具自动找到最新的CIFAR-100日志",
                "3. 生成性能图表和压缩统计",
                "4. 结果保存到 historical_data_analysis/"
            ]),
            ("对比LNN vs 经典NN", [
                "1. 选择菜单选项 [2] 引导式分析",
                "2. 选择 '对比分析'",
                "3. 选择要对比的任务 (如 cifar100)",
                "4. 工具自动匹配LNN和经典NN结果",
                "5. 生成对比图表和统计报告"
            ]),
            ("分析训练趋势", [
                "1. 进行多次实验，生成多个日志文件",
                "2. 选择菜单选项 [2] 引导式分析",
                "3. 选择 '趋势分析'",
                "4. 选择多个实验文件",
                "5. 查看性能随时间的变化趋势"
            ]),
            ("排查分析问题", [
                "1. 检查日志文件是否存在且格式正确",
                "2. 确保配置文件在相同目录",
                "3. 查看终端错误信息",
                "4. 检查Python依赖是否安装完整",
                "5. 使用'快速分析'模式测试基本功能"
            ])
        ]
        
        for title, steps in examples:
            print(f"\n{Fore.BLUE}{Style.BRIGHT}📋 {title}")
            for i, step in enumerate(steps, 1):
                print(f"{Fore.WHITE}  {i}. {step}")
                
        input(f"\n{Fore.CYAN}按回车键返回主菜单...")
        
    def show_goodbye(self):
        """显示退出信息"""
        print(f"\n{Fore.GREEN}{Style.BRIGHT}👋 感谢使用生命神经网络分析工具！")
        print(f"{Fore.YELLOW}🎯 如有问题，请查看帮助文档或联系开发团队")
        print(f"{Fore.CYAN}🚀 祝您的研究工作顺利！")
        print("="*50)
        
    def auto_discover_logs(self) -> List[Tuple[str, str]]:
        """自动发现训练日志"""
        log_files = []
        
        # 搜索模式
        search_patterns = [
            "life_NN/experiments/cifar100/logs/training_data_*.json",
            "life_NN/experiments/ptb/logs/training_data_*.json", 
            "life_NN/experiments/credit*/logs/training_data_*.json",
        ]
        
        for pattern in search_patterns:
            found_files = list(Path().glob(pattern))
            for file_path in found_files:
                # 推断任务类型
                task = self.infer_task_from_path(str(file_path))
                if task != "unknown":
                    log_files.append((task, str(file_path)))
                    
        return log_files
        
    def discover_all_logs(self) -> List[Tuple[str, str, str]]:
        """发现所有可用日志 - 返回 (task, model_type, path)"""
        all_logs = []
        
        # 搜索LNN日志
        lnn_patterns = [
            "life_NN/experiments/*/logs/training_data_*.json",
        ]
        
        # 搜索经典NN日志
        classic_patterns = [
            "classic_NN/experiments/*/logs/training_data_*.json",
        ]
        
        for pattern in lnn_patterns:
            for file_path in Path().glob(pattern):
                task = self.infer_task_from_path(str(file_path))
                if task != "unknown":
                    all_logs.append((task, "life_NN", str(file_path)))
                    
        for pattern in classic_patterns:
            for file_path in Path().glob(pattern):
                task = self.infer_task_from_path(str(file_path))
                if task != "unknown":
                    all_logs.append((task, "classic_NN", str(file_path)))
                    
        return all_logs
        
    def infer_task_from_path(self, path: str) -> str:
        """从路径推断任务类型"""
        path_lower = path.lower()
        if "cifar100" in path_lower:
            return "cifar100"
        elif "ptb" in path_lower:
            return "ptb"
        elif "credit" in path_lower:
            return "creditcardfraud"
        else:
            return "unknown"
            
    def generate_summary_report(self, log_files: List[Tuple[str, str]]):
        """生成汇总报告"""
        print(f"{Fore.BLUE}📊 生成汇总报告...")
        
        report_data = {
            "analysis_summary": {
                "total_experiments": len(log_files),
                "tasks_analyzed": list(set(task for task, _ in log_files)),
                "timestamp": str(Path().cwd()),
            },
            "files_processed": [{"task": task, "path": path} for task, path in log_files]
        }
        
        report_path = Path("analysis_summary_report.json")
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report_data, f, indent=2, ensure_ascii=False)
            
        print(f"{Fore.GREEN}✅ 汇总报告已保存: {report_path}")
        
    def print_error(self, message: str):
        """打印错误信息"""
        print(f"{Fore.RED}{Style.BRIGHT}{message}{Style.RESET_ALL}")


def run_interactive():
    """运行交互式分析器"""
    try:
        analyzer = InteractiveAnalyzer()
        analyzer.run()
    except KeyboardInterrupt:
        print(f"\n{Fore.YELLOW}👋 已取消操作，再见！")
    except Exception as e:
        print(f"\n{Fore.RED}❌ 程序异常: {str(e)}")
        print(f"{Fore.YELLOW}💡 请尝试重新运行或联系技术支持")


if __name__ == "__main__":
    run_interactive()

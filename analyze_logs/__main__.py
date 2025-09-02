"""
analyze_logs包的命令行入口

支持多种运行模式：
- 默认模式：单一实验分析
- 批量模式：批量分析多个实验
- 聚合模式：多种子实验聚合
"""
import sys
from .main_analyzer import analyze_and_plot, analyze_multiple_experiments
from .analysis.aggregator import aggregate_seeds


def main():
    """主函数"""
    if len(sys.argv) > 1 and sys.argv[1] == "--batch":
        # 批量模式：分析所有可能的实验日志
        print("运行批量分析模式...")
        
        batch_patterns = [
            "life_NN/experiments/*/logs/training_data_*.json",
            "classic_NN/experiments/*/logs/training_data_*.json",
        ]
        
        analyze_multiple_experiments(batch_patterns, save_csv=True)
        
    elif len(sys.argv) > 1 and sys.argv[1] == "--single":
        # 单一实验分析模式
        LNN_LOG_PATH = "life_NN/experiments/cifar100/logs/training_data_0.json"
        CLASSIC_NN_LOG_PATH = "classic_NN/experiments/cifar100/logs/training_data_0.json"

        print("运行单一实验分析模式...")
        analyze_and_plot(LNN_LOG_PATH, CLASSIC_NN_LOG_PATH, save_csv=True)
        
    elif len(sys.argv) > 1 and sys.argv[1] == "--aggregate-seeds":
        # 聚合多种子模式
        print("运行多种子聚合模式...")
        aggregate_seeds(task="cifar100", model_type="life_NN")
        aggregate_seeds(task="cifar100", model_type="classic_NN")
        
    elif len(sys.argv) > 1 and sys.argv[1] == "--help":
        # 帮助信息
        print_help()
        
    else:
        # 默认模式：单一实验分析，但包含CSV保存
        print("运行默认分析模式（单一实验 + CSV保存）...")
        print("使用 --help 查看所有可用选项")
        
        LNN_LOG_PATH = "life_NN/experiments/cifar100/logs/training_data_0.json"
        CLASSIC_NN_LOG_PATH = "classic_NN/experiments/cifar100/logs/training_data_0.json"
        
        analyze_and_plot(LNN_LOG_PATH, CLASSIC_NN_LOG_PATH, save_csv=True)


def print_help():
    """打印帮助信息"""
    help_text = """
训练日志分析工具 - 使用指南

用法：
    python -m analyze_logs [选项]

选项：
    (无参数)         默认模式：分析单一实验并保存CSV
    --single         单一实验分析模式（与默认相同）
    --batch          批量分析模式：分析所有找到的实验日志
    --aggregate-seeds 多种子聚合模式：聚合同任务的多个种子结果
    --help           显示此帮助信息

示例：
    # 默认分析
    python -m analyze_logs
    
    # 批量分析所有实验
    python -m analyze_logs --batch
    
    # 聚合多种子结果
    python -m analyze_logs --aggregate-seeds

功能说明：
    - 自动加载JSON格式的训练日志
    - 智能推断配置文件和任务类型
    - 生成训练曲线和性能图表
    - 保存结果到历史CSV文件
    - 支持LNN特有的结构分析
    - 提供LNN与经典NN的对比分析

输出文件：
    - CSV文件：historical_data_analysis/<model_type>_experiments/<task>_experiments.csv
    - 图表：直接显示或保存到实验目录
    - 摘要：experiments/<task>/logs/analysis_summary.json
"""
    print(help_text)


if __name__ == "__main__":
    main()

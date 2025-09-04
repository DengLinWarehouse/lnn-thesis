"""
analyze_logs包的命令行入口

支持多种运行模式：
- 新手友好模式：交互式界面（推荐）
- 传统模式：命令行参数
- 批量模式：批量分析多个实验
- 聚合模式：多种子实验聚合
"""
import sys
from .main_analyzer import analyze_and_plot, analyze_multiple_experiments
from .analysis.aggregator import aggregate_seeds


def main():
    """主函数"""
    # 新增：检查是否为新手友好模式
    if len(sys.argv) > 1 and sys.argv[1] == "--interactive":
        # 交互式模式（新手友好）
        from .interactive_analyzer import run_interactive
        run_interactive()
        return
        
    # 新增：无参数时默认进入交互模式
    if len(sys.argv) == 1:
        print("🎯 欢迎使用生命神经网络分析工具！")
        print("💡 正在启动新手友好的交互模式...")
        print("💻 如需使用传统命令行模式，请使用 --help 查看选项")
        print()
        
        from .interactive_analyzer import run_interactive
        run_interactive()
        return
    
    # 传统命令行模式
    if sys.argv[1] == "--batch":
        # 批量模式：分析所有可能的实验日志
        print("运行批量分析模式...")
        
        batch_patterns = [
            "life_NN/experiments/*/logs/training_data_*.json",
            "classic_NN/experiments/*/logs/training_data_*.json",
        ]
        
        analyze_multiple_experiments(batch_patterns, save_csv=True)
        
    elif sys.argv[1] == "--single":
        # 单一实验分析模式
        LNN_LOG_PATH = "life_NN/experiments/cifar100/logs/training_data_0.json"
        CLASSIC_NN_LOG_PATH = "classic_NN/experiments/cifar100/logs/training_data_0.json"

        print("运行单一实验分析模式...")
        analyze_and_plot(LNN_LOG_PATH, CLASSIC_NN_LOG_PATH, save_csv=True)
        
    elif sys.argv[1] == "--aggregate-seeds":
        # 聚合多种子模式
        print("运行多种子聚合模式...")
        aggregate_seeds(task="cifar100", model_type="life_NN")
        aggregate_seeds(task="cifar100", model_type="classic_NN")
        
    elif sys.argv[1] == "--help":
        # 帮助信息
        print_help()
        
    elif sys.argv[1] == "--legacy":
        # 传统默认模式
        print("运行传统分析模式（单一实验 + CSV保存）...")
        
        LNN_LOG_PATH = "life_NN/experiments/cifar100/logs/training_data_0.json"
        CLASSIC_NN_LOG_PATH = "classic_NN/experiments/cifar100/logs/training_data_0.json"
        
        analyze_and_plot(LNN_LOG_PATH, CLASSIC_NN_LOG_PATH, save_csv=True)
        
    else:
        print(f"❌ 未知参数: {sys.argv[1]}")
        print("💡 使用 --help 查看可用选项，或直接运行进入交互模式")
        print_help()


def print_help():
    """打印帮助信息"""
    help_text = """
🧠 生命神经网络训练日志分析工具 - 使用指南

🎯 推荐用法（新手友好）：
    python -m analyze_logs                    # 启动交互式界面（推荐！）

📱 交互模式选项：
    --interactive        显式启动交互式界面
    
⚙️ 传统命令行选项：
    --single            单一实验分析模式
    --batch             批量分析模式：分析所有找到的实验日志
    --aggregate-seeds   多种子聚合模式：聚合同任务的多个种子结果
    --legacy            传统默认模式（向后兼容）
    --help              显示此帮助信息

📚 使用示例：
    # 🚀 新手推荐：交互式界面
    python -m analyze_logs
    
    # 📁 批量分析所有实验
    python -m analyze_logs --batch
    
    # 🔬 聚合多种子结果
    python -m analyze_logs --aggregate-seeds
    
    # 💻 传统单一实验分析
    python -m analyze_logs --single

🎨 功能亮点：
    ✅ 新手友好的交互式界面
    ✅ 自动发现和分析训练日志
    ✅ 智能推断配置文件和任务类型
    ✅ 生成精美的训练曲线和性能图表
    ✅ 自动保存结果到历史CSV文件
    ✅ 支持LNN特有的神经元压缩分析
    ✅ 🆕 层级动态变化分析和可视化
    ✅ 提供LNN与经典NN的详细对比分析

📂 输出文件位置：
    📊 CSV报告：historical_data_analysis/<model_type>_experiments/<task>_experiments.csv
    📈 可视化图表：life_NN/experiments/<task>/logs/*.png
    📄 分析摘要：life_NN/experiments/<task>/logs/analysis_summary.json
    🔍 层级动态分析：life_NN/experiments/<task>/logs/layer_dynamics_*.png

💡 使用提示：
    • 首次使用建议直接运行 'python -m analyze_logs' 体验交互界面
    • 确保在项目根目录下运行（包含life_NN/目录）
    • 支持的任务：cifar100, ptb, creditcardfraud
    • 如遇问题，请检查训练日志文件是否存在且格式正确
"""
    print(help_text)


if __name__ == "__main__":
    main()

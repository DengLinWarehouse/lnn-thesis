"""
统一分析工具启动器

提供所有分析工具的统一入口点
"""

import sys
from pathlib import Path
import argparse

# 添加项目路径
sys.path.append(str(Path(__file__).parent.parent))

from data_analysis.manager import DataAnalysisManager


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="生命神经网络数据分析工具")
    
    parser.add_argument("--task", default="cifar100", choices=["cifar100", "credit", "ptb"],
                       help="分析任务")
    parser.add_argument("--analysis", required=True,
                       choices=["sensitivity", "lifecycle", "evolution", "comparison", "report"],
                       help="分析类型")
    parser.add_argument("--sessions", nargs="*", help="指定分析的训练会话ID")
    parser.add_argument("--output", help="输出目录")
    
    args = parser.parse_args()
    
    # 创建分析管理器
    analyzer = DataAnalysisManager(args.task)
    
    # 获取会话列表
    if args.sessions:
        sessions = args.sessions
    else:
        sessions = analyzer.get_available_sessions()[:5]  # 默认使用最近5个会话
    
    if not sessions:
        print(f"❌ 未找到 {args.task} 任务的训练会话")
        return 1
    
    print(f"🔍 分析任务: {args.task}")
    print(f"📊 分析类型: {args.analysis}")
    print(f"📁 会话数量: {len(sessions)}")
    
    try:
        # 根据分析类型调用相应方法
        if args.analysis == "sensitivity":
            result = analyzer.run_hyperparameter_analysis("sensitivity_analysis", sessions)
        elif args.analysis == "lifecycle":
            result = analyzer.run_lnn_technology_analysis("neuron_lifecycle", sessions)
        elif args.analysis == "evolution":
            result = analyzer.run_lnn_technology_analysis("network_evolution", sessions)
        elif args.analysis == "comparison":
            result = analyzer.run_comparative_analysis("classic_nn", sessions)
        elif args.analysis == "report":
            result = analyzer.generate_optimization_report(sessions)
        else:
            print(f"❌ 不支持的分析类型: {args.analysis}")
            return 1
        
        print(f"✅ 分析完成: {result}")
        return 0
        
    except Exception as e:
        print(f"❌ 分析失败: {e}")
        return 1


if __name__ == "__main__":
    exit(main())

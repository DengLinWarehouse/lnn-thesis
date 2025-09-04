#!/usr/bin/env python3
"""
测试层级动态变化分析功能

用于验证新增的层级动态变化分析和可视化功能是否正常工作。

作者：DengLinWarehouse
"""
import sys
from pathlib import Path

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from analyze_logs.main_analyzer import analyze_and_plot


def test_layer_dynamics_analysis():
    """测试层级动态变化分析功能"""
    print("=" * 80)
    print("测试层级动态变化分析功能")
    print("=" * 80)
    
    # 测试路径
    lnn_log_path = "life_NN/experiments/cifar100/logs/training_data_0.json"
    classic_log_path = "classic_NN/experiments/cifar100/logs/training_data_0.json"
    
    # 检查文件是否存在
    if not Path(lnn_log_path).exists():
        print(f"❌ LNN日志文件不存在: {lnn_log_path}")
        return False
    
    print(f"✅ 找到LNN日志文件: {lnn_log_path}")
    
    if Path(classic_log_path).exists():
        print(f"✅ 找到经典NN日志文件: {classic_log_path}")
    else:
        print(f"⚠️  经典NN日志文件不存在: {classic_log_path}")
        classic_log_path = None
    
    try:
        # 运行分析
        print("\n开始分析...")
        analyze_and_plot(lnn_log_path, classic_log_path, save_csv=False)
        print("\n✅ 分析完成！")
        return True
        
    except Exception as e:
        print(f"\n❌ 分析失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主函数"""
    success = test_layer_dynamics_analysis()
    
    if success:
        print("\n🎉 层级动态变化分析功能测试通过！")
        print("\n生成的文件:")
        print("  - layer_dynamics_overview.png: 层级动态变化概览图")
        print("  - layer_dynamics_detailed.png: 层级动态变化详细分析图")
        print("  - analysis_summary.json: 包含层级动态变化摘要的分析报告")
    else:
        print("\n💥 测试失败，请检查错误信息")
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/bin/bash
# ============================================================================
# 生命神经网络全功能集成测试 - Linux/Mac启动脚本
# ============================================================================

echo ""
echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  🧬 生命神经网络全功能集成测试                              ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

# 切换到脚本所在目录
cd "$(dirname "$0")"

# 激活conda虚拟环境
echo "🔧 激活虚拟环境: life_nn"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate life_nn
if [ $? -ne 0 ]; then
    echo "❌ 虚拟环境激活失败，请确保已创建 life_nn 环境"
    echo "💡 创建命令: conda create -n life_nn python=3.9"
    exit 1
fi

# 检查Python环境
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3未安装或不在PATH中"
    exit 1
fi

echo "✅ Python环境检测完成"
echo ""

# 运行集成测试
echo "🚀 启动集成测试..."
echo ""
python3 run_full_integration_test.py

# 检查退出码
if [ $? -eq 0 ]; then
    echo ""
    echo "✅ 集成测试完成！"
else
    echo ""
    echo "❌ 集成测试失败，请查看日志"
fi


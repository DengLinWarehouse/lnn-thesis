#!/bin/bash
# CIFAR-100 分支进化训练快速启动脚本
#
# 使用方法:
#   bash run_cifar100_branch_evolution.sh
#
# 或者带参数:
#   bash run_cifar100_branch_evolution.sh --device cuda
#

echo "======================================================================="
echo "CIFAR-100 分支进化训练实验"
echo "======================================================================="
echo ""
echo "实验配置："
echo "  - 数据集: CIFAR-100 (100类图像分类)"
echo "  - 分支进化: 启用"
echo "  - 最大分支数: 3"
echo "  - 训练轮数: 200"
echo "  - 批次大小: 128"
echo ""
echo "开始训练..."
echo ""

# 激活conda环境（如果需要）
# conda activate life_nn

# 运行训练脚本
python life_NN/experiments/run_cifar100_branch_evolution.py \
    --config life_NN/configs/tasks/cifar100_branch_evolution.yaml \
    --device cuda \
    "$@"

echo ""
echo "======================================================================="
echo "实验完成！"
echo "======================================================================="
echo ""
echo "结果保存在: life_NN/experiments/cifar100_branch_evolution/"
echo ""
echo "查看结果："
echo "  - 检查点: life_NN/experiments/cifar100_branch_evolution/checkpoints/"
echo "  - 日志: life_NN/experiments/cifar100_branch_evolution/logs/"
echo "  - 可视化: life_NN/experiments/cifar100_branch_evolution/visualizations/"
echo ""


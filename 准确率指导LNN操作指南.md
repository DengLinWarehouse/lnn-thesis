# 准确率指导生命神经网络操作指南

## 📖 概述

本指南详细说明如何使用准确率指导的生命神经网络（Accuracy-Guided Life Neural Network）进行训练和实验。准确率指导LNN是对传统生命神经网络的重要扩展，通过引入准确率敏感性分析来指导神经元和网络层的进化。

## 🚀 快速开始

### 1. 基础使用

```bash
# 使用默认配置运行准确率指导训练
python run_accuracy_guided_experiment.py

# 运行基础示例
python run_accuracy_guided_experiment.py --example basic

# 运行对比实验（传统LNN vs 准确率指导LNN）
python run_accuracy_guided_experiment.py --example comparison
```

### 2. 自定义配置

```bash
# 使用自定义配置文件
python run_accuracy_guided_experiment.py --config life_NN/configs/tasks/accuracy_guided_cifar100.yaml

# 覆盖特定参数
python run_accuracy_guided_experiment.py --epochs 100 --lr 0.001 --accuracy-weight 0.5

# 指定设备
python run_accuracy_guided_experiment.py --device cuda:0

# 调试模式
python run_accuracy_guided_experiment.py --debug
```

## ⚙️ 配置文件详解

### 核心配置参数

```yaml
# 准确率指导配置
accuracy_guidance:
  # 基础权重配置
  accuracy_weight: 0.4       # 准确率指导权重 (0.0-1.0)
  gradient_weight: 0.6       # 梯度指导权重 (0.0-1.0)
  
  # 敏感性分析配置
  sensitivity_analysis_interval: 200      # 敏感性分析间隔（步数）
  max_sensitivity_samples: 100            # 最大分析样本数
  enable_batch_sensitivity: true          # 启用批量分析
  
  # 自适应配置
  adaptive_weights: true                   # 启用自适应权重
  min_accuracy_weight: 0.2                # 最小准确率权重
  max_accuracy_weight: 0.7                # 最大准确率权重
  
  # 训练集成配置
  guidance_interval: 50                    # 准确率指导间隔（步数）
  full_analysis_interval: 1000             # 完整分析间隔（步数）
```

### 性能优化配置

```yaml
accuracy_guidance:
  sequential:
    enable_parallel_analysis: true         # 启用并行分析
    max_analysis_workers: 2                # 最大工作线程数
    analysis_timeout: 60.0                 # 分析超时时间（秒）
    
  analyzer:
    enable_smart_sampling: true            # 启用智能采样
    max_analysis_time: 300.0               # 最大分析时间（秒）
    save_detailed_reports: true            # 保存详细报告
```

## 📊 监控和分析

### 1. TensorBoard可视化

```bash
# 启动TensorBoard
tensorboard --logdir ./experiments/logs

# 查看以下指标：
# - 训练指标：损失、准确率曲线
# - 网络结构：神经元存活率、层级变化
# - 准确率指导：权重变化、敏感性统计
# - 性能监控：分析时间、手术时间
```

### 2. 实时监控

```bash
# 查看训练日志
tail -f ./logs/accuracy_guided_experiment.log

# 监控敏感性分析报告
ls -la ./accuracy_analysis_reports/

# 查看网络结构变化
grep "alive ratio" ./logs/accuracy_guided_experiment.log
```

### 3. 分析报告

准确率指导训练会自动生成以下报告：

- **敏感性分析报告**: `./accuracy_analysis_reports/sensitivity_analysis_*.json`
- **训练指标**: `./experiments/logs/*/metrics.json`
- **网络结构变化**: TensorBoard中的Network标签页

## 🔧 高级用法

### 1. 编程接口使用

```python
from life_NN.models.layers import AccuracyGuidedLifeLinear, AccuracyGuidedLifeSequential
from life_NN.utils.accuracy_sensitivity_analyzer import AccuracySensitivityAnalyzer
from life_NN.utils.accuracy_guidance_logger import AccuracyGuidanceLogger

# 创建准确率指导的网络
model = AccuracyGuidedLifeSequential([
    AccuracyGuidedLifeLinear(784, 512, accuracy_weight=0.4, name="layer1"),
    nn.ReLU(),
    AccuracyGuidedLifeLinear(512, 256, accuracy_weight=0.4, name="layer2"),
    nn.ReLU(),
    AccuracyGuidedLifeLinear(256, 10, kill_fraction_max=0.0, name="output")
])

# 创建敏感性分析器
analyzer = AccuracySensitivityAnalyzer(
    model=model,
    device=device,
    enable_smart_sampling=True
)

# 创建日志记录器
logger = AccuracyGuidanceLogger(
    log_dir="./logs",
    experiment_name="my_experiment",
    enable_tensorboard=True
)
```

### 2. 自定义训练循环

```python
from life_NN.trainers.accuracy_guided_cifar100 import AccuracyGuidedCIFAR100Trainer

# 创建训练器
trainer = AccuracyGuidedCIFAR100Trainer(config)

# 自定义训练循环
for epoch in range(epochs):
    for batch_idx, (inputs, targets) in enumerate(trainer.train_loader):
        # 标准训练步骤
        loss, accuracy = trainer.train_step(inputs, targets)
        
        # 准确率指导更新
        if step % guidance_interval == 0:
            trainer._update_life_with_accuracy(accuracy, epoch/epochs)
        
        # 敏感性分析
        if step % analysis_interval == 0:
            trainer._run_sensitivity_analysis(accuracy)
```

## 📈 性能调优

### 1. 计算开销优化

**问题**: 敏感性分析计算时间过长

**解决方案**:
```yaml
accuracy_guidance:
  max_sensitivity_samples: 50        # 减少样本数
  enable_batch_sensitivity: true     # 启用批量分析
  sensitivity_analysis_interval: 500 # 增加分析间隔
  
  analyzer:
    enable_smart_sampling: true      # 启用智能采样
    max_analysis_time: 120.0         # 设置超时时间
```

### 2. 内存使用优化

**问题**: 内存占用过高

**解决方案**:
```yaml
accuracy_guidance:
  sequential:
    enable_parallel_analysis: false  # 禁用并行分析
    max_analysis_workers: 1          # 减少工作线程
  
  analyzer:
    save_detailed_reports: false     # 禁用详细报告
```

### 3. 训练稳定性优化

**问题**: 训练过程不稳定

**解决方案**:
```yaml
accuracy_guidance:
  adaptive_weights: true             # 启用自适应权重
  min_accuracy_weight: 0.1           # 降低最小权重
  sensitivity_analysis_interval: 1000 # 增加分析间隔
```

## 🛠️ 故障排除

### 常见问题及解决方案

#### 1. 内存不足错误

**症状**: `CUDA out of memory` 或系统内存不足

**解决方案**:
```bash
# 减少批量大小
python run_accuracy_guided_experiment.py --batch-size 64

# 减少敏感性分析样本数
# 在配置文件中设置：max_sensitivity_samples: 50
```

#### 2. 分析时间过长

**症状**: 敏感性分析耗时超过预期

**解决方案**:
```bash
# 启用智能采样和批量分析
# 在配置文件中设置：
# enable_smart_sampling: true
# enable_batch_sensitivity: true
# max_analysis_time: 60.0
```

#### 3. 准确率下降

**症状**: 使用准确率指导后准确率反而下降

**解决方案**:
```bash
# 降低准确率指导权重
python run_accuracy_guided_experiment.py --accuracy-weight 0.2

# 或在配置文件中调整：
# accuracy_weight: 0.2
# gradient_weight: 0.8
```

#### 4. 训练不收敛

**症状**: 损失不下降或震荡剧烈

**解决方案**:
```bash
# 增加敏感性分析间隔
# 在配置文件中设置：
# sensitivity_analysis_interval: 1000
# guidance_interval: 100

# 启用自适应权重
# adaptive_weights: true
```

### 调试模式

```bash
# 启用调试模式，减少训练轮数
python run_accuracy_guided_experiment.py --debug

# 查看详细日志
tail -f ./logs/accuracy_guided_experiment.log

# 检查TensorBoard
tensorboard --logdir ./logs --reload_interval 1
```

## 📋 实验设计建议

### 1. 对比实验设计

```bash
# 运行对比实验
python run_accuracy_guided_experiment.py --example comparison

# 或手动对比：
# 1. 传统LNN
python run_accuracy_guided_experiment.py --accuracy-weight 0.0

# 2. 准确率指导LNN
python run_accuracy_guided_experiment.py --accuracy-weight 0.4

# 3. 纯准确率指导
python run_accuracy_guided_experiment.py --accuracy-weight 1.0
```

### 2. 超参数搜索

```bash
# 权重搜索
for weight in 0.1 0.2 0.3 0.4 0.5; do
    python run_accuracy_guided_experiment.py \
        --accuracy-weight $weight \
        --name "accuracy_weight_${weight}" \
        --epochs 50
done

# 分析间隔搜索
for interval in 100 200 500 1000; do
    python run_accuracy_guided_experiment.py \
        --name "interval_${interval}" \
        --epochs 50
    # 需要在配置文件中设置sensitivity_analysis_interval
done
```

### 3. 消融实验

```bash
# 禁用自适应权重
python run_accuracy_guided_experiment.py --name "no_adaptive"
# 在配置中设置：adaptive_weights: false

# 禁用批量分析
python run_accuracy_guided_experiment.py --name "no_batch"
# 在配置中设置：enable_batch_sensitivity: false

# 禁用智能采样
python run_accuracy_guided_experiment.py --name "no_smart_sampling"
# 在配置中设置：enable_smart_sampling: false
```

## 📊 结果分析

### 1. 指标对比

关键指标：
- **最终准确率**: 模型的最终验证准确率
- **收敛速度**: 达到目标准确率所需的训练步数
- **参数效率**: 准确率/参数数量比值
- **训练稳定性**: 准确率曲线的方差
- **分析开销**: 敏感性分析的平均时间

### 2. 可视化分析

```python
# 导出训练指标
logger.export_metrics("./results/metrics.csv", format='csv')

# 导出敏感性数据
analyzer.export_sensitivity_data("./results/sensitivity.json")

# 生成对比图表
import matplotlib.pyplot as plt
import pandas as pd

# 读取数据并绘制对比图
df = pd.read_csv("./results/metrics.csv")
plt.figure(figsize=(12, 8))
plt.subplot(2, 2, 1)
plt.plot(df['step'], df['train_accuracy'], label='Train Accuracy')
plt.plot(df['step'], df['val_accuracy'], label='Val Accuracy')
plt.legend()
plt.title('Accuracy Curves')

plt.subplot(2, 2, 2)
plt.plot(df['step'], df['alive_ratio'])
plt.title('Network Alive Ratio')

plt.subplot(2, 2, 3)
plt.plot(df['step'], df['avg_sensitivity'])
plt.title('Average Sensitivity')

plt.subplot(2, 2, 4)
plt.plot(df['step'], df['accuracy_weight'])
plt.plot(df['step'], df['gradient_weight'])
plt.legend(['Accuracy Weight', 'Gradient Weight'])
plt.title('Adaptive Weights')

plt.tight_layout()
plt.savefig('./results/analysis_summary.png')
```

## 🎯 最佳实践

### 1. 配置建议

**初学者配置**:
```yaml
accuracy_guidance:
  accuracy_weight: 0.3
  gradient_weight: 0.7
  adaptive_weights: true
  sensitivity_analysis_interval: 500
  max_sensitivity_samples: 50
  enable_batch_sensitivity: true
```

**高性能配置**:
```yaml
accuracy_guidance:
  accuracy_weight: 0.4
  gradient_weight: 0.6
  adaptive_weights: true
  sensitivity_analysis_interval: 200
  max_sensitivity_samples: 100
  enable_batch_sensitivity: true
  
  sequential:
    enable_parallel_analysis: true
    max_analysis_workers: 2
```

**调试配置**:
```yaml
accuracy_guidance:
  accuracy_weight: 0.2
  gradient_weight: 0.8
  adaptive_weights: false
  sensitivity_analysis_interval: 1000
  max_sensitivity_samples: 20
  
  analyzer:
    save_detailed_reports: true
    max_analysis_time: 30.0
```

### 2. 训练策略

1. **渐进式训练**: 从低准确率权重开始，逐步增加
2. **阶段性分析**: 在训练的不同阶段调整分析频率
3. **多种子验证**: 使用多个随机种子验证结果稳定性
4. **对比验证**: 始终与传统LNN进行对比

### 3. 监控要点

- 监控敏感性分析时间，避免过长
- 观察准确率权重的自适应变化
- 检查网络存活率，防止过度剪枝
- 关注训练稳定性指标

## 📞 获取帮助

如果遇到问题，请按以下顺序寻求帮助：

1. **查看日志**: 检查 `./logs/accuracy_guided_experiment.log`
2. **检查配置**: 验证配置文件格式和参数范围
3. **运行调试**: 使用 `--debug` 模式运行
4. **查看文档**: 参考 `ACCURACY_GUIDED_LNN_README.md`
5. **查看示例**: 运行 `--example basic` 确认环境正常

---

**🎉 开始您的准确率指导生命神经网络实验之旅！**

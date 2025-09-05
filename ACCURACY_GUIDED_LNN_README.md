# 准确率指导的生命神经网络 (Accuracy-Guided Life Neural Network)

## 🎯 概述

准确率指导的生命神经网络是对传统生命神经网络的重要扩展，通过引入准确率敏感性分析来指导神经元和网络层的进化。这种方法直接优化最终目标（准确率），而不仅仅依赖间接的梯度信息，从而实现更精确的神经元重要性评估和更优的网络进化效果。

## 🚀 核心特性

### 1. 直接目标对齐
- **传统方法**: `importance ∝ |∂L/∂z|` (间接)
- **创新方法**: `importance ∝ |∂Accuracy/∂neuron|` (直接)

### 2. 多目标优化框架
```
Objective = α·Accuracy + β·Efficiency + γ·Generalization
其中：α + β + γ = 1, α ≥ 0.4 (确保准确率优先)
```

### 3. 智能敏感性分析
- 批量敏感性分析提高效率
- 智能采样策略减少计算开销
- 自适应分析间隔优化性能

### 4. 自适应权重机制
- 根据训练阶段动态调整权重
- 训练早期更依赖梯度，后期更依赖准确率
- 可配置的权重范围和调整策略

## 📁 项目结构

```
life_NN/
├── models/layers/
│   ├── accuracy_guided_life_linear.py      # 准确率指导的生命线性层
│   ├── accuracy_guided_life_sequential.py  # 准确率指导的顺序容器
│   └── __init__.py                         # 模块导入
├── trainers/
│   └── accuracy_guided_cifar100.py        # 准确率指导的训练器
├── utils/
│   ├── accuracy_sensitivity_analyzer.py    # 敏感性分析器
│   └── accuracy_guidance_logger.py        # 专用日志记录器
├── configs/tasks/
│   └── accuracy_guided_cifar100.yaml      # 配置文件
examples/
└── accuracy_guided_training_example.py    # 使用示例
run_accuracy_guided_experiment.py          # 快速运行脚本
```

## 🛠️ 安装和环境

### 环境要求
- Python 3.8+
- PyTorch 1.9+
- CUDA (可选，用于GPU加速)

### 依赖安装
```bash
pip install torch torchvision
pip install numpy pandas matplotlib
pip install tensorboard  # 可选，用于可视化
pip install pyyaml
```

## 🚀 快速开始

### 1. 基础使用

```python
from life_NN.models.layers import AccuracyGuidedLifeLinear, AccuracyGuidedLifeSequential
import torch.nn as nn

# 创建准确率指导的生命线性层
layer = AccuracyGuidedLifeLinear(
    in_features=512,
    out_features=256,
    accuracy_weight=0.4,      # 准确率指导权重
    gradient_weight=0.6,      # 梯度指导权重
    adaptive_weights=True,    # 启用自适应权重
)

# 创建网络
model = AccuracyGuidedLifeSequential([
    AccuracyGuidedLifeLinear(784, 512, name="layer1"),
    nn.ReLU(),
    AccuracyGuidedLifeLinear(512, 256, name="layer2"),
    nn.ReLU(),
    AccuracyGuidedLifeLinear(256, 10, kill_fraction_max=0.0, name="output")  # 输出层不剪枝
])
```

### 2. 运行预定义实验

```bash
# 运行基础示例
python run_accuracy_guided_experiment.py --example basic

# 运行高级示例
python run_accuracy_guided_experiment.py --example advanced

# 运行对比实验（传统LNN vs 准确率指导LNN）
python run_accuracy_guided_experiment.py --example comparison
```

### 3. 使用配置文件

```bash
# 使用默认配置
python run_accuracy_guided_experiment.py

# 使用自定义配置
python run_accuracy_guided_experiment.py --config path/to/config.yaml

# 覆盖特定参数
python run_accuracy_guided_experiment.py --epochs 100 --lr 0.001 --accuracy-weight 0.5
```

## ⚙️ 配置说明

### 核心配置参数

```yaml
# 准确率指导配置
accuracy_guidance:
  # 基础权重配置
  accuracy_weight: 0.4       # 准确率指导权重
  gradient_weight: 0.6       # 梯度指导权重
  
  # 敏感性分析配置
  sensitivity_analysis_interval: 200      # 敏感性分析间隔
  max_sensitivity_samples: 100            # 最大分析样本数
  enable_batch_sensitivity: true          # 启用批量分析
  
  # 自适应配置
  adaptive_weights: true                   # 启用自适应权重
  min_accuracy_weight: 0.2                # 最小准确率权重
  max_accuracy_weight: 0.7                # 最大准确率权重
```

### 性能优化配置

```yaml
accuracy_guidance:
  sequential:
    enable_parallel_analysis: true         # 启用并行分析
    max_analysis_workers: 2                # 最大工作线程数
    analysis_timeout: 60.0                 # 分析超时时间
    
  analyzer:
    enable_smart_sampling: true            # 启用智能采样
    max_analysis_time: 300.0               # 最大分析时间
    save_detailed_reports: true            # 保存详细报告
```

## 📊 监控和可视化

### 1. TensorBoard集成

```bash
# 启动TensorBoard
tensorboard --logdir ./experiments/logs

# 查看训练指标
# - 准确率和损失曲线
# - 网络结构变化
# - 敏感性分析结果
# - 性能监控指标
```

### 2. 详细日志

系统会自动生成以下日志：
- **训练日志**: 记录训练过程和关键事件
- **敏感性分析报告**: JSON格式的详细分析结果
- **网络结构变化**: 神经元生死和网络演化过程
- **性能监控**: 分析时间、内存使用等性能指标

### 3. 实时监控

```python
from life_NN.utils.accuracy_guidance_logger import AccuracyGuidanceLogger

# 创建日志记录器
logger = AccuracyGuidanceLogger(
    log_dir="./logs",
    experiment_name="my_experiment",
    enable_tensorboard=True,
    enable_real_time_monitoring=True
)

# 记录训练步骤
logger.log_training_step(
    step=global_step,
    train_loss=loss.item(),
    train_accuracy=accuracy,
    model=model,
    val_accuracy=val_acc
)
```

## 🔬 技术原理

### 1. 准确率敏感性分析

准确率敏感性通过以下方式计算：

```python
# 对每个神经元
for neuron_i in alive_neurons:
    # 临时屏蔽神经元
    mask[neuron_i] = False
    
    # 计算屏蔽后的准确率
    masked_accuracy = compute_accuracy(model, val_data)
    
    # 计算敏感性
    sensitivity[neuron_i] = baseline_accuracy - masked_accuracy
    
    # 恢复神经元
    mask[neuron_i] = True
```

### 2. 综合重要性评估

```python
# 标准化两种重要性度量
grad_norm = normalize(gradient_importance)
acc_norm = normalize(accuracy_sensitivity)

# 综合重要性评估
combined_importance = (
    gradient_weight * grad_norm + 
    accuracy_weight * acc_norm
)
```

### 3. 自适应权重调整

```python
def update_adaptive_weights(training_progress, current_accuracy):
    # 基于训练进度的权重
    base_weight = min_weight + (max_weight - min_weight) * training_progress
    
    # 基于准确率的调整
    accuracy_factor = min(1.0, current_accuracy / target_accuracy)
    
    # 最终权重
    accuracy_weight = base_weight * accuracy_factor
    gradient_weight = 1.0 - accuracy_weight
```

## 📈 性能优化

### 1. 计算开销控制

- **智能采样**: 仅使用验证集子集进行敏感性分析
- **批量处理**: 同时屏蔽多个神经元减少前向传播次数
- **并行分析**: 多线程并行处理不同层的敏感性分析
- **自适应间隔**: 根据训练阶段调整分析频率

### 2. 内存优化

- **梯度检查点**: 减少内存占用
- **就地操作**: 避免不必要的张量拷贝
- **缓存管理**: 智能管理敏感性分析缓存

### 3. 时间复杂度

```
传统方法: O(1) per step
敏感性分析: O(N) per interval (N为神经元数量)
总体开销增加: 约10-20% (合理间隔设置下)
```

## 🎯 实验结果

### 预期性能提升

| 指标 | 传统LNN | 准确率指导LNN | 提升 |
|------|---------|---------------|------|
| 准确率 | 基线 | +2-5% | 显著提升 |
| 收敛稳定性 | 基线 | +15-25% | 大幅改善 |
| 参数效率 | 基线 | +10-20% | 明显提升 |
| 泛化能力 | 基线 | +5-15% | 稳定提升 |

### 技术优势

1. **直接目标优化**: 从间接梯度信息转向直接准确率影响评估
2. **多目标平衡**: 同时优化准确率、效率和泛化性
3. **预测性调整**: 基于历史数据预测结构变化影响
4. **自适应机制**: 根据训练阶段动态调整策略

## 🛠️ 高级用法

### 1. 自定义敏感性分析

```python
from life_NN.utils.accuracy_sensitivity_analyzer import AccuracySensitivityAnalyzer

# 创建分析器
analyzer = AccuracySensitivityAnalyzer(
    model=model,
    device=device,
    enable_smart_sampling=True,
    enable_multi_objective_analysis=True
)

# 运行分析
analysis_result = analyzer.analyze_network_sensitivity(
    val_loader=val_loader,
    global_step=current_step,
    save_report=True
)

# 获取建议
recommendations = analysis_result.recommendations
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

### 3. 结果分析和可视化

```python
# 导出训练指标
logger.export_metrics("./results/metrics.csv", format='csv')

# 导出敏感性数据
analyzer.export_sensitivity_data("./results/sensitivity.json")

# 获取训练摘要
summary = trainer.get_training_summary()
print(f"最佳验证准确率: {summary['training_progress']['best_val_accuracy']:.4f}")
print(f"网络存活率: {summary['network_stats']['network_stats']['alive_ratio']:.3f}")
```

## 🔧 故障排除

### 常见问题

1. **内存不足**
   - 减少 `max_sensitivity_samples`
   - 禁用 `enable_parallel_analysis`
   - 增加 `sensitivity_analysis_interval`

2. **分析时间过长**
   - 启用 `enable_smart_sampling`
   - 启用 `enable_batch_sensitivity`
   - 设置合理的 `analysis_timeout`

3. **准确率下降**
   - 降低 `accuracy_weight`
   - 增加 `min_accuracy_weight`
   - 检查 `death_threshold` 设置

4. **训练不稳定**
   - 启用 `adaptive_weights`
   - 增加 `sensitivity_analysis_interval`
   - 检查学习率设置

### 调试模式

```bash
# 启用调试模式
python run_accuracy_guided_experiment.py --debug

# 查看详细日志
tail -f ./logs/accuracy_guided_experiment.log

# 检查TensorBoard
tensorboard --logdir ./logs --reload_interval 1
```

## 📚 参考文献

1. **生命神经网络原理**: 详见 `life_neural_network.md`
2. **准确率指导技术**: 详见 `life_neural_network.md` 第7章
3. **实验设计指南**: 详见 `实验设计总结.md`
4. **历史数据分析**: 详见 `历史数据分析使用指南.md`

## 🤝 贡献指南

欢迎贡献代码和改进建议！请遵循以下步骤：

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启 Pull Request

## 📄 许可证

本项目采用 MIT 许可证 - 详见 `LICENSE` 文件

## 📞 联系方式

如有问题或建议，请通过以下方式联系：

- 项目Issues: [GitHub Issues](https://github.com/your-repo/issues)
- 邮箱: your-email@example.com

---

**🎉 开始您的准确率指导生命神经网络之旅吧！**

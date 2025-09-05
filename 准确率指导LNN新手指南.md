# 准确率指导生命神经网络新手指南 🚀

## 👋 欢迎使用准确率指导LNN！

这是一个简单易懂的新手指南，帮助你快速上手准确率指导的生命神经网络。

## 🎯 第一次使用（3分钟快速开始）

### 第1步：运行最简单的命令
```bash
# 使用新手友好配置，一键开始训练
python run_accuracy_guided_experiment.py --config life_NN/configs/tasks/accuracy_guided_cifar100_simple.yaml
```

这就够了！系统会自动：
- 下载CIFAR-100数据集
- 开始准确率指导的训练
- 显示实时进度和准确率
- 保存最佳模型

### 第2步：观察结果
训练过程中你会看到：
```
Step 0: Loss=4.6028, Acc=0.0312
  Network alive ratio: 0.994      # 神经元存活率

Running sensitivity analysis...    # 准确率敏感性分析
Sensitivity analysis completed in 17.51s
Baseline accuracy: 0.0300
Recommendations: 1               # 优化建议数量

Val Acc: 0.0626                 # 验证准确率在提升！
```

### 第3步：查看可视化结果
```bash
# 启动TensorBoard查看训练曲线
tensorboard --logdir experiments/logs
```

然后在浏览器打开 http://localhost:6006

## 🛠️ 进阶使用（5分钟配置调整）

### 快速配置生成工具

不想手动编辑配置文件？使用配置生成工具：

```bash
# 新手模式：简单稳定，计算开销小
python quick_config.py --preset beginner --epochs 20

# 平衡模式：推荐设置，性能与稳定性兼顾  
python quick_config.py --preset balanced --epochs 50

# 激进模式：快速进化，需要更多GPU
python quick_config.py --preset aggressive --epochs 100

# 生成配置后立即开始训练
python quick_config.py --preset balanced --run
```

### 功能开关控制

```bash
# 想要禁用某些功能？很简单！

# 禁用准确率指导，回到传统LNN
python quick_config.py --disable-accuracy-guidance

# 只禁用敏感性分析（减少计算开销）
python quick_config.py --disable-sensitivity

# 基础模式：禁用所有高级功能
python quick_config.py --basic-only
```

## 📊 配置文件解读

### 核心开关（最重要的配置）

```yaml
accuracy_guidance:
  enabled: true              # 🎯 总开关：启用准确率指导
  
  accuracy_weight: 0.4       # 📊 准确率权重（推荐0.3-0.5）
  gradient_weight: 0.6       # 📊 梯度权重（推荐0.5-0.7）
  
  sensitivity_analysis:
    enabled: true             # 🔬 启用敏感性分析
    analysis_interval: 500    # ⏱️ 分析间隔（步数）
    max_samples: 50           # 📏 分析样本数
  
  adaptive_weights:
    enabled: true             # 🎛️ 自适应权重调整
```

### 新手推荐设置

| 配置项 | 新手值 | 高级值 | 说明 |
|--------|--------|--------|------|
| `accuracy_weight` | 0.3 | 0.4-0.6 | 准确率指导强度 |
| `analysis_interval` | 500-1000 | 100-300 | 分析频率（越小越频繁）|
| `max_samples` | 50 | 100-200 | 分析精度（越大越准确但越慢）|
| `epochs` | 20-50 | 50-200 | 训练轮数 |

## 🎚️ 快速预设模式

### 选择适合你的模式：

#### 🐣 新手模式 (`beginner`)
- **适合**：第一次使用，学习了解
- **特点**：计算开销小，训练稳定
- **设置**：准确率权重0.3，分析间隔1000步
- **推荐训练轮数**：20-50

```bash
python quick_config.py --preset beginner --epochs 20
```

#### ⚖️ 平衡模式 (`balanced`) ⭐ 推荐
- **适合**：大多数实际使用场景
- **特点**：性能与稳定性平衡
- **设置**：准确率权重0.4，分析间隔200步
- **推荐训练轮数**：50-100

```bash
python quick_config.py --preset balanced --epochs 50
```

#### 🚀 激进模式 (`aggressive`)
- **适合**：高性能GPU，追求最佳效果
- **特点**：快速进化，计算开销大
- **设置**：准确率权重0.6，分析间隔100步
- **推荐训练轮数**：100-200

```bash
python quick_config.py --preset aggressive --epochs 100
```

## 🔧 常见问题和解决方案

### Q1: 内存不足怎么办？
```bash
# 减少批量大小和分析样本数
python quick_config.py --preset beginner --epochs 20
# 然后手动编辑配置文件，将max_samples改为20-30
```

### Q2: 训练太慢怎么办？
```bash
# 使用新手模式，增加分析间隔
python quick_config.py --preset beginner
# 或者禁用敏感性分析
python quick_config.py --disable-sensitivity
```

### Q3: 准确率下降怎么办？
```bash
# 降低准确率权重，使用保守设置
python quick_config.py --preset conservative
# 或者禁用准确率指导，回到传统LNN
python quick_config.py --disable-accuracy-guidance
```

### Q4: 想要更激进的优化怎么办？
```bash
# 使用激进模式，增加准确率权重
python quick_config.py --preset aggressive --accuracy-weight 0.7
```

## 📈 训练效果监控

### 关键指标含义：

- **Train Acc**: 训练准确率
- **Val Acc**: 验证准确率（最重要！）
- **Network alive ratio**: 神经元存活率（0.8-1.0正常）
- **Sensitivity analysis time**: 敏感性分析时间
- **Recommendations**: 优化建议数量

### 正常的训练表现：

```
✅ 好的迹象：
- 验证准确率稳步上升
- 神经元存活率在0.8-1.0之间
- 敏感性分析能正常完成
- 有少量优化建议生成

⚠️ 需要调整的迹象：
- 验证准确率不上升或下降
- 神经元存活率过低（<0.5）
- 敏感性分析时间过长（>2分钟）
- 大量ERROR信息
```

## 🎓 学习路径

### 第1周：基础使用
1. 运行简化配置，观察训练过程
2. 学会查看TensorBoard可视化
3. 理解核心指标含义

### 第2周：配置调优
1. 尝试不同预设模式
2. 学会调整关键参数
3. 对比不同设置的效果

### 第3周：高级功能
1. 理解敏感性分析原理
2. 学会分析优化建议
3. 自定义配置文件

## 🆘 获取帮助

1. **查看日志**：`tail -f experiments/logs/experiment.log`
2. **检查配置**：确认YAML文件格式正确
3. **降低复杂度**：使用`--basic-only`模式
4. **重置设置**：删除配置文件重新生成

## 🎉 成功案例

### 新手用户A：
```
使用新手模式，20个epoch：
- 初始准确率：1-2%
- 最终准确率：15-20%
- 训练时间：30分钟
- 神经元存活率：90%+
```

### 平衡模式用户B：
```
使用平衡模式，50个epoch：
- 初始准确率：1-2%  
- 最终准确率：25-35%
- 训练时间：2小时
- 神经元存活率：85%+
```

---

## 🚀 现在开始你的准确率指导LNN之旅！

```bash
# 第一次使用？运行这个命令：
python run_accuracy_guided_experiment.py --config life_NN/configs/tasks/accuracy_guided_cifar100_simple.yaml

# 想要自定义？使用配置工具：
python quick_config.py --preset balanced --epochs 50 --run

# 需要帮助？查看完整文档：
# 准确率指导LNN操作指南.md
```

**🎊 祝你训练愉快，准确率飞升！**

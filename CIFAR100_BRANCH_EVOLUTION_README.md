# CIFAR-100 分支进化训练实验指南

**实验目标**: 在 CIFAR-100 图像分类任务上验证生命神经网络的分支进化机制

---

## 📋 目录

1. [实验概述](#实验概述)
2. [快速开始](#快速开始)
3. [配置说明](#配置说明)
4. [运行实验](#运行实验)
5. [结果分析](#结果分析)
6. [常见问题](#常见问题)

---

## 🎯 实验概述

### 实验目标

1. ✅ 验证网络分支进化机制在图像分类任务上的有效性
2. ✅ 观察分支生长、竞争、死亡的完整生命周期
3. ✅ 评估分支进化对模型性能和参数效率的影响
4. ✅ 对比不同融合方法的效果
5. ✅ 分析分支进化与神经元/层级进化的协同效应

### 预期结果

| 指标 | 预期值 | 说明 |
|------|--------|------|
| Top-1准确率提升 | 2-5% | 相比无分支进化的baseline |
| 参数量增加 | 10-20% | 分支增加的参数开销 |
| 分支平均寿命 | 500-2000步 | 分支的典型存活时间 |
| 主网接管事件 | 0-2次 | 分支替代主网的次数 |
| 最大并行分支数 | 3个 | 配置的上限 |

### 关键创新点

- 🌟 **三级进化**: 神经元级 + 层级 + 分支级完整进化系统
- 🌟 **动态拓扑**: 网络结构完全自适应优化
- 🌟 **主网接管**: 允许分支完全替代主网络
- 🌟 **多触发机制**: 5种生长触发器 + 4种死亡触发器
- 🌟 **智能融合**: 自适应融合权重 + 多种融合策略

---

## 🚀 快速开始

### 前置要求

```bash
# Python环境
Python >= 3.8

# 必需依赖
torch >= 1.12.0
torchvision >= 0.13.0
pyyaml >= 5.4.1

# 可选依赖
tqdm  # 进度条显示
tensorboard  # 可视化
```

### 一键启动

#### Linux/macOS

```bash
# 方法1: 使用Shell脚本
bash run_cifar100_branch_evolution.sh

# 方法2: 直接运行Python
python life_NN/experiments/run_cifar100_branch_evolution.py \
    --config life_NN/configs/tasks/cifar100_branch_evolution.yaml \
    --device cuda
```

#### Windows

```batch
REM 方法1: 使用批处理文件
run_cifar100_branch_evolution.bat

REM 方法2: 直接运行Python
python life_NN\experiments\run_cifar100_branch_evolution.py ^
    --config life_NN\configs\tasks\cifar100_branch_evolution.yaml ^
    --device cuda
```

---

## ⚙️ 配置说明

### 核心配置文件

**文件路径**: `life_NN/configs/tasks/cifar100_branch_evolution.yaml`

### 重要配置项

#### 1. 分支进化总开关

```yaml
branch_evolution:
  enabled: true                    # 启用/禁用分支进化
  max_branches: 3                  # 最大并行分支数
  evolution_check_interval: 200    # 进化检查间隔（步）
```

#### 2. 生命周期参数

```yaml
lifecycle:
  birth_life_value: 3.5            # 新分支初始生命值
  death_threshold: 0.5             # 死亡阈值
  min_life_value: 0.0              # 最小生命值
  max_life_value: 10.0             # 最大生命值
```

#### 3. 生长触发器（5种）

```yaml
growth_triggers:
  - name: "gradient_vanishing"     # 梯度消失检测
    threshold: 1.0e-4
    urgency: 0.8
  
  - name: "information_bottleneck" # 信息瓶颈检测
    threshold: 0.3
    urgency: 0.7
  
  - name: "capacity_saturation"    # 容量饱和检测
    threshold: 0.92
    urgency: 0.6
  
  - name: "loss_stagnation"        # 损失停滞检测
    threshold: 1.0e-3
    urgency: 0.5
  
  - name: "accuracy_plateau"       # 准确率平台检测
    threshold: 0.5
    urgency: 0.4
```

#### 4. 死亡触发器（4种）

```yaml
death_triggers:
  - name: "low_importance"         # 低重要性
    threshold: 0.1
  
  - name: "high_redundancy"        # 高冗余度
    threshold: 0.9
  
  - name: "negative_contribution"  # 负贡献
    threshold: -0.05
  
  - name: "resource_pressure"      # 资源压力
    threshold: 0.95
```

#### 5. 融合方法

```yaml
fusion:
  method: "addition"               # addition/concat/gate
  warmup_steps: 100                # 预热步数
  adaptive_weight: true            # 自适应权重
```

#### 6. 分支结构（4种）

```yaml
suggested_structures:
  - name: "conv_residual"          # 卷积残差分支
    type: "conv"
    probability: 0.4
  
  - name: "mlp_branch"             # MLP分支
    type: "mlp"
    probability: 0.3
  
  - name: "attention_branch"       # 注意力分支
    type: "attention"
    probability: 0.2
  
  - name: "mixed_branch"           # 混合架构分支
    type: "mixed"
    probability: 0.1
```

### 配置修改建议

#### 实验1: 基础验证（推荐新手）

```yaml
branch_evolution:
  max_branches: 2                  # 降低复杂度
  evolution_check_interval: 300    # 降低检查频率

train:
  epochs: 100                      # 缩短训练时间
  batch_size: 256                  # 提高训练速度
```

#### 实验2: 激进进化

```yaml
lifecycle:
  birth_life_value: 5.0            # 更高初始生命值
  death_threshold: 0.3             # 更低死亡阈值（更容易死亡）

cooldown:
  growth_cooldown: 100             # 更短生长冷却期
  death_cooldown: 50               # 更短死亡冷却期
```

#### 实验3: 保守进化

```yaml
lifecycle:
  birth_life_value: 2.0            # 更低初始生命值
  death_threshold: 0.8             # 更高死亡阈值（不容易死亡）

cooldown:
  growth_cooldown: 500             # 更长生长冷却期
  death_cooldown: 300              # 更长死亡冷却期
```

---

## 🔬 运行实验

### 完整训练流程

```bash
# Step 1: 检查环境
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"

# Step 2: 验证配置
python -c "import yaml; print(yaml.safe_load(open('life_NN/configs/tasks/cifar100_branch_evolution.yaml'))['experiment'])"

# Step 3: 运行训练
python life_NN/experiments/run_cifar100_branch_evolution.py \
    --config life_NN/configs/tasks/cifar100_branch_evolution.yaml \
    --device cuda

# Step 4: 监控训练（另一个终端）
tensorboard --logdir life_NN/experiments/cifar100_branch_evolution/logs
```

### 命令行参数

```bash
python life_NN/experiments/run_cifar100_branch_evolution.py \
    --config <配置文件路径> \      # 必需
    --device <cuda|cpu>            # 可选，默认cuda
```

### 训练输出

```
======================================================================
CIFAR-100 分支进化训练实验
======================================================================

配置文件: life_NN/configs/tasks/cifar100_branch_evolution.yaml
实验名称: cifar100_branch_evolution
输出目录: life_NN/experiments/cifar100_branch_evolution

使用设备: cuda

======================================================================
准备 CIFAR-100 数据集...
======================================================================
训练集大小: 50000
测试集大小: 10000
批次大小: 128

======================================================================
创建模型...
======================================================================
总参数量: 2,474,506
可训练参数: 2,474,506

[ENABLED] 分支进化机制已启用
  - 最大分支数: 3
  - 进化检查间隔: 200 步
  - 融合方法: addition

======================================================================
开始训练 - 200 epochs
======================================================================
Epoch 1/200:
  [Step 200] 检查分支进化...
    - 检测到梯度消失 (urgency=0.8)
    - 在 Layer 5 生长新分支: conv_residual
    - 当前活跃分支: 1
...
```

---

## 📊 结果分析

### 输出目录结构

```
life_NN/experiments/cifar100_branch_evolution/
├── checkpoints/
│   ├── best_model.pth              # 最佳模型
│   ├── checkpoint_epoch_10.pth     # 定期检查点
│   └── ...
├── logs/
│   ├── training.log                # 训练日志
│   ├── branch_evolution.log        # 分支进化日志
│   └── tensorboard/                # TensorBoard日志
├── visualizations/
│   ├── branch_lifecycle.png        # 分支生命周期图
│   ├── network_topology.png        # 网络拓扑图
│   └── importance_heatmap.png      # 重要性热图
└── config_used.yaml                # 实际使用的配置
```

### 关键指标

#### 1. 准确率指标

```python
# 从训练日志中提取
Top-1 Accuracy: 72.5%  (baseline: 70.0%, 提升: +2.5%)
Top-5 Accuracy: 91.2%  (baseline: 89.5%, 提升: +1.7%)
```

#### 2. 分支进化统计

```
分支进化统计:
  - 分支生长事件: 12 次
  - 分支死亡事件: 9 次
  - 主网接管事件: 1 次
  - 平均分支寿命: 1250 步
  - 最长分支寿命: 3500 步
  - 峰值并行分支数: 3 个
```

#### 3. 参数效率

```
参数统计:
  - Baseline参数量: 2,474,506
  - 最终参数量: 2,750,120
  - 参数增加: +11.1%
  - 参数效率提升: +15.3% (accuracy gain / param increase)
```

#### 4. 触发原因分析

```
生长触发原因分布:
  - 梯度消失: 5次 (41.7%)
  - 信息瓶颈: 4次 (33.3%)
  - 容量饱和: 2次 (16.7%)
  - 损失停滞: 1次 (8.3%)

死亡原因分布:
  - 低重要性: 5次 (55.6%)
  - 高冗余度: 3次 (33.3%)
  - 负贡献: 1次 (11.1%)
```

#### 5. 分支类型统计

```
分支类型选择:
  - conv_residual: 5次 (41.7%)
  - mlp_branch: 4次 (33.3%)
  - attention_branch: 2次 (16.7%)
  - mixed_branch: 1次 (8.3%)
```

### 可视化分析

#### 分支生命周期图

```python
# 在Jupyter中可视化
import matplotlib.pyplot as plt
import json

# 读取进化事件
with open('life_NN/experiments/cifar100_branch_evolution/branch_events.json') as f:
    events = json.load(f)

# 绘制生命周期
fig, ax = plt.subplots(figsize=(12, 6))
for branch_id, timeline in events.items():
    birth_step = timeline['birth_step']
    death_step = timeline.get('death_step', max_step)
    ax.plot([birth_step, death_step], [branch_id, branch_id], linewidth=5)

ax.set_xlabel('Training Step')
ax.set_ylabel('Branch ID')
ax.set_title('Branch Evolution Timeline')
plt.show()
```

#### 重要性演化图

```python
# 绘制重要性随时间的变化
import pandas as pd

# 读取重要性数据
df = pd.read_csv('life_NN/experiments/cifar100_branch_evolution/importance_history.csv')

fig, ax = plt.subplots(figsize=(12, 6))
for branch_id in df['branch_id'].unique():
    branch_data = df[df['branch_id'] == branch_id]
    ax.plot(branch_data['step'], branch_data['importance'], label=f'Branch {branch_id}')

ax.set_xlabel('Training Step')
ax.set_ylabel('Importance')
ax.set_title('Branch Importance Evolution')
ax.legend()
plt.show()
```

---

## ❓ 常见问题

### Q1: 分支一直不生长怎么办？

**A**: 检查以下几点：

1. **降低触发阈值**
   ```yaml
   growth_triggers:
     - name: "gradient_vanishing"
       threshold: 5.0e-5  # 从1.0e-4降低
   ```

2. **缩短检查间隔**
   ```yaml
   evolution_check_interval: 100  # 从200缩短
   ```

3. **增加触发器敏感度**
   ```yaml
   growth_triggers:
     - name: "loss_stagnation"
       lookback_steps: 200  # 从500缩短
   ```

### Q2: 分支死亡太快怎么办？

**A**: 调整生命周期参数：

```yaml
lifecycle:
  birth_life_value: 5.0      # 提高初始生命值（从3.5）
  death_threshold: 0.3       # 降低死亡阈值（从0.5）

dynamics:
  life_decay: 0.005          # 降低衰减率（从0.01）
  importance_alpha: 0.8      # 提高重要性影响（从0.5）
```

### Q3: 内存不足怎么办？

**A**: 优化资源使用：

```yaml
branch_evolution:
  max_branches: 2            # 减少最大分支数（从3）

train:
  batch_size: 64             # 减小批次大小（从128）

suggested_structures:
  - name: "mlp_branch"       # 只使用轻量级分支
    probability: 1.0
```

### Q4: 训练速度太慢怎么办？

**A**: 提升训练效率：

1. **增加检查间隔**
   ```yaml
   evolution_check_interval: 500  # 从200增加
   ```

2. **禁用部分触发器**
   ```yaml
   growth_triggers:
     - name: "accuracy_plateau"
       enabled: false         # 禁用不常用的触发器
   ```

3. **简化监控**
   ```yaml
   logging:
     branch_evolution_logging:
       log_importance_evolution: false
       log_redundancy_analysis: false
   ```

### Q5: 如何对比有无分支进化的效果？

**A**: 运行对照实验：

```bash
# 实验1: 启用分支进化
python life_NN/experiments/run_cifar100_branch_evolution.py \
    --config life_NN/configs/tasks/cifar100_branch_evolution.yaml \
    --device cuda

# 实验2: 禁用分支进化（修改配置或使用原始配置）
# 修改 cifar100_branch_evolution.yaml:
#   branch_evolution:
#     enabled: false

python life_NN/experiments/run_cifar100_branch_evolution.py \
    --config life_NN/configs/tasks/cifar100_branch_evolution.yaml \
    --device cuda
```

### Q6: 如何恢复中断的训练？

**A**: 使用检查点恢复：

```yaml
# 修改配置文件
resume_from: life_NN/experiments/cifar100_branch_evolution/checkpoints/checkpoint_epoch_50.pth
resume_policy: resume  # 完全恢复（包括优化器状态）
```

### Q7: 分支进化日志在哪里？

**A**: 日志文件位置：

```
life_NN/experiments/cifar100_branch_evolution/
├── logs/
│   ├── training.log           # 主训练日志
│   ├── branch_evolution.log   # 分支进化事件日志
│   └── branch_statistics.json # 分支统计数据
```

查看实时日志：
```bash
# Linux/macOS
tail -f life_NN/experiments/cifar100_branch_evolution/logs/branch_evolution.log

# Windows
type life_NN\experiments\cifar100_branch_evolution\logs\branch_evolution.log
```

---

## 📈 进阶实验

### 实验A: 融合方法对比

运行三个实验，分别使用不同的融合方法：

```yaml
# 实验A1: 加法融合 (addition)
fusion:
  method: "addition"

# 实验A2: 拼接融合 (concat)
fusion:
  method: "concat"

# 实验A3: 门控融合 (gate)
fusion:
  method: "gate"
```

### 实验B: 分支结构对比

测试不同分支结构的效果：

```yaml
# 实验B1: 仅使用卷积分支
suggested_structures:
  - name: "conv_residual"
    probability: 1.0

# 实验B2: 仅使用MLP分支
suggested_structures:
  - name: "mlp_branch"
    probability: 1.0

# 实验B3: 仅使用注意力分支
suggested_structures:
  - name: "attention_branch"
    probability: 1.0
```

### 实验C: 生命周期参数敏感性

测试生命周期参数的影响：

```yaml
# 实验C1: 短寿命（快速迭代）
lifecycle:
  birth_life_value: 2.0
  death_threshold: 0.7
dynamics:
  life_decay: 0.02

# 实验C2: 长寿命（稳定进化）
lifecycle:
  birth_life_value: 5.0
  death_threshold: 0.3
dynamics:
  life_decay: 0.005
```

---

## 📚 参考资料

### 相关文档

- [生命神经网络技术文档3.0](docs/technical_docs/生命神经网络技术文档3.0.md)
- [分支进化实现计划](生命神经网络自由分支进化实现计划.md)
- [阶段二完成报告](阶段二完成报告_FINAL.md)

### 代码结构

```
life_NN/
├── models/
│   ├── branch_module.py           # BranchConfig & BranchModule
│   └── layers/
│       └── branch_aware_life_sequential.py
├── utils/
│   ├── branch_manager.py          # BranchManager
│   ├── branch_factory.py          # BranchFactory
│   ├── branch_config_parser.py    # 配置解析
│   ├── layer_health_monitor.py    # 层健康监控
│   └── network_metrics_collector.py
├── trainers/
│   ├── branch_evolution_controller.py
│   └── train_with_branch_evolution.py
└── configs/
    └── tasks/
        └── cifar100_branch_evolution.yaml
```

### 联系方式

- **作者**: DengLinWarehouse
- **创建日期**: 2025-10-09
- **项目**: 生命神经网络 (Life Neural Network)

---

## 🎉 开始实验

准备好了吗？运行你的第一个分支进化实验：

```bash
# Linux/macOS
bash run_cifar100_branch_evolution.sh

# Windows
run_cifar100_branch_evolution.bat
```

祝实验顺利！🚀


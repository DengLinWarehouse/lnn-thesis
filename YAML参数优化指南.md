# YAML配置参数优化指南

## 目录
1. [参数优化总览](#参数优化总览)
2. [关键参数影响分析](#关键参数影响分析)
3. [优化策略与场景](#优化策略与场景)
4. [参数调优工作流](#参数调优工作流)
5. [常见问题与解决方案](#常见问题与解决方案)
6. [高级优化技巧](#高级优化技巧)

---

## 参数优化总览

### 配置文件结构
```
配置文件/
├── 基础配置
│   ├── experiment（实验标识）
│   ├── output_dir（输出目录）
│   └── seed_list（随机种子）
├── 数据配置 dataset/
│   ├── 数据集基础信息
│   └── 数据增强策略
├── 训练配置 train/
│   ├── 优化器参数
│   ├── 学习率调度
│   └── 训练控制参数
├── 模型配置 model/
│   ├── 网络架构定义
│   └── 层配置参数
└── LNN特有配置 lnn/（仅生命神经网络）
    ├── 寿命机制参数
    ├── 结构手术参数
    ├── 再生机制参数
    └── 层级动态变化参数（新增）
```

### 参数重要性层级

#### 🔴 核心参数（直接影响性能）
- `train.optimizer.lr`（学习率）
- `train.epochs`（训练轮数）
- `model.head.layers`（网络架构）
- `lnn.death_threshold`（LNN死亡阈值）
- `lnn.surgery_interval_steps`（LNN手术间隔）
- `lnn.layer_dynamics.enabled`（层级动态变化开关）🆕
- `lnn.layer_dynamics.safety_mode`（安全模式）🆕

#### 🟡 重要参数（影响稳定性和效率）
- `train.batch_size`（批次大小）
- `train.optimizer.weight_decay`（权重衰减）
- `lnn.kill_fraction_max`（LNN剪枝比例）
- `lnn.life_decay`（LNN寿命衰减）
- `dataset.augmentation`（数据增强）

#### 🟢 辅助参数（微调优化）
- `train.scheduler`（学习率调度）
- `lnn.regrow.*`（LNN再生参数）
- `train.amp`（混合精度）
- `metrics`（评估指标）

---

## 关键参数影响分析

### 1. 学习率 (`train.optimizer.lr`)

**影响机制：**
- 过大：训练不稳定，损失震荡，可能发散
- 过小：收敛缓慢，可能陷入局部最优
- LNN特殊性：结构动态变化要求相对保守的学习率

**优化策略：**
```yaml
# 保守起点（推荐）
lr: 3.0e-4

# 性能导向
lr: 1.0e-3  # 配合更强正则化

# 稳定导向
lr: 1.0e-4  # 用于敏感实验

# 自适应调整
lr: 5.0e-4  # 配合cosine调度器
```

**调优技巧：**
- 使用学习率衰减观察收敛模式
- LNN建议从3e-4开始，根据训练稳定性调整
- 经典NN可以尝试更激进的学习率

### 2. LNN死亡阈值 (`lnn.death_threshold`)

**影响机制：**
- 过高：剪枝过度，性能急剧下降
- 过低：剪枝不足，压缩效果有限
- 动态调整：可在训练过程中逐步降低

**优化策略：**
```yaml
# 训练初期（保守）
death_threshold: 2.0

# 训练中期（平衡）
death_threshold: 1.0

# 训练后期（激进）
death_threshold: 0.5

# 渐进式配置
death_threshold: 1.5  # 配合较长的surgery_interval
```

### 3. 结构手术间隔 (`lnn.surgery_interval_steps`)

**影响机制：**
- 过短：频繁结构变化，训练不稳定
- 过长：结构优化不充分，动态性不足
- 与训练阶段相关：初期宜长，后期可短

**优化策略：**
```yaml
# 稳定训练（推荐）
surgery_interval_steps: 800

# 快速实验
surgery_interval_steps: 1200

# 充分优化
surgery_interval_steps: 400

# 渐进式调整
surgery_interval_steps: 1000  # 训练初期
# 训练中期手动调整到 600
# 训练后期调整到 400
```

### 4. 网络架构 (`model.head.layers`)

**影响机制：**
- 深度：影响表达能力和过拟合风险
- 宽度：影响参数量和计算开销
- LNN特殊性：需要足够容量供结构优化

**优化策略：**
```yaml
# 标准配置
layers: [512, 512, 256, 128, 100]

# 增强容量
layers: [512, 512, 512, 256, 128, 100]

# 轻量化配置
layers: [512, 256, 100]

# 渐进式架构
layers: [512, 384, 256, 128, 100]
```

---

## 优化策略与场景

### 场景1：追求最高准确率

**目标：** 在计算资源充足的情况下最大化模型性能

**配置建议：**
```yaml
train:
  epochs: 300                    # 延长训练
  batch_size: 256               # 增大批次
  optimizer: 
    lr: 1.0e-3                  # 较高学习率
    weight_decay: 2.0e-4        # 增强正则化

model:
  head:
    layers: [512, 512, 512, 256, 128, 100]  # 增加深度

lnn:
  death_threshold: 0.5          # 允许更多剪枝
  surgery_interval_steps: 400   # 更频繁优化
  regrow:
    per_layer_fraction: 0.08    # 增强再生
```

### 场景2：注重训练稳定性

**目标：** 确保训练过程稳定可靠，避免崩溃

**配置建议：**
```yaml
train:
  optimizer: 
    lr: 2.0e-4                  # 保守学习率
    weight_decay: 1.0e-4

lnn:
  death_threshold: 2.0          # 高死亡阈值
  kill_fraction_max: 0.005     # 限制剪枝
  surgery_interval_steps: 1200  # 延长间隔
  regrow:
    birth_life: 8.0             # 高初始寿命
```

### 场景3：快速原型验证

**目标：** 快速验证想法，缩短实验周期

**配置建议：**
```yaml
train:
  epochs: 50                    # 减少训练轮数
  batch_size: 256              # 增大批次提速
  checkpoint_interval_epochs: 5  # 频繁保存

model:
  head:
    layers: [512, 256, 100]     # 简化架构

lnn:
  surgery_interval_steps: 1500  # 减少手术频率
```

### 场景4：资源受限环境

**目标：** 在GPU内存或计算能力受限时优化

**配置建议：**
```yaml
train:
  batch_size: 64               # 减小批次
  amp: true                    # 开启混合精度
  compile: true                # 编译优化

model:
  head:
    layers: [512, 256, 128, 100]  # 轻量架构

lnn:
  max_new_total: 128           # 限制再生规模
```

---

## 参数调优工作流

### 阶段1：基线建立（1-2天）

1. **使用默认配置运行**
   ```bash
   # 生命神经网络
   python life_NN/run_experiment.py --config life_NN/configs/tasks/cifar100.yaml --mode train_from_scratch
   
   # 经典神经网络对照
   python classic_NN/run_experiment.py --config classic_NN/configs/cifar100.yaml --mode train_from_scratch
   ```

2. **观察关键指标**
   - 训练损失收敛曲线
   - 验证准确率变化
   - LNN的结构变化统计
   - 训练稳定性（是否有异常波动）

3. **建立基线性能**
   - 记录最终准确率
   - 统计参数压缩比例
   - 测量训练时间和资源消耗

### 阶段2：核心参数调优（3-5天）

1. **学习率网格搜索**
   ```yaml
   # 测试学习率：[1e-4, 3e-4, 1e-3, 3e-3]
   lr: 1.0e-4   # 运行1
   lr: 3.0e-4   # 运行2（基线）
   lr: 1.0e-3   # 运行3
   lr: 3.0e-3   # 运行4
   ```

2. **LNN核心参数调优**
   ```yaml
   # 测试死亡阈值：[0.5, 1.0, 1.5, 2.0]
   death_threshold: 0.5   # 激进剪枝
   death_threshold: 1.0   # 基线
   death_threshold: 1.5   # 保守剪枝
   
   # 测试手术间隔：[400, 800, 1200]
   surgery_interval_steps: 400   # 频繁手术
   surgery_interval_steps: 800   # 基线
   surgery_interval_steps: 1200  # 稀疏手术
   ```

3. **网络架构实验**
   ```yaml
   # 深度变化
   layers: [512, 256, 100]              # 浅层
   layers: [512, 512, 256, 128, 100]    # 基线
   layers: [512, 512, 512, 256, 128, 100]  # 深层
   ```

### 阶段3：精细调优（2-3天）

1. **优化器参数微调**
   - 权重衰减：基于最佳学习率调整
   - 调度器策略：测试不同的学习率衰减

2. **LNN高级参数调优**
   - 再生策略优化
   - 寿命衰减率调整
   - 剪枝比例限制优化

3. **训练策略优化**
   - 批次大小调整
   - 数据增强强化
   - 训练轮数延长

### 阶段4：稳定性验证（1-2天）

1. **多种子验证**
   ```yaml
   seed_list: [0, 1, 2, 3, 4, 42, 100, 200, 300, 500]
   ```

2. **鲁棒性测试**
   - 不同初始化的影响
   - 轻微参数扰动的敏感性
   - 长时间训练的稳定性

---

## 常见问题与解决方案

### 问题1：LNN训练不稳定，准确率剧烈波动

**症状：**
- 验证准确率大幅下跌后难以恢复
- 训练损失出现尖峰
- 某些层被过度剪枝

**诊断：**
```yaml
# 检查这些参数是否过于激进
death_threshold: ?        # 是否 < 0.5
kill_fraction_max: ?     # 是否 > 0.1
surgery_interval_steps: ? # 是否 < 400
```

**解决方案：**
```yaml
# 保守化设置
death_threshold: 2.0
kill_fraction_max: 0.01
surgery_interval_steps: 1200
lnn.regrow.birth_life: 10.0
```

### 问题2：LNN压缩效果不明显

**症状：**
- 神经元数量变化很小
- 参数量基本不减少
- 结构手术日志显示剪枝很少

**诊断：**
```yaml
# 检查是否设置过于保守
death_threshold: ?        # 是否 > 2.0
life_decay: ?            # 是否 < 1e-4
kill_fraction_max: ?     # 是否 < 0.01
```

**解决方案：**
```yaml
# 增强剪枝设置
death_threshold: 0.8
life_decay: 2.0e-3
kill_fraction_max: 0.05
surgery_interval_steps: 600
```

### 问题3：训练收敛缓慢

**症状：**
- 损失下降很慢
- 准确率提升缓慢
- 多个epoch无明显改善

**可能原因与解决：**
```yaml
# 原因1：学习率过小
train.optimizer.lr: 1.0e-3  # 从3e-4增加到1e-3

# 原因2：批次过小
train.batch_size: 256       # 从128增加到256

# 原因3：网络容量不足
model.head.layers: [512, 512, 512, 256, 128, 100]

# 原因4：正则化过强
train.optimizer.weight_decay: 5.0e-5  # 从1e-4减少
```

### 问题4：内存溢出或显存不足

**症状：**
- CUDA out of memory错误
- 系统内存不足
- 训练速度异常缓慢

**解决方案：**
```yaml
# 减少内存使用
train:
  batch_size: 64           # 减小批次
  amp: true               # 开启混合精度
  
model:
  head:
    layers: [512, 256, 100]  # 简化网络

lnn:
  max_new_total: 64        # 限制再生规模
  surgery_interval_steps: 1500  # 减少手术频率
```

---

## 高级优化技巧

### 1. 动态参数调整

**实现方式：** 在训练过程中根据epoch动态调整参数

```python
# 在训练器中添加动态调整逻辑
def adjust_lnn_params(epoch, model):
    if epoch < 50:
        # 训练初期：保守设置
        model.death_threshold = 2.0
        model.surgery_interval_steps = 1200
    elif epoch < 100:
        # 训练中期：平衡设置
        model.death_threshold = 1.0
        model.surgery_interval_steps = 800
    else:
        # 训练后期：激进设置
        model.death_threshold = 0.5
        model.surgery_interval_steps = 400
```

### 2. 自适应学习率调整

**基于LNN结构变化调整学习率：**

```python
def adaptive_lr_adjustment(optimizer, structure_change_ratio):
    """
    根据结构变化幅度调整学习率
    structure_change_ratio: 本轮结构变化的比例
    """
    if structure_change_ratio > 0.1:  # 大幅结构变化
        for param_group in optimizer.param_groups:
            param_group['lr'] *= 0.5  # 降低学习率
    elif structure_change_ratio < 0.01:  # 结构稳定
        for param_group in optimizer.param_groups:
            param_group['lr'] *= 1.1  # 适度提高学习率
```

### 3. 多阶段训练策略

**分阶段使用不同的配置：**

```yaml
# 阶段1：结构探索阶段（0-50 epochs）
stage1:
  death_threshold: 1.5
  surgery_interval_steps: 1000
  regrow.enabled: true
  
# 阶段2：性能优化阶段（50-100 epochs）
stage2:
  death_threshold: 1.0
  surgery_interval_steps: 600
  regrow.per_layer_fraction: 0.03
  
# 阶段3：精细调优阶段（100-150 epochs）
stage3:
  death_threshold: 0.8
  surgery_interval_steps: 400
  regrow.enabled: false  # 停止再生，只剪枝
```

### 4. 集成多配置实验

**使用不同配置训练多个模型进行集成：**

```bash
#!/bin/bash
# 并行训练多个配置

# 配置1：保守LNN
python life_NN/run_experiment.py --config configs/conservative_lnn.yaml &

# 配置2：激进LNN  
python life_NN/run_experiment.py --config configs/aggressive_lnn.yaml &

# 配置3：平衡LNN
python life_NN/run_experiment.py --config configs/balanced_lnn.yaml &

wait

# 后续进行模型集成
python ensemble_models.py
```

### 5. 超参数自动搜索

**使用工具自动化超参数搜索：**

```python
import optuna

def objective(trial):
    # 自动搜索关键参数
    lr = trial.suggest_float('lr', 1e-5, 1e-2, log=True)
    death_threshold = trial.suggest_float('death_threshold', 0.1, 3.0)
    surgery_interval = trial.suggest_int('surgery_interval', 200, 2000, step=200)
    
    # 创建配置并训练
    config = create_config(lr, death_threshold, surgery_interval)
    accuracy = train_and_evaluate(config)
    
    return accuracy

# 启动搜索
study = optuna.create_study(direction='maximize')
study.optimize(objective, n_trials=50)
```

---

## 总结

通过详细的参数注释和优化指南，您现在可以：

✅ **理解每个参数的作用机制**  
✅ **根据不同场景选择合适的配置策略**  
✅ **系统性地进行参数调优**  
✅ **诊断和解决常见的训练问题**  
✅ **应用高级优化技巧提升实验效果**  

**建议的优化顺序：**
1. 从详细注释的配置文件开始
2. 建立稳定的基线性能
3. 逐步调优核心参数
4. 根据具体需求选择优化策略
5. 验证结果的稳定性和可重现性

记住：**参数调优是一个迭代过程**，需要结合具体的实验现象和性能需求来调整策略。

---

## 📋 配置修改最佳实践

### 🏗️ 分层配置架构说明

项目采用分层配置架构，避免参数重复，提高维护效率：

#### **📊 当前配置文件状态**

| 任务 | LNN配置路径 | Classic NN配置路径 | 状态 |
|------|-------------|-------------------|------|
| **CIFAR-100** | `life_NN/configs/tasks/cifar100.yaml` | `classic_NN/configs/cifar100.yaml` | ✅ 已优化 |
| **信用卡欺诈检测** | `life_NN/configs/tasks/creditcardfraud.yaml` | `classic_NN/configs/creditcardfraud.yaml` | ✅ 已优化 |
| **PTB语言模型** | `life_NN/configs/tasks/ptb.yaml` | `classic_NN/configs/ptb.yaml` | ✅ 已迁移 |

#### **🗂️ 配置文件架构**

```
life_NN/configs/
├── common/base.yaml          # 🔧 全局LNN基础配置
├── models/                   # 🏛️ 模型架构配置
│   ├── cnn.yaml             # CNN架构参数
│   ├── mlp.yaml             # MLP架构参数
│   └── lstm.yaml            # LSTM架构参数 ✅
├── tasks/                    # 🎯 任务特定配置
│   ├── cifar100.yaml        # CIFAR-100图像分类
│   ├── creditcardfraud.yaml # 信用卡欺诈检测
│   └── ptb.yaml             # PTB语言模型 ✅
└── legacy_backup/            # 📦 备份的原始配置
```

### 🎯 配置修改指南

#### **1. 全局LNN参数修改**
**文件位置**：`life_NN/configs/common/base.yaml`

**适用场景**：修改所有任务共享的LNN核心参数
```yaml
# 修改这些参数会影响所有LNN任务
lnn_defaults:
  life_decay: 1.0e-4          # 🔄 生命衰减率
  death_threshold: 2.0        # ⚰️ 死亡阈值
  kill_fraction_max: 0.01     # ✂️ 最大剪枝比例
  ema_alpha: 0.9              # 📊 重要性EMA系数
  surgery_interval_steps: 1500 # 🏥 手术间隔步数
  
  regrow_defaults:
    per_layer_fraction: 0.03  # 🌱 再生比例
    strategy: targeted        # 🎯 再生策略
    max_new_total: 128        # 📈 最大新增数量
```

#### **2. 模型架构参数修改**

##### **CNN架构参数修改**
**文件位置**：`life_NN/configs/models/cnn.yaml`

**适用场景**：修改所有CNN任务的架构参数
```yaml
# 修改这些参数会影响CIFAR-100等图像分类任务
life_cnn_backbone:
  output_dim: 512             # 🔢 输出特征维度
  channels: [64, 128, 256, 512] # 📺 各阶段通道数
  use_dropout: true           # 🎲 是否使用Dropout
  dropout_rate: 0.1           # 📉 Dropout比例
```

##### **MLP架构参数修改**
**文件位置**：`life_NN/configs/models/mlp.yaml`

**适用场景**：修改所有表格数据任务的架构参数
```yaml
# 修改这些参数会影响信用卡欺诈检测等表格数据任务
mlp_head:
  layers_template: [64, 128, 64, 32] # 🏗️ 网络层配置模板
  activation: ReLU            # ⚡ 激活函数
  life_config:
    death_threshold: 1.0      # ⚰️ MLP专用死亡阈值
    kill_fraction_max: 0.05   # ✂️ MLP专用剪枝比例
```

#### **3. 任务特定参数修改**

##### **CIFAR-100特定参数**
**文件位置**：`life_NN/configs/tasks/cifar100.yaml`

**适用场景**：仅修改CIFAR-100任务的特定参数
```yaml
# 数据集配置
dataset:
  name: CIFAR100
  num_classes: 100            # 🏷️ 类别数量
  normalization: imagenet     # 🎨 归一化方案

# 模型配置
model:
  backbone: life_cnn          # 🏛️ 使用生命CNN
  head:
    layers: [512, 768, 512, 256, 128, 100] # 🔢 分类头层配置

# LNN特定优化
lnn:
  surgery_interval_steps: 1500 # 🏥 CIFAR-100专用手术间隔
```

**常用修改示例**：
```bash
# 提升CIFAR-100准确率
- 增加网络深度：layers: [512, 768, 512, 512, 256, 128, 100]
- 调整学习率：optimizer.lr: 1.5e-3
- 减少剪枝激进度：lnn.kill_fraction_max: 0.005
```

##### **信用卡欺诈检测特定参数**
**文件位置**：`life_NN/configs/tasks/creditcardfraud.yaml`

**适用场景**：仅修改信用卡欺诈检测任务的特定参数
```yaml
# 数据集配置
dataset:
  name: CreditCardFraud
  path: dataset/creditcardfraud # 📁 数据路径
  target: Class               # 🎯 目标列名

# 训练配置（表格数据优化）
train:
  batch_size: 1024            # 📦 大批次适合表格数据
  epochs: 100                 # 🔄 较少轮数
  optimizer:
    lr: 3.0e-3                # 📈 较高学习率
    weight_decay: 1.0e-4      # 📉 较小权重衰减

# 模型配置
model:
  backbone: TabMLPBackbone    # 🏛️ 表格数据MLP
  head:
    layers: [64, 128, 64, 32, 1] # 🔢 二分类输出
```

**常用修改示例**：
```bash
# 处理不平衡数据
- 增加预热轮数：scheduler.warmup_epochs: 15
- 调整类别权重：loss.class_weight: [0.1, 0.9]
- 增加正则化：optimizer.weight_decay: 5.0e-4
```

##### **PTB语言模型特定参数**
**文件位置**：`life_NN/configs/tasks/ptb.yaml` ✅ **(已迁移并优化)**

**适用场景**：仅修改PTB语言建模任务的特定参数
```yaml
# 数据集配置
dataset:
  name: PTB
  path: dataset/PTB           # 📁 数据路径
  vocab_size: 10000           # 📚 词汇表大小
  sequence_length: 70         # 📏 序列长度

# 训练配置（序列数据优化）
train:
  batch_size: 64              # 📦 序列数据适中批次
  epochs: 200                 # 🔄 较多轮数
  
# 模型配置
model:
  backbone: LstmSmall         # 🏛️ LSTM架构
  embedding_dim: 256          # 🔤 词嵌入维度
  hidden_dim: 256             # 🧠 隐藏层维度
  num_layers: 2               # 📚 LSTM层数
```

**常用修改示例**：
```bash
# 提升语言模型性能
- 增加模型容量：hidden_dim: 512, embedding_dim: 512
- 调整序列长度：dataset.sequence_length: 100
- 增加LSTM层数：model.num_layers: 3
```

### 🔄 配置继承机制

配置参数按以下优先级合并：
1. **任务配置** (`tasks/*.yaml`) - 最高优先级
2. **模型配置** (`models/*.yaml`) - 中等优先级  
3. **基础配置** (`common/base.yaml`) - 最低优先级

**示例**：如果在`tasks/cifar100.yaml`中设置了`lnn.surgery_interval_steps: 1500`，它会覆盖`common/base.yaml`中的默认值。

### 🛠️ 实际操作示例

#### **场景1：全局调整LNN激进程度**
```bash
# 让所有LNN任务更保守（减少剪枝）
编辑文件：life_NN/configs/common/base.yaml
修改参数：
  kill_fraction_max: 0.005    # 从0.01减少到0.005
  death_threshold: 3.0        # 从2.0增加到3.0
影响范围：所有LNN任务（CIFAR-100、信用卡检测等）
```

#### **场景2：优化CIFAR-100性能**
```bash
# 仅针对CIFAR-100提升准确率
编辑文件：life_NN/configs/tasks/cifar100.yaml
修改参数：
  model.head.layers: [512, 768, 512, 512, 256, 128, 100]  # 增加深度
  train.optimizer.lr: 1.5e-3                              # 调整学习率
  lnn.surgery_interval_steps: 2000                         # 延长手术间隔
影响范围：仅CIFAR-100任务
```

#### **场景3：适配新的CNN任务**
```bash
# 为ImageNet等新任务创建配置
1. 复制：cp life_NN/configs/tasks/cifar100.yaml life_NN/configs/tasks/imagenet.yaml
2. 修改：
   - dataset.name: ImageNet
   - dataset.num_classes: 1000
   - model.head.layers: [512, 768, 512, 256, 128, 1000]
3. 其他参数自动继承CNN架构配置
```

### ⚠️ 注意事项

1. **参数优先级**：任务配置 > 模型配置 > 基础配置
2. **配置验证**：修改后使用`config_utils.py`验证配置正确性
3. **备份重要**：重大修改前备份原始配置
4. **测试必要**：配置修改后进行小规模测试验证
5. **文档同步**：配置修改后更新相关文档

### 🚀 快速配置检查命令

```bash
# 验证配置文件语法和继承
cd life_NN/configs
python -c "from config_utils import load_cifar100_config; print('✅ CIFAR-100配置正常')"
python -c "from config_utils import load_creditcard_config; print('✅ 信用卡配置正常')"

# 查看最终合并后的配置
python -c "from config_utils import load_cifar100_config; import yaml; print(yaml.dump(load_cifar100_config(), default_flow_style=False))"
```

---

## 层级动态变化参数详解 🆕

### 参数分类与优先级

#### 🔴 核心控制参数
- `lnn.layer_dynamics.enabled`：是否启用层级动态变化
- `lnn.layer_dynamics.safety_mode`：安全模式选择
- `lnn.layer_dynamics.enable_safety`：是否启用安全机制

#### 🟡 层级死亡参数
- `lnn.layer_dynamics.death.neuron_ratio_threshold`：存活神经元比例阈值
- `lnn.layer_dynamics.death.life_threshold`：层级生命值阈值
- `lnn.layer_dynamics.death.consecutive_periods`：连续低生命值周期数

#### 🟡 层级生长参数
- `lnn.layer_dynamics.birth.overfit_signal_periods`：过拟合信号周期数
- `lnn.layer_dynamics.birth.gradient_anomaly_threshold`：梯度异常阈值
- `lnn.layer_dynamics.birth.capacity_threshold`：容量饱和阈值

#### 🟢 安全约束参数
- `lnn.layer_dynamics.safety.min_network_depth`：最小网络深度
- `lnn.layer_dynamics.safety.max_layer_changes_per_epoch`：每epoch最大变化次数
- `lnn.layer_dynamics.safety.layer_change_cooldown`：层级变化冷却期

### 不同任务的推荐配置

#### **CIFAR-100（图像分类）**
```yaml
lnn:
  layer_dynamics:
    enabled: true
    safety_mode: "balanced"  # 平衡模式适合图像任务
    death:
      neuron_ratio_threshold: 0.05  # 标准阈值
      consecutive_periods: 5  # 适中观察期
    birth:
      overfit_signal_periods: 3  # 较快检测过拟合
      capacity_threshold: 0.9  # 标准容量阈值
    safety:
      min_network_depth: 3  # 图像任务最少3层
      max_layer_changes_per_epoch: 2  # 适中变化频率
```

#### **PTB（语言模型）**
```yaml
lnn:
  layer_dynamics:
    enabled: true
    safety_mode: "conservative"  # 语言模型需要保守策略
    death:
      neuron_ratio_threshold: 0.03  # 更严格的阈值
      consecutive_periods: 8  # 更长观察期
    birth:
      overfit_signal_periods: 5  # 语言模型需要更长确认期
      capacity_threshold: 0.95  # 更高容量阈值
    safety:
      min_network_depth: 4  # 语言模型需要更多层
      max_layer_changes_per_epoch: 1  # 保守变化频率
```

#### **CreditCardFraud（表格数据）**
```yaml
lnn:
  layer_dynamics:
    enabled: true
    safety_mode: "aggressive"  # 表格数据可以激进
    death:
      neuron_ratio_threshold: 0.08  # 适应不平衡数据
      consecutive_periods: 3  # 快速响应
    birth:
      overfit_signal_periods: 2  # 快速检测过拟合
      capacity_threshold: 0.85  # 较低容量阈值
    safety:
      min_network_depth: 2  # 表格数据可以较浅
      max_layer_changes_per_epoch: 3  # 允许频繁变化
```

### 常见问题与解决方案

#### **Q: 层级变化过于频繁**
```yaml
# 解决方案：增加约束
safety.max_layer_changes_per_epoch: 1
safety.layer_change_cooldown: 100
safety_mode: "conservative"
```

#### **Q: 网络深度不断减少**
```yaml
# 解决方案：保护网络深度
safety.min_network_depth: 4
death.neuron_ratio_threshold: 0.03  # 更严格的死亡条件
death.consecutive_periods: 8         # 更长的观察期
```

#### **Q: 训练性能下降**
```yaml
# 解决方案：暂时禁用或降低激进程度
enabled: false  # 临时禁用
# 或者
safety_mode: "conservative"
safety.performance_degradation_threshold: 0.05  # 更敏感的监控
```

---

通过这种分层配置架构，您可以高效地管理复杂的实验配置，避免重复代码，提高维护效率！🎯

**记住：层级动态变化是一个强大但复杂的功能。建议从默认配置开始，根据具体任务和数据特点逐步调优。始终监控训练日志中的结构变化信息，确保网络行为符合预期。**

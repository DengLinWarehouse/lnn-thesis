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
    └── 再生机制参数
```

### 参数重要性层级

#### 🔴 核心参数（直接影响性能）
- `train.optimizer.lr`（学习率）
- `train.epochs`（训练轮数）
- `model.head.layers`（网络架构）
- `lnn.death_threshold`（LNN死亡阈值）
- `lnn.surgery_interval_steps`（LNN手术间隔）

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
   python life_NN/run_experiment.py --config life_NN/configs/cifar100.yaml --mode train_from_scratch
   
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

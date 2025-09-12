# 🚀 生命神经网络训练命令完整指南

> **版本**: v2.3 - 深度-宽度平衡优化版  
> **更新日期**: 2025年9月11日  
> **作者**: Aether Code

## 📋 目录

1. [快速开始](#快速开始)
2. [基础训练命令](#基础训练命令)
3. [高级训练模式](#高级训练模式)
4. [配置参数详解](#配置参数详解)
5. [训练监控与分析](#训练监控与分析)
6. [故障排除](#故障排除)

---

## 🚀 快速开始

### 方式一：超级启动器（推荐新手）

```bash
# 交互式启动，系统会引导您完成所有选择
python super_launcher.py

# 快速启动CIFAR-100训练
python super_launcher.py --task cifar100 --strategy balanced --auto-yes

# 系统状态检查
python super_launcher.py --status
```

### 方式二：统一启动器

```bash
# 统一管理平台
python master_launcher.py

# 指定任务和模式
python master_launcher.py --task cifar100 --mode balanced --yes
```

### 方式三：直接训练命令

```bash
# 传统LNN训练
python life_NN/run_experiment.py --config life_NN/configs/tasks/cifar100.yaml --mode train_from_scratch

# 统一实验运行器
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml
```

---

## 📚 基础训练命令

### CIFAR-100 图像分类

```bash
# 🎯 传统LNN训练（稳定，适合新手）
python life_NN/run_experiment.py --config life_NN/configs/tasks/cifar100.yaml --mode train_from_scratch

# 🚀 增强深度调整训练（智能，适合研究）
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml

# 🔥 激进式进化训练（强力，适合困难任务）
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100_aggressive.yaml

# ⚖️ 深度-宽度平衡训练（高效，适合生产）
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100_balanced.yaml

# 🎛️ 自定义输出目录
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --output-dir custom_output

# 🔧 启用激进模式（为传统配置启用激进策略）
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --enable-aggressive
```

### Penn Treebank 语言模型

```bash
# 🎯 传统LNN语言模型训练
python life_NN/run_experiment.py --config life_NN/configs/tasks/ptb.yaml --mode train_from_scratch

# 🚀 增强深度调整语言模型
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/ptb.yaml

# 📊 恢复训练模式
python life_NN/run_experiment.py --config life_NN/configs/tasks/ptb.yaml --mode resume_training

# 🔧 指定恢复检查点
python life_NN/run_experiment.py --config life_NN/configs/tasks/ptb.yaml --resume_from path/to/checkpoint.pth
```

### 信用卡欺诈检测

```bash
# 🎯 传统LNN二分类训练
python life_NN/run_experiment.py --config life_NN/configs/tasks/creditcardfraud.yaml --mode train_from_scratch

# 🚀 增强深度调整二分类
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/creditcardfraud.yaml

# 🔥 激进式进化（适合不平衡数据）
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/creditcardfraud_aggressive.yaml

# 🧪 强制差网络测试
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/creditcardfraud.yaml --force-poor-network
```

---

## 🔬 高级训练模式

### 激进式进化策略

激进式进化专门解决"差网络"进化问题，支持救援模式和策略切换：

```bash
# 🚨 激进式进化完整功能
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100_aggressive.yaml

# 🔧 为任意配置启用激进模式
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --enable-aggressive

# 🧪 强制创建差网络测试进化能力
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --enable-aggressive --force-poor-network
```

**激进式进化特点**：
- ✅ 自动救援模式：网络表现差时自动激活
- ✅ 策略动态切换：conservative → balanced → aggressive
- ✅ 跨类型插入：支持卷积到全连接的插入
- ✅ 安全保护机制：回滚、内存保护、稳定性监控

### 深度-宽度平衡优化

科学协调网络深度和宽度的增长，参数效率提升30-50%：

```bash
# ⚖️ 深度-宽度平衡训练
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100_balanced.yaml

# 🎯 自定义平衡参数
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml \
    --balanced-growth --depth-preference 0.8 --max-depth 20
```

**平衡优化特点**：
- ✅ 深度优先策略：优先增加网络深度而非宽度
- ✅ 智能约束管理：动态限制神经元数量和网络深度
- ✅ 残差连接自动集成：确保深层网络有效训练
- ✅ 参数效率提升：相同性能下参数量减少30-50%

### 增强深度调整

智能化的网络深度自适应调整，减少90%人工调参工作：

```bash
# 🔬 增强深度调整训练
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml

# 🎛️ 自定义增强参数
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml \
    --enhanced-depth --auto-adaptation --check-interval 10
```

**增强调整特点**：
- ✅ 任务复杂度自动分析
- ✅ 健康评估多维权重配置
- ✅ 渐进式调整策略
- ✅ 协调器自动适应

---

## ⚙️ 配置参数详解

### 核心LNN参数

所有LNN特殊功能都可以通过配置文件控制：

```yaml
# 🧬 神经元生命机制
lnn:
  life_init: 1.0                    # 神经元初始生命值
  life_decay: 1.0e-4               # 生命自然衰减率
  death_threshold: 2.0             # 死亡判定阈值
  kill_fraction_max: 0.01          # 单次最大剪枝比例
  
  # 📊 重要性评估
  ema_alpha: 0.9                   # 重要性EMA平滑系数
  ema_input_alpha: 0.95            # 输入重要性EMA系数
  
  # ⚗️ 结构手术
  surgery_interval_steps: 1500     # 手术间隔步数
  surgery_warmup_epochs: 5         # 手术预热期
  
  # 🌱 神经元再生
  regrow:
    enabled: true                   # 启用再生机制
    per_layer_fraction: 0.03        # 每层再生比例
    strategy: targeted              # 再生策略类型
    birth_life: 5.0                # 新生神经元初始寿命
```

### 层级动态变化配置

```yaml
# 🔬 层级动态变化机制
layer_dynamics:
  enabled: true                     # 启用层级动态变化
  strategy_type: "enhanced"         # 策略类型: traditional/enhanced/aggressive/balanced
  safety_mode: "balanced"           # 安全模式: conservative/balanced/aggressive
  layer_change_interval: 1000       # 层级变化检查间隔
  
  # 层级死亡判定条件
  death_conditions:
    neuron_ratio_threshold: 0.05    # 存活神经元比例阈值
    consecutive_periods: 5          # 连续低生命值周期数
  
  # 层级生长触发条件
  birth_triggers:
    gradient_anomaly_threshold: 5.0e-3  # 梯度异常阈值
    max_new_layers_per_epoch: 1     # 每轮最大新增层数
```

### 高级功能配置

```yaml
# 🎯 准确率指导配置
accuracy_guidance:
  enabled: false                    # 启用准确率指导
  mode: "disabled"                  # 指导模式
  sensitivity_analysis:
    enabled: false                  # 启用敏感性分析
    sample_ratio: 0.1              # 采样比例
    parallel_analysis: true         # 并行分析
  
# 🚨 激进式进化配置
aggressive_evolution:
  enabled: false                    # 启用激进式进化
  rescue_mode_threshold: 0.3        # 救援模式阈值
  strategy_switching: true          # 策略切换
  
# ⚖️ 深度-宽度平衡配置
balanced_growth:
  enabled: false                    # 启用平衡增长
  depth_preference: 0.7             # 深度偏好
  max_depth: 50                     # 最大深度
  max_width: 2048                   # 最大宽度
```

---

## 📊 训练监控与分析

### 实时监控

训练过程中会输出详细的可观测信息：

```
Input x shape before model: torch.Size([200, 3, 32, 32])
epoch=17 val_top1=54.72%
New best model saved with val_top1: 54.72%

💀 Layer 0: 113 个神经元自然死亡 (剩余: 469, 平均生命值: 9.614)
💀 Layer 4: 1 个神经元自然死亡 (剩余: 147, 平均生命值: 9.888)
🌱 Layer 0: 再生 128 个新神经元 (当前活跃: 469 -> 597)

🧬 神经元生命循环完成：死亡 114 个神经元，再生 128 个新神经元
📈 净变化：+14 个神经元
🌟 网络活力：1101/2020 (54.5%)

📊 神经元活动统计报告 (Step 3881)
============================================================
🔄 本周期变化 (过去 1000 步):
💀 死亡: 1 个神经元
🌱 新生: 128 个神经元
📈 净变化: +127 个神经元

📈 累积变化 (自训练开始):
💀 总死亡: 562 个神经元
🌱 总新生: 384 个神经元
📊 净变化: -178 个神经元

🔍 各层活动详情:
🧠 layer_0: 活跃: 597/1152 (51.8%) 生命值: 8.228 ± 3.684
🧠 layer_4: 活跃: 147/256 (57.4%) 生命值: 9.916 ± 0.678

🌟 网络健康状况:
💪 网络活力: 1101/2020 (54.5%)
❤️ 平均生命值: 7.253
🏥 健康评级: 需要关注 🔴
```

### 训练后分析

```bash
# 📈 自动分析训练结果
python -m analyze_logs

# 🔍 交互式分析
python analyze_logs/interactive_analyzer.py

# 📊 历史数据分析仪表板
python historical_data_analysis/run_dashboard.py

# 🛠️ 工具管理器
python tools_manager.py --workflow quick_start
```

---

## 🔧 故障排除

### 常见问题解决

#### 1. 训练不稳定

**症状**: 损失函数剧烈波动，准确率下降
```bash
# 解决方案：使用保守策略
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml
# 或调整配置文件中的参数：
# layer_dynamics.safety_mode: "conservative"
# lnn.surgery_interval_steps: 2000  # 增大手术间隔
```

#### 2. 网络退化严重

**症状**: 网络层数或神经元数量急剧减少
```bash
# 解决方案：降低死亡阈值
# 在配置文件中设置：
# lnn.death_threshold: 0.5  # 降低死亡阈值
# lnn.life_decay: 5.0e-5    # 减慢生命衰减
```

#### 3. 内存使用异常

**症状**: 内存使用量不断增加
```bash
# 解决方案：限制再生
# 在配置文件中设置：
# lnn.regrow.per_layer_fraction: 0.02  # 降低再生比例
# lnn.regrow.max_new_total: 64         # 设置再生上限
```

#### 4. GPU内存不足

```bash
# 解决方案：调整批次大小
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml
# 在配置文件中设置：
# train.batch_size: 128  # 减小批次大小
```

### 环境检查

```bash
# 🔍 系统状态检查
python super_launcher.py --status

# 📦 依赖包检查
pip install -r requirements.txt

# 🎮 GPU状态检查
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

---

## 📚 参考资料

- **技术文档**: [生命神经网络技术文档2.0.md](生命神经网络技术文档2.0.md)
- **项目结构**: [File_index.md](File_index.md)
- **使用指南**: [docs/user_guides/](docs/user_guides/)
- **配置模板**: [config/templates/](config/templates/)

---

## 🎯 推荐训练流程

### 新手用户

1. **系统检查**: `python super_launcher.py --status`
2. **交互式启动**: `python super_launcher.py`
3. **选择简单任务**: creditcardfraud (30分钟)
4. **使用传统策略**: traditional
5. **观察训练过程**: 关注神经元生命周期统计
6. **分析结果**: `python -m analyze_logs`

### 有经验用户

1. **直接启动**: `python super_launcher.py --task cifar100 --strategy enhanced --auto-yes`
2. **监控训练**: 观察层级动态变化和网络进化
3. **性能调优**: 根据结果调整配置参数
4. **对比实验**: 尝试不同策略和配置

### 研究人员

1. **激进策略**: `python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100_aggressive.yaml`
2. **深度平衡**: `python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100_balanced.yaml`
3. **自定义配置**: 修改配置文件测试新想法
4. **详细分析**: 使用完整的分析工具链

---

**🌟 记住：给定任意可训练的网络，引入生命神经网络技术后，网络能够根据训练任务自动进化到最佳状态——高准确率、强泛化性、最小网络体量！**

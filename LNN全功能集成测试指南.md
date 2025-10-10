# 🧬 生命神经网络全功能集成测试指南

## 📋 概述

本指南提供了LNN（生命神经网络）所有技术特性的集成测试方案，包含**快速功能验证**和**完整性能测试**两种模式。

---

## 🚀 快速开始（推荐：5-10分钟验证）

### 方式一：快速功能验证

**目标**：在5-10分钟内快速验证所有LNN功能是否能正常触发  
**特点**：极激进参数，仅3轮训练，不关注性能

```bash
# Windows
python run_quick_function_test.py

# Linux/Mac
python3 run_quick_function_test.py
```

**配置文件**：`life_NN/configs/tasks/cifar100_quick_function_test.yaml`

---

## 🧪 完整集成测试（40-60分钟）

### 方式二：全功能性能测试

**目标**：完整测试所有功能并评估性能表现  
**特点**：平衡参数，20轮训练，关注稳定性和性能

```bash
# Windows
run_integration_test.bat
# 或
python run_full_integration_test.py

# Linux/Mac
bash run_integration_test.sh
# 或
python3 run_full_integration_test.py
```

**配置文件**：`life_NN/configs/tasks/cifar100_full_integration_test.yaml`

---

## 📊 功能覆盖矩阵

### ✅ 已启用的功能（全部10项）

| 分类 | 功能 | 快速验证 | 完整测试 | 说明 |
|------|------|---------|---------|------|
| **神经元级** | 生命值动态更新 | ✅ 20步间隔 | ✅ 600步间隔 | 生命值衰减、EMA更新 |
| | 神经元死亡与剪枝 | ✅ 极激进 | ✅ 适度 | 低生命值神经元移除 |
| | 神经元再生 | ✅ 高比例 | ✅ 适中比例 | 目标化再生策略 |
| | 多维度重要性评估 | ✅ 频繁更新 | ✅ 适中更新 | 梯度+Fisher+激活值+敏感性 |
| **层级级** | 层级动态插入 | ✅ 30步间隔 | ✅ 500步间隔 | 智能位置选择 |
| | 层级健康监控与删除 | ✅ 极宽松触发 | ✅ 适中触发 | 存活率+梯度+健康度 |
| | 网络深度自适应调整 | ✅ 2-12层 | ✅ 3-18层 | 渐进阶段转换 |
| **分支级** | 分支动态生长 | ✅ 5步检查 | ✅ 50步检查 | 4种结构（卷积/MLP/注意力/混合） |
| | 分支竞争与死亡 | ✅ 极激进 | ✅ 适度 | 重要性+冗余度+负贡献 |
| | 分支融合 | ✅ 3步预热 | ✅ 50步预热 | 自适应权重 |
| | 主网接管机制 | ✅ 易触发 | ✅ 适中触发 | 最佳表现者替代 |
| **辅助** | 准确率指导进化 | ✅ 50步分析 | ✅ 180步分析 | 敏感性分析 |
| | 深度-宽度平衡 | ✅ 启用 | ✅ 启用 | 参数量控制 |
| | 激进式救援模式 | ✅ 50%触发 | ✅ 22%触发 | 低准确率救援 |
| | 增强再生管理 | ✅ 启用 | ✅ 启用 | 智能再生控制 |

---

## 📝 配置文件对比

### 1. 快速功能验证配置

**文件**：`life_NN/configs/tasks/cifar100_quick_function_test.yaml`

```yaml
train:
  epochs: 3                              # 仅3轮
  batch_size: 64                         # 小批次

lnn:
  surgery_interval_steps: 20             # 极短间隔
  life_decay: 2.0e-3                     # 极高衰减
  death_threshold: 1.2                   # 极低阈值

branch_evolution:
  evolution_check_interval: 5            # 每5步检查
  growth_triggers:
    threshold: 0.1                       # 总能触发

layer_dynamics:
  layer_change_interval: 30              # 每30步检查
  death_conditions:
    neuron_ratio_threshold: 0.25         # 25%存活就可能死亡
    consecutive_periods: 1               # 立即触发

logging:
  level: DEBUG                           # 详细日志
  log_interval_steps: 5                  # 极频繁输出
```

**特点**：
- ✅ 5-10分钟完成
- ✅ 能看到所有功能的日志
- ❌ 准确率很低（不关注）
- ❌ 训练不稳定（预期行为）

---

### 2. 完整集成测试配置

**文件**：`life_NN/configs/tasks/cifar100_full_integration_test.yaml`

```yaml
train:
  epochs: 20                             # 20轮
  batch_size: 128                        # 适中批次

lnn:
  surgery_interval_steps: 600            # 适中间隔
  life_decay: 8.5e-4                     # 适度衰减
  death_threshold: 1.8                   # 适中阈值
  hierarchical_evolution:
    safe_mode: true                      # 启用安全模式

branch_evolution:
  evolution_check_interval: 50           # 每50步检查
  growth_triggers:
    threshold: 5.0e-3                    # 合理触发条件

layer_dynamics:
  safety_mode: "balanced"                # 平衡模式
  layer_change_interval: 500             # 适中检查频率

logging:
  level: INFO                            # 标准日志
  log_interval_steps: 15
```

**特点**：
- ✅ 40-60分钟完成
- ✅ 功能全面触发
- ✅ 训练相对稳定
- ✅ 有一定准确率表现

---

## 🔍 预期观察到的日志事件

### 神经元级事件
```
[INFO] Neuron surgery at step 20: 
  - Dead neurons: 15 (3.2%)
  - Regrown neurons: 8 (1.7%)
  - Importance updated: gradient=0.45, fisher=0.28
```

### 层级级事件
```
[INFO] Layer insertion at step 350:
  - Position: after layer 5
  - Type: LifeLinear(128 -> 256)
  - Insertion score: 0.62

[INFO] Layer deletion at step 480:
  - Layer index: 7
  - Reason: Low survival rate (12%)
  - Network depth: 10 -> 9
```

### 分支级事件
```
[INFO] Branch birth at step 120:
  - Branch ID: branch_2
  - Type: conv_residual
  - Connection: layer_4
  - Initial life: 2.0

[INFO] Branch death at step 450:
  - Branch ID: branch_1
  - Reason: High redundancy (0.87)
  - Lifetime: 330 steps

[INFO] Mainnet takeover at step 680:
  - Old main health: 0.22
  - New main (branch_3) importance: 0.71
```

### 辅助功能事件
```
[INFO] Accuracy-guided evolution:
  - Sensitivity analysis completed
  - Top sensitive neurons marked for protection

[INFO] Aggressive evolution triggered:
  - Accuracy: 0.18 < threshold (0.22)
  - Rescue mode activated
  - Strategy: aggressive depth growth

[INFO] Balanced growth adjustment:
  - Total neurons: 95,234
  - Depth preference: 0.68
  - Width capped to maintain balance
```

---

## ⚙️ 环境要求

### 必需依赖
```bash
pip install torch torchvision
pip install pyyaml
pip install tensorboard
pip install numpy
```

### 可选依赖（用于测试脚本）
```bash
pip install pytest pytest-cov      # 单元测试
pip install flake8 black           # 代码质量
```

### 系统要求
- **Python**: 3.8+
- **GPU**: 推荐（CPU也可运行但较慢）
- **内存**: 至少8GB RAM
- **存储**: 至少5GB可用空间（数据集+实验输出）

---

## 📂 输出结构

```
life_NN/experiments/
├── cifar100_quick_function_test/          # 快速验证输出
│   ├── checkpoints/                       # 模型检查点
│   │   ├── checkpoint_epoch_1.pth
│   │   ├── checkpoint_epoch_2.pth
│   │   └── checkpoint_epoch_3.pth
│   ├── runs/                              # TensorBoard日志
│   │   └── [时间戳]/
│   ├── logs/                              # 训练日志
│   │   ├── training.log
│   │   ├── neuron_events.log
│   │   ├── layer_events.log
│   │   └── branch_events.log
│   └── visualizations/                    # 可视化图表
│       ├── branch_lifecycle.png
│       ├── network_topology.png
│       └── importance_heatmap.png
│
└── cifar100_full_integration_test/        # 完整测试输出
    ├── checkpoints/
    ├── runs/
    ├── logs/
    ├── visualizations/
    └── integration_test_report.md         # 测试报告
```

---

## 🐛 常见问题

### Q1: PyTorch未安装
```bash
# 安装PyTorch (CPU版本)
pip install torch torchvision torchaudio

# 安装PyTorch (CUDA 11.8版本)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Q2: CIFAR-100数据集未下载
```python
# 脚本会自动下载，也可以手动下载
# 确保存放在: dataset/CIFAR-100/
```

### Q3: 内存不足
```yaml
# 修改配置文件中的batch_size
train:
  batch_size: 32  # 降低批次大小
```

### Q4: 没有看到预期的日志事件
```yaml
# 使用快速验证配置，参数更激进
# 或检查日志级别是否为DEBUG/INFO
logging:
  level: DEBUG
```

### Q5: 训练中断后如何恢复
```yaml
# 修改配置文件
resume_from: life_NN/experiments/xxx/checkpoints/best_model.pth
resume_policy: resume  # 完全恢复训练状态
```

---

## 📊 查看训练结果

### 1. 实时监控（TensorBoard）
```bash
tensorboard --logdir=life_NN/experiments/cifar100_quick_function_test/runs
# 浏览器打开: http://localhost:6006
```

### 2. 查看日志文件
```bash
# Windows
type life_NN\experiments\cifar100_quick_function_test\logs\training.log

# Linux/Mac
cat life_NN/experiments/cifar100_quick_function_test/logs/training.log
```

### 3. 查看生成的报告
```bash
# 完整测试会生成Markdown报告
# 位置: life_NN/experiments/cifar100_full_integration_test/integration_test_report.md
```

---

## 🎯 成功标准

### 快速功能验证
- ✅ 程序能正常运行3轮训练
- ✅ 日志中能看到所有类型的进化事件
- ✅ 生成了检查点和可视化图表
- ❌ 准确率高低不重要

### 完整集成测试
- ✅ 程序能稳定完成20轮训练
- ✅ 所有功能都有触发记录
- ✅ Top-1准确率 > 基线（纯CNN）
- ✅ 参数增长控制在合理范围（+10-20%）
- ✅ 无崩溃或严重警告

---

## 📚 相关文档

1. **项目健康度审计报告**: `项目健康度审计报告_2025-10-10.md`
2. **技术文档**: `docs/technical_docs/生命神经网络技术文档3.0.md`
3. **实现计划**: `生命神经网络自由分支进化实现计划.md`
4. **CI/CD报告**: `分支合并总结_2025-10-10.md`

---

## 🚦 下一步

### 如果快速验证通过
1. ✅ 运行完整集成测试
2. ✅ 分析性能指标
3. ✅ 对比不同随机种子的结果
4. ✅ 进入P0-2重构阶段

### 如果发现问题
1. 🔍 查看详细日志定位错误
2. 🐛 在issues中报告问题
3. 🛠️ 使用pytest运行单元测试
4. 📖 查阅技术文档

---

**最后更新**: 2025-10-10  
**维护者**: LNN开发团队


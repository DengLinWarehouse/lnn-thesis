# LNN功能配置管理指南

## 📋 概述

本指南介绍生命神经网络(LNN)的新功能配置管理架构，实现了**公共配置 + 功能配置 + 任务配置**的分层管理模式。

## 🏗️ 配置架构

```
life_NN/configs/
├── common/           # 公共配置
│   ├── base.yaml
│   ├── lnn_defaults.yaml
│   ├── training_defaults.yaml
│   └── model_life_defaults.yaml
├── features/         # LNN功能配置
│   ├── hierarchical_evolution_strategy.yaml
│   ├── enhanced_depth_adjustment.yaml
│   ├── aggressive_evolution.yaml
│   ├── balanced_growth.yaml
│   ├── accuracy_guidance.yaml
│   └── enhanced_regeneration.yaml
├── models/           # 模型特定配置
│   ├── cnn.yaml
│   ├── mlp.yaml
│   └── lstm.yaml
├── modes/            # 训练模式配置
│   ├── beginner.yaml
│   ├── balanced.yaml
│   ├── advanced.yaml
│   ├── aggressive.yaml
│   └── traditional.yaml
└── tasks/            # 任务特定配置
    ├── cifar100.yaml
    ├── creditcardfraud.yaml
    └── ptb.yaml
```

## 🔧 功能配置文件

### 0. hierarchical_evolution_strategy.yaml
LNN技术层级进化策略完整配置，包含：
- 改进的插入位置查找器配置
- 增强的调整执行器配置
- 日志优化系统配置
- 网络结构安全检查配置
- 性能优化和监控配置

### 1. enhanced_depth_adjustment.yaml
LNN技术深度调整功能组件的配置，包含：
- 任务复杂度分析配置
- 健康评估权重配置
- 渐进式调整策略配置
- 进化协调器配置

### 2. aggressive_evolution.yaml
LNN技术激进式进化功能组件的配置，包含：
- 自动激活条件
- 救援模式配置
- 三阶段进化策略
- 安全保护配置

### 3. balanced_growth.yaml
LNN技术深度-宽度平衡增长功能组件的配置，包含：
- 深度优先策略配置
- 增长控制配置
- 性能监控配置

### 4. accuracy_guidance.yaml
LNN技术准确率指导功能组件的配置，包含：
- 敏感性分析配置
- 多目标优化配置

### 5. enhanced_regeneration.yaml
LNN技术再生管理功能组件的配置，包含：
- 自适应控制配置
- 内存安全管理配置

## 📝 任务配置文件使用方式

### 功能开关配置
在任务配置文件中使用`lnn_features`来控制功能启用：

```yaml
# 🎯 LNN功能开关（通过features引用）
lnn_features:
  hierarchical_evolution_strategy: true   # 启用层级进化策略功能
  enhanced_depth_adjustment: true         # 启用增强深度调整功能
  aggressive_evolution: true              # 启用激进式进化功能
  balanced_growth: true                   # 启用深度-宽度平衡功能
  accuracy_guidance: true                 # 启用准确率指导功能
  enhanced_regeneration: true             # 启用增强再生管理功能
```

### 功能特定覆盖配置
使用`feature_overrides`来覆盖功能配置的默认参数：

```yaml
# 📈 任务特定功能配置覆盖
feature_overrides:
  # 层级进化策略功能的任务特定覆盖
  hierarchical_evolution_strategy:
    insertion_finder:
      min_insertion_score: 0.45             # CIFAR-100优化阈值
      max_network_depth: 20                 # 图像任务深度限制
    logging_system:
      optimization_level: "extreme"         # 生产环境极简日志
      
  # 增强深度调整功能的任务特定覆盖
  enhanced_depth_adjustment:
    task_complexity:
      data_analysis_ratio: 0.05             # 图像数据采样率
    progressive_adjustment:
      stability_periods: 8                  # 图像任务观察期
      
  # 激进式进化功能的任务特定覆盖
  aggressive_evolution:
    activation_conditions:
      accuracy_threshold: 0.25              # CIFAR-100特定阈值
```

## 🔄 配置合并优先级

配置管理器按以下优先级合并配置（从低到高）：

1. **公共基础配置** (`base.yaml`)
2. **专门公共配置** (`lnn_defaults.yaml`, `training_defaults.yaml`, `model_life_defaults.yaml`)
3. **模型特定配置** (`cnn.yaml`, `mlp.yaml`, `lstm.yaml`)
4. **训练模式配置** (`beginner.yaml`, `balanced.yaml`, `advanced.yaml`, `aggressive.yaml`, `traditional.yaml`)
5. **任务特定配置** (`cifar100.yaml`, `creditcardfraud.yaml`, `ptb.yaml`)
6. **功能配置** (根据`lnn_features`开关自动加载)
7. **功能覆盖配置** (`feature_overrides`中的任务特定覆盖)
8. **自定义覆盖配置** (代码中传入的`custom_overrides`)

## 💡 使用示例

### 基本使用
```python
from life_NN.configs.enhanced_config_manager import EnhancedLNNConfigManager

# 创建配置管理器
config_manager = EnhancedLNNConfigManager()

# 构建CIFAR-100任务的配置
config = config_manager.build_unified_config(
    task_name="cifar100",
    mode_name="advanced"
)

# 功能配置会根据cifar100.yaml中的lnn_features自动加载
```

### 自定义功能组合
```python
# 如果需要自定义功能组合，可以通过custom_overrides
custom_overrides = {
    "lnn_features": {
        "hierarchical_evolution_strategy": True,  # 启用层级进化策略
        "enhanced_depth_adjustment": False,       # 禁用增强深度调整
        "aggressive_evolution": True,             # 启用激进式进化
        "balanced_growth": False,                 # 禁用深度-宽度平衡
        "accuracy_guidance": True,                # 启用准确率指导
        "enhanced_regeneration": False            # 禁用增强再生
    }
}

config = config_manager.build_unified_config(
    task_name="cifar100",
    mode_name="advanced",
    custom_overrides=custom_overrides
)
```

## ✅ 优势

1. **分离关注点**: 功能配置与任务配置完全分离
2. **消除冗余**: LNN功能配置不再在每个任务文件中重复
3. **提高可维护性**: 功能配置集中管理，便于统一更新
4. **增强灵活性**: 通过开关组合不同功能，支持灵活的功能配置
5. **简化任务配置**: 任务配置只包含开关和任务特定参数
6. **向后兼容**: 保持与现有代码的兼容性

## 🔍 配置验证

配置管理器会自动验证：
- 必需目录的存在性
- 功能配置文件的有效性
- 配置参数的一致性
- 功能开关的正确性

如果发现问题，会输出警告信息并提供默认配置。

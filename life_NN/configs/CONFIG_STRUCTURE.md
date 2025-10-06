# 生命神经网络配置文件结构说明

## 📁 配置文件组织结构

```
life_NN/configs/
├── common/                     # 🔧 公共配置文件
│   ├── base.yaml              # 基础配置
│   ├── lnn_defaults.yaml      # LNN默认参数
│   ├── model_life_defaults.yaml # 模型生命机制默认配置
│   └── training_defaults.yaml # 训练默认参数
├── features/                  # 🧬 LNN功能特定配置
│   ├── hierarchical_evolution_strategy.yaml # 层级进化策略配置
│   ├── enhanced_depth_adjustment.yaml       # 增强深度调整配置
│   ├── aggressive_evolution.yaml            # 激进式进化配置
│   └── ...                                  # 其他功能配置
├── models/                    # 🏗️ 模型特定配置
│   ├── accuracy_guided.yaml   # 准确率指导配置
│   ├── cnn.yaml              # CNN模型配置
│   ├── lstm.yaml             # LSTM模型配置
│   └── mlp.yaml              # MLP模型配置
├── modes/                     # 🎯 训练模式配置
│   ├── beginner.yaml         # 新手模式
│   ├── balanced.yaml         # 平衡模式
│   ├── advanced.yaml         # 高级模式
│   ├── aggressive.yaml       # 激进进化模式
│   └── traditional.yaml     # 传统LNN模式
└── tasks/                     # 📊 任务特定配置
    ├── cifar100.yaml         # CIFAR-100图像分类
    ├── creditcardfraud.yaml  # 信用卡欺诈检测
    └── ptb.yaml              # Penn Treebank语言模型
```

## 🎯 配置文件使用方式

### 方式1：统一启动器（推荐）
```bash
# 使用master_launcher.py，自动组合配置
python master_launcher.py --task cifar100 --mode beginner --yes
python master_launcher.py --task cifar100 --mode advanced --yes
```

### 方式2：直接指定配置文件
```bash
# 使用单一任务配置文件（会自动加载默认模式）
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml
```

### 方式3：配置管理器API
```python
from life_NN.configs.enhanced_config_manager import EnhancedLNNConfigManager

manager = EnhancedLNNConfigManager()
config = manager.build_unified_config('cifar100', mode='advanced')
```

## 📋 配置文件层次结构

### 1. 🔧 公共配置层 (common/)
- **作用**: 提供所有任务通用的基础配置
- **包含**: 基础训练参数、LNN核心参数、默认优化器设置
- **优先级**: 最低（可被其他层覆盖）

### 2. 🧬 功能配置层 (features/)
- **作用**: 定义LNN特定功能的详细配置
- **包含**: 层级进化策略、深度调整、激进进化等功能配置
- **优先级**: 中等（根据功能开关自动加载）

### 3. 🏗️ 模型配置层 (models/)
- **作用**: 定义特定模型架构的配置
- **包含**: 模型结构、层配置、准确率指导设置
- **优先级**: 中等

### 4. 🎯 模式配置层 (modes/)
- **作用**: 定义不同训练模式的参数
- **包含**: 训练策略、优化参数、进化设置
- **优先级**: 较高

### 5. 📊 任务配置层 (tasks/)
- **作用**: 定义特定任务的配置
- **包含**: 数据集设置、任务特定参数、输出配置
- **优先级**: 最高（最终覆盖）

## 🔄 配置合并规则

配置文件按以下顺序加载和合并：

1. **公共配置** (`common/base.yaml` + `common/lnn_defaults.yaml` + ...)
2. **功能配置** (根据`lnn_features`开关自动加载对应的`features/*.yaml`)
3. **模型配置** (`models/cnn.yaml` 或其他模型配置)
4. **模式配置** (`modes/beginner.yaml` 或其他模式配置)
5. **任务配置** (`tasks/cifar100.yaml` 或其他任务配置)
6. **功能覆盖** (`feature_overrides`中的任务特定参数覆盖)

后加载的配置会覆盖先加载的同名参数。

## 🎛️ 训练模式说明

| 模式 | 特点 | 适用场景 | 主要配置差异 |
|------|------|----------|-------------|
| **beginner** | 简化配置，快速上手 | 新手用户，快速体验 | 较少轮数，保守参数 |
| **balanced** | 性能与易用性平衡 | 日常训练，推荐设置 | 标准参数，平衡权重 |
| **advanced** | 全功能开启 | 高级用户，最佳性能 | 更多轮数，激进参数 |
| **aggressive** | 激进式进化策略 | 研究实验，差网络救援 | 进化协调器，救援模式 |
| **traditional** | 原始LNN | 对比实验，传统方法 | 禁用准确率指导 |

## 🚀 快速开始示例

### 新手模式CIFAR-100训练
```bash
python master_launcher.py --task cifar100 --mode beginner --yes
```

### 激进进化模式训练
```bash
python master_launcher.py --task cifar100 --mode aggressive --yes
```

### 自定义配置组合
```python
# Python API方式
from life_NN.configs.enhanced_config_manager import EnhancedLNNConfigManager

manager = EnhancedLNNConfigManager()

# 构建自定义配置
config = manager.build_unified_config(
    task='cifar100',
    mode='advanced',
    custom_overrides={
        'training.epochs': 200,
        'optimizer.lr': 0.002
    }
)
```

## 💡 配置文件最佳实践

1. **保持模块化**: 不同层次的配置文件职责分明
2. **避免重复**: 公共参数放在common/，特定参数放在对应层
3. **使用继承**: 利用配置管理器的自动合并功能
4. **文档化**: 每个配置参数都有清晰的注释说明
5. **版本控制**: 重要配置变更要有备份和版本记录

## 🔧 故障排除

### 配置加载失败
- 检查YAML语法是否正确
- 确认文件路径存在
- 查看配置管理器的错误日志

### 参数不生效
- 确认参数层次优先级
- 检查是否被后续配置覆盖
- 验证参数名称拼写

### 模式不识别
- 确认模式名称正确（beginner/balanced/advanced/aggressive/traditional）
- 检查modes/目录下是否有对应配置文件

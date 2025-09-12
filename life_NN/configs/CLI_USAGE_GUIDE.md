# 配置管理器命令行工具使用指南

## 🎯 工具简介

`enhanced_config_manager.py` 是生命神经网络的配置管理命令行工具，支持：
- 🔍 查看可用任务和模式
- 🛠️ 生成统一配置
- 📊 显示配置摘要
- ✅ 验证配置正确性
- 💾 保存配置文件

## 📋 基本用法

### 1. 查看可用选项
```bash
python life_NN/configs/enhanced_config_manager.py --list
```

输出示例：
```
📋 可用任务:
  • cifar100        - CIFAR-100图像分类 - 100类自然图像分类任务（推荐新手）
  • ptb             - Penn Treebank语言模型 - 英语语言建模任务
  • creditcardfraud - 信用卡欺诈检测 - 二分类欺诈检测任务

🎯 可用模式:
  • beginner     - 新手模式 - 简化配置，快速上手，训练稳定（推荐新用户）
  • balanced     - 平衡模式 - 性能与易用性平衡，日常训练推荐设置
  • advanced     - 高级模式 - 全功能开启，更多轮数，追求最佳性能
  • aggressive   - 激进进化模式 - 激进式进化策略，包含救援模式，适合研究实验
  • traditional  - 传统模式 - 原始LNN，无准确率指导，用于对比实验

💡 使用示例:
  # 新手快速开始
  python enhanced_config_manager.py cifar100 --mode beginner --summary
  
  # 研究实验配置
  python enhanced_config_manager.py cifar100 --mode aggressive --output ./configs --validate
  
  # 批量生成配置
  python enhanced_config_manager.py ptb --mode balanced --summary --output ./my_configs

🎯 模式选择建议:
  👶 初次使用: beginner
  📊 日常训练: balanced
  🚀 追求性能: advanced
  🔬 科研实验: aggressive
  📈 对比基线: traditional

📚 更多帮助:
  📖 详细文档: life_NN/configs/CLI_USAGE_GUIDE.md
  🔧 配置结构: life_NN/configs/CONFIG_STRUCTURE.md
```

### 2. 生成配置并查看摘要
```bash
python life_NN/configs/enhanced_config_manager.py cifar100 --mode beginner --summary
```

输出示例：
```
🔧 构建 cifar100 任务的统一配置...
  📋 加载基础配置...
  🧬 LNN核心配置...
  🚀 训练配置...
  🏗️ 模型生命机制配置...
  🏗️ 加载 CNN 模型配置...
  🎯 加载 beginner 模式配置...
  🎯 加载 cifar100 任务配置...
  🔍 验证配置一致性...
✅ cifar100 统一配置构建完成

📊 cifar100 配置摘要:
🎯 模式: beginner
🏗️ 模型类型: cnn
🧬 LNN功能: 启用
🎯 准确率指导: 启用
🚀 训练轮数: 50
📦 批次大小: 128
```

### 3. 验证配置
```bash
python life_NN/configs/enhanced_config_manager.py cifar100 --mode aggressive --validate
```

输出示例：
```
🔍 验证 cifar100 配置...
✅ 基本配置结构验证通过
✅ 模式配置 aggressive 验证通过
```

### 4. 保存配置到文件
```bash
python life_NN/configs/enhanced_config_manager.py cifar100 --mode balanced --output ./my_configs
```

输出示例：
```
✅ 配置已保存到: my_configs/cifar100_balanced_config.yaml
```

## 🎛️ 命令行参数详解

| 参数 | 简写 | 说明 | 示例 |
|------|------|------|------|
| `task` | - | 任务名称 | `cifar100`, `ptb`, `creditcardfraud` |
| `--mode` | `-m` | 训练模式 | `beginner`, `balanced`, `advanced`, `aggressive`, `traditional` |
| `--output` | `-o` | 输出目录 | `./configs`, `/path/to/output` |
| `--summary` | `-s` | 显示配置摘要 | 无需参数 |
| `--validate` | `-v` | 验证配置 | 无需参数 |
| `--list` | `-l` | 列出可用选项 | 无需参数 |

## 📊 训练模式详细对比

| 模式 | 特点 | 训练轮数 | 复杂度 | 适用场景 | 推荐用户 |
|------|------|----------|--------|----------|----------|
| **beginner** | 简化配置，训练稳定 | 50 | 低 | 快速体验，学习入门 | 👶 新手用户 |
| **balanced** | 性能与易用性平衡 | 100 | 中 | 日常训练，标准设置 | 📊 一般用户 |
| **advanced** | 全功能开启，追求性能 | 150 | 高 | 最佳性能，深度优化 | 🚀 高级用户 |
| **aggressive** | 激进进化，救援模式 | 100 | 高 | 研究实验，差网络救援 | 🔬 研究人员 |
| **traditional** | 原始LNN，无指导 | 100 | 中 | 对比基线，传统方法 | 📈 对比实验 |

### 🎯 模式选择指南

- **🆕 刚开始使用？** → `beginner` 模式，快速上手
- **📚 日常研究？** → `balanced` 模式，稳定可靠
- **🏆 追求极致？** → `advanced` 模式，最佳性能
- **🔬 实验创新？** → `aggressive` 模式，激进进化
- **📊 需要对比？** → `traditional` 模式，经典基线

## 🚀 实用示例

### 新手快速开始
```bash
# 生成新手模式配置并查看摘要
python life_NN/configs/enhanced_config_manager.py cifar100 --mode beginner --summary
```

### 研究实验配置
```bash
# 生成激进进化模式配置并保存
python life_NN/configs/enhanced_config_manager.py cifar100 --mode aggressive --output ./experiment_configs --summary --validate
```

### 批量验证配置
```bash
# 验证所有主要配置
python life_NN/configs/enhanced_config_manager.py cifar100 --mode beginner --validate
python life_NN/configs/enhanced_config_manager.py cifar100 --mode balanced --validate
python life_NN/configs/enhanced_config_manager.py cifar100 --mode advanced --validate
```

### 对比不同模式
```bash
# 生成并对比不同模式的配置摘要
python life_NN/configs/enhanced_config_manager.py cifar100 --mode beginner --summary
python life_NN/configs/enhanced_config_manager.py cifar100 --mode aggressive --summary
```

## 🔧 组合使用

可以同时使用多个选项：

```bash
# 生成、验证、保存并显示摘要
python life_NN/configs/enhanced_config_manager.py cifar100 --mode balanced --output ./configs --summary --validate
```

这将：
1. 🔧 构建 cifar100 + balanced 模式的统一配置
2. 💾 保存到 `./configs/cifar100_balanced_config.yaml`
3. 📊 显示配置摘要
4. ✅ 验证配置正确性

## 💡 使用技巧

### 1. 配置开发流程
```bash
# 1. 查看可用选项
python life_NN/configs/enhanced_config_manager.py --list

# 2. 生成配置并查看摘要
python life_NN/configs/enhanced_config_manager.py cifar100 --mode advanced --summary

# 3. 验证配置
python life_NN/configs/enhanced_config_manager.py cifar100 --mode advanced --validate

# 4. 保存最终配置
python life_NN/configs/enhanced_config_manager.py cifar100 --mode advanced --output ./final_configs
```

### 2. 快速对比模式差异
```bash
# 对比新手vs激进模式的区别
python life_NN/configs/enhanced_config_manager.py cifar100 --mode beginner --summary > beginner_summary.txt
python life_NN/configs/enhanced_config_manager.py cifar100 --mode aggressive --summary > aggressive_summary.txt
```

### 3. 批处理脚本
```bash
# Windows批处理示例
for mode in beginner balanced advanced aggressive traditional; do
    python life_NN/configs/enhanced_config_manager.py cifar100 --mode $mode --output ./all_configs --validate
done
```

## ⚠️ 注意事项

1. **任务名称必须准确**: 使用 `--list` 查看支持的任务
2. **模式名称可选**: 不指定模式时使用默认配置
3. **输出目录自动创建**: 不存在的目录会自动创建
4. **配置文件命名**: 格式为 `{task}_{mode}_config.yaml`

## 🔍 故障排除

### 常见错误及解决方案

| 错误 | 原因 | 解决方案 |
|------|------|----------|
| `任务名称错误` | 任务名拼写错误 | 使用 `--list` 查看正确名称 |
| `模式不存在` | 模式名拼写错误 | 检查 `modes/` 目录下的文件 |
| `配置验证失败` | 配置文件缺失或格式错误 | 检查配置文件完整性 |
| `权限错误` | 输出目录无写权限 | 检查目录权限或更换输出路径 |

### 调试技巧

```bash
# 查看详细错误信息
python life_NN/configs/enhanced_config_manager.py cifar100 --mode debug --validate 2>&1

# 检查配置文件结构
python life_NN/configs/enhanced_config_manager.py cifar100 --summary | grep -E "(模型|训练|LNN)"
```

## 🎉 总结

配置管理器命令行工具让您能够：
- ✅ 快速生成各种任务和模式的配置
- ✅ 验证配置文件的正确性
- ✅ 方便地查看配置摘要
- ✅ 灵活地保存和管理配置文件

这个工具是生命神经网络配置管理的核心组件，让配置生成和管理变得简单高效！

# 🚀 生命神经网络命令参考手册

> **版本**: v2.5 - 统一化命令集  
> **更新日期**: 2025年9月15日  
> **作者**: DengLinWarehouse

## 📋 目录

1. [快速启动命令](#快速启动命令)
2. [训练命令](#训练命令)
3. [配置管理命令](#配置管理命令)
4. [分析工具命令](#分析工具命令)
5. [系统管理命令](#系统管理命令)
6. [故障排除命令](#故障排除命令)

---

## 🚀 快速启动命令

### 一键启动（推荐新手）

```bash
# 🎯 交互式启动 - 系统引导完成所有选择
python super_launcher.py

# 🚀 快速启动CIFAR-100训练
python super_launcher.py --task cifar100 --strategy balanced --auto-yes

# 📊 系统状态检查
python super_launcher.py --status

# 🔧 显示帮助信息
python super_launcher.py --help
```

### 直接训练启动

```bash
# 🎯 统一实验运行器（推荐）- 使用配置文件中的训练模式
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/creditcardfraud.yaml
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/ptb.yaml

# 🔧 覆盖配置文件中的训练模式
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --mode train_from_scratch
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --mode resume_training

# 📊 传统训练方式
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --mode train_from_scratch
```

**训练模式说明**：
- **不指定 `--mode`**：使用配置文件中 `train.run_mode` 的设置
- **指定 `--mode`**：覆盖配置文件设置，强制使用指定的训练模式
- **配置文件参数**：
  - `train.run_mode`: 训练模式（train_from_scratch/resume_training/evaluate_only）
  - `resume_policy`: 恢复策略（resume/finetune/weights_only/auto/disabled）

---

## 🎯 训练命令

### CIFAR-100 图像分类

```bash
# 🎯 基础训练
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml

# 🔥 LNN激进模式训练（启用激进式进化功能）
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100_aggressive.yaml

# ⚖️ 深度-宽度平衡训练（参数效率提升30-50%）
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100_balanced.yaml

# 🎛️ 自定义输出目录
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --output-dir custom_output

# 🔧 启用激进模式（为任意配置启用激进策略）
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --enable-aggressive

# 🧪 强制差网络测试（测试进化能力）
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --force-poor-network
```

### Penn Treebank 语言模型

```bash
# 🎯 基础语言模型训练
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/ptb.yaml

# 📊 传统方式训练
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/ptb.yaml --mode train_from_scratch

# 🔄 恢复训练
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/ptb.yaml --mode resume_training

# 🔧 指定检查点恢复
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/ptb.yaml --resume_from path/to/checkpoint.pth
```

### 信用卡欺诈检测

```bash
# 🎯 基础二分类训练
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/creditcardfraud.yaml

# 🔥 LNN激进模式（适合不平衡数据）
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/creditcardfraud_aggressive.yaml

# 📊 传统方式训练
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/creditcardfraud.yaml --mode train_from_scratch
```

### 训练模式选择

| 模式 | 命令参数 | 适用场景 | 预期效果 |
|------|----------|----------|----------|
| **新手模式** | `--strategy beginner` | 初学者快速体验 | 35-50%准确率，30分钟 |
| **平衡模式** | `--strategy balanced` | 性能与稳定平衡 | 45-60%准确率，1-2小时 |
| **高级模式** | `--strategy advanced` | 追求最优性能 | 60-75%准确率，3-4小时 |
| **增强模式** | `--strategy enhanced` | 智能深度调整 | 减少90%调参工作 |
| **基础模式** | `--strategy traditional` | 对比测试基线 | LNN基础功能 |

---

## ⚙️ 配置管理命令

### 配置查看与生成

```bash
# 📋 查看所有可用配置
python life_NN/configs/enhanced_config_manager.py --list

# 📊 生成任务配置摘要
python life_NN/configs/enhanced_config_manager.py cifar100 --summary

# 🔧 生成特定模式配置
python life_NN/configs/enhanced_config_manager.py cifar100 --mode advanced --output custom_config.yaml

# ✅ 验证配置文件
python life_NN/configs/enhanced_config_manager.py --validate path/to/config.yaml
```

### 配置文件位置

```bash
# 📁 四层配置架构
life_NN/configs/
├── common/           # 公共配置
│   ├── lnn_defaults.yaml
│   ├── training_defaults.yaml
│   └── model_life_defaults.yaml
├── models/           # 模型架构配置
│   ├── life_cnn.yaml
│   ├── life_lstm.yaml
│   └── life_mlp.yaml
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

---

## 📊 分析工具命令

### 训练结果分析

```bash
# 📈 自动分析最新训练结果
python -m analyze_logs

# 🔍 分析指定实验目录
python -m analyze_logs path/to/experiment/dir

# 🎛️ 交互式分析器
python -m analyze_logs --interactive

# 📊 批量分析多个实验
python -m analyze_logs --batch
```

### 历史数据分析

```bash
# 🌐 启动交互式仪表板
python historical_data_analysis/run_dashboard.py

# 📈 历史数据清理和合并
python historical_data_analysis/clean_and_merge_history.py

# 🔬 超参数洞察分析
python historical_data_analysis/hyperparam_insights.py
```

### 可视化工具

```bash
# 📈 所有可视化功能通过交互式分析器访问
python -m analyze_logs --interactive

# 🔬 聚合多种子结果分析
python -m analyze_logs --aggregate-seeds

# 💻 单一实验详细分析
python -m analyze_logs --single
```

---

## 🛠️ 系统管理命令

### 系统状态检查

```bash
# 🔍 完整系统状态检查
python super_launcher.py --status

# 📦 依赖包检查
pip install -r requirements.txt

# 🎮 GPU状态检查
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"

# 💾 磁盘空间检查
python -c "import shutil; print(f'Free space: {shutil.disk_usage(\".\")[2]/1024**3:.1f} GB')"
```

### 日志管理

```bash
# 📁 查找训练日志
python logs_manager.py --action find --task cifar100

# 🗂️ 归档旧日志
python logs_manager.py --action archive --older-than 30

# 🧹 清理过期日志
python logs_manager.py --action cleanup --keep-recent 10

# 📊 生成日志报告
python logs_manager.py --action report
```

### 工具管理

```bash
# 🔧 工具管理器快速启动
python tools_manager.py --workflow quick_start

# 📋 列出可用工具
python tools_manager.py --list-tools

# ✅ 验证工具完整性
python tools_manager.py --validate-tools

# 📊 运行完整分析流程
python tools_manager.py --workflow full_analysis --input path/to/experiment
```

---

## 🔧 故障排除命令

### 常见问题诊断

```bash
# 🩺 训练稳定性诊断
python life_NN/utils/trainer_validation.py --config path/to/config.yaml

# 🔍 配置文件验证
python life_NN/configs/enhanced_config_manager.py --validate path/to/config.yaml

# 📊 网络健康检查
python life_NN/utils/neuron_activity_tracker.py --model-path path/to/model.pth

# 🧠 内存使用分析
python -c "
import torch
import psutil
print(f'GPU Memory: {torch.cuda.memory_allocated()/1024**3:.2f} GB')
print(f'System Memory: {psutil.virtual_memory().percent}%')
"
```

### 性能优化命令

```bash
# ⚡ 训练速度分析
python life_NN/utils/performance_profiler.py --config path/to/config.yaml

# 🔧 自动参数调优
python life_NN/configs/auto_tuner.py --task cifar100 --target-accuracy 0.6

# 📈 批量大小优化
python life_NN/utils/batch_size_finder.py --config path/to/config.yaml
```

### 错误恢复

```bash
# 🔄 从检查点恢复训练
python life_NN/run_unified_experiment.py --config path/to/config.yaml --resume-from path/to/checkpoint.pth

# 🛠️ 修复损坏的配置文件
python life_NN/configs/config_repair.py --input broken_config.yaml --output fixed_config.yaml

# 🧹 清理临时文件
python cleanup_temp_files.py --target-dir experiments/ --dry-run
```

---

## 📚 快速参考

### 最常用命令

```bash
# 🎯 新手快速开始
python super_launcher.py

# 🚀 CIFAR-100训练
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml

# 📊 查看配置选项
python life_NN/configs/enhanced_config_manager.py --list

# 📈 分析训练结果
python -m analyze_logs

# 🔍 系统状态检查
python super_launcher.py --status
```

### 恢复训练策略

通过修改配置文件中的 `resume_policy` 参数：

- **`resume`**: 完全恢复训练状态（模型+优化器+调度器+epoch）
- **`finetune`**: 仅加载模型权重进行微调（重置优化器和epoch）
- **`weights_only`**: 仅加载模型权重（用于迁移学习）
- **`auto`**: 自动检测是否存在检查点并决定恢复策略
- **`disabled`**: 禁用恢复功能，总是从头开始训练

### 输出格式说明

统一化后的训练输出格式：

```bash
# CIFAR-100
epoch=34 val_top1=60.54% train_loss=0.4188 train_acc=85.16%

# 信用卡欺诈检测
epoch=93 val_auc=0.9746 pr_auc=0.6573 f1=0.0447 recall=0.9388

# Penn Treebank
epoch=2 val_loss=6.2064 val_ppl=495.91
```

---

## 🎯 推荐使用流程

### 新手用户

1. **系统检查**: `python super_launcher.py --status`
2. **交互式启动**: `python super_launcher.py`
3. **选择简单任务**: creditcardfraud (30分钟)
4. **观察训练过程**: 关注神经元生命周期统计
5. **分析结果**: `python -m analyze_logs`

### 专业用户

1. **直接启动**: `python super_launcher.py --task cifar100 --strategy enhanced --auto-yes`
2. **监控训练**: 观察层级动态变化和网络进化
3. **性能调优**: 根据结果调整配置参数
4. **对比实验**: 尝试不同策略和配置

### 研究人员

1. **LNN激进模式**: `python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100_aggressive.yaml`
2. **深度平衡**: `python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100_balanced.yaml`
3. **自定义配置**: 修改配置文件测试新想法
4. **详细分析**: 使用完整的分析工具链

---

## 📖 相关文档

- **[README.md](README.md)** - 项目总览和快速开始
- **[NAVIGATION.md](NAVIGATION.md)** - 文档导航指南
- **[File_index.md](File_index.md)** - 完整项目文件索引
- **[生命神经网络技术文档2.0.md](生命神经网络技术文档2.0.md)** - 核心技术原理

---

**🌟 记住：给定任意可训练的网络，引入生命神经网络技术后，网络能够根据训练任务自动进化到最佳状态——高准确率、强泛化性、最小网络体量！**

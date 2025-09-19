# 🚀 生命神经网络命令参考手册

> **版本**: v3.0 - 数据收集与分析集成版  
> **更新日期**: 2025年9月19日  
> **作者**: DengLinWarehouse

## 📋 目录

1. [快速启动命令](#快速启动命令)
2. [训练命令](#训练命令)
3. [数据收集训练命令](#数据收集训练命令)
4. [数据分析命令](#数据分析命令)
5. [配置管理命令](#配置管理命令)
6. [分析工具命令](#分析工具命令)
7. [系统管理命令](#系统管理命令)
8. [故障排除命令](#故障排除命令)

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
# 🎯 统一实验运行器（推荐）- 自动数据收集
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/creditcardfraud.yaml
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/ptb.yaml

# 🔧 覆盖配置文件中的训练模式
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --mode train_from_scratch
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml --mode resume_training

# 📊 增强版训练器（更详细的数据收集）
python life_NN/trainers/enhanced_cifar100_with_data_collection.py
python life_NN/trainers/enhanced_credit_with_data_collection.py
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

## 📊 数据收集训练命令

### 自动数据收集训练（推荐）

```bash
# 🎯 CIFAR-100训练 + 自动数据收集
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml

# 💳 信用卡欺诈检测训练 + 自动数据收集
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/creditcardfraud.yaml

# 📚 PTB语言模型训练 + 自动数据收集
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/ptb.yaml
```

**数据收集内容**：
- ✅ **超参数配置**: 学习率、批大小、LNN参数等
- ✅ **训练动态**: 每个epoch的准确率、损失、梯度等
- ✅ **LNN特有数据**: 神经元存活数、网络深度变化等
- ✅ **性能指标**: 训练时间、内存使用等

### 增强版数据收集训练

```bash
# 🔬 CIFAR-100增强数据收集（更详细的LNN分析数据）
python -c "
from life_NN.trainers.enhanced_cifar100_with_data_collection import train_cifar100_with_data_collection
import yaml
with open('life_NN/configs/tasks/cifar100.yaml', 'r') as f:
    config = yaml.safe_load(f)
result = train_cifar100_with_data_collection(config)
print(f'训练完成: {result}')
"

# 💳 信用卡欺诈检测增强数据收集
python -c "
from life_NN.trainers.enhanced_credit_with_data_collection import train_credit_with_data_collection
import yaml
with open('life_NN/configs/tasks/creditcardfraud.yaml', 'r') as f:
    config = yaml.safe_load(f)
result = train_credit_with_data_collection(config)
print(f'训练完成: {result}')
"
```

### 数据存储位置

```bash
# 📁 训练数据自动保存到
data_analysis/data/
├── cifar100/
│   ├── training_sessions/          # 训练会话数据
│   │   └── session_YYYYMMDD_HHMMSS/
│   │       ├── training_dynamics.json
│   │       ├── lnn_specific_data.json
│   │       └── session_metadata.json
│   └── hyperparameter_configs/     # 超参数配置
├── credit/
└── ptb/
```

---

## 🔍 数据分析命令

### 统一分析接口

```bash
# 📊 生成综合优化报告
python data_analysis/launcher.py --task cifar100 --analysis report
python data_analysis/launcher.py --task credit --analysis report
python data_analysis/launcher.py --task ptb --analysis report

# 🔬 超参数敏感性分析
python data_analysis/launcher.py --task cifar100 --analysis sensitivity
python data_analysis/launcher.py --task credit --analysis sensitivity
python data_analysis/launcher.py --task ptb --analysis sensitivity

# 🧬 LNN神经元生命周期分析
python data_analysis/launcher.py --task cifar100 --analysis lifecycle
python data_analysis/launcher.py --task credit --analysis lifecycle
python data_analysis/launcher.py --task ptb --analysis lifecycle

# 📈 网络演化分析
python data_analysis/launcher.py --task cifar100 --analysis evolution
python data_analysis/launcher.py --task credit --analysis evolution
python data_analysis/launcher.py --task ptb --analysis evolution

# ⚖️ 对比分析（LNN vs 经典网络）
python data_analysis/launcher.py --task cifar100 --analysis comparison
python data_analysis/launcher.py --task credit --analysis comparison
python data_analysis/launcher.py --task ptb --analysis comparison

```

### Python API分析

```python
# 🐍 使用Python API进行分析
from data_analysis.manager import DataAnalysisManager

# 创建分析管理器
analyzer = DataAnalysisManager("cifar100")

# 获取可用的训练会话
sessions = analyzer.get_available_sessions()
print(f"找到 {len(sessions)} 个训练会话")

# 运行超参数敏感性分析
result = analyzer.run_hyperparameter_analysis("sensitivity_analysis")
print(f"敏感性分析结果: {result}")

# 生成优化建议报告
report = analyzer.generate_optimization_report()
print(f"优化报告: {report}")
```

### 分析结果查看

```bash
# 📁 分析结果保存位置
data_analysis/results/
├── cifar100/
│   ├── hyperparameter_optimization/    # 超参数优化分析
│   │   └── sensitivity_analysis/
│   ├── lnn_technology_analysis/        # LNN技术分析
│   │   ├── neuron_lifecycle/
│   │   └── network_evolution/
│   ├── comparative_analysis/           # 对比分析
│   └── reports/                        # 综合报告
├── credit/
└── ptb/

# 🔍 查看最新报告
ls -la data_analysis/results/cifar100/reports/

# 📊 查看特定分析结果
python -c "
import os
import glob
reports = glob.glob('data_analysis/results/*/reports/*.md')
for report in sorted(reports)[-3:]:  # 显示最新3个报告
    print(f'📄 {report}')
"
```

### 快速数据验证

```bash
# ✅ 验证数据收集功能
python test_simple_data_collection.py

# 🔍 查看收集的数据
python -c "
from data_analysis.manager import DataAnalysisManager
analyzer = DataAnalysisManager('cifar100')
sessions = analyzer.get_available_sessions()
print(f'可用训练会话: {sessions}')
if sessions:
    data = analyzer.load_training_data(sessions[0])
    print(f'会话数据键: {list(data.keys())}')
"

# 📊 快速生成分析报告
python data_analysis/launcher.py --task cifar100 --analysis report
```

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

### 新一代统一分析工具（推荐）

```bash
# 🎯 统一分析启动器 - 所有分析功能的入口
python data_analysis/launcher.py --task cifar100 --analysis report
python data_analysis/launcher.py --task credit --analysis sensitivity
python data_analysis/launcher.py --task ptb --analysis lifecycle

# 📊 可用分析类型
# - report: 综合优化报告
# - sensitivity: 超参数敏感性分析
# - lifecycle: LNN神经元生命周期分析
# - evolution: 网络演化分析
# - comparison: 对比分析（LNN vs 经典网络）
```

### 传统分析工具（兼容性保留）

```bash
# 📈 统一数据分析器（新推荐方式）
python data_analysis/unified_analyzer.py --lnn-log path/to/lnn_log.json

# 🔍 对比分析（LNN vs 经典NN）
python data_analysis/unified_analyzer.py --lnn-log lnn_log.json --classic-log classic_log.json

# 🎛️ 交互式分析器
python data_analysis/unified_analyzer.py --interactive

# 📊 批量分析多个实验
python data_analysis/unified_analyzer.py --batch exp1/log.json exp2/log.json
```

### 历史数据分析

```bash
# 🌐 启动交互式仪表板
python historical_data_analysis/run_dashboard.py

# 📈 历史数据清理和合并
python historical_data_analysis/clean_and_merge_history.py

# 🔬 超参数洞察分析
python historical_data_analysis/hyperparam_insights.py

# 🔧 迁移现有分析工具到新架构
python migrate_existing_analysis_tools.py
```

### 可视化工具

```bash
# 📈 新一代可视化（通过统一分析器）
python data_analysis/launcher.py --task cifar100 --analysis report  # 包含所有可视化

# 📊 统一可视化工具
python data_analysis/unified_analyzer.py --interactive

# 🔬 聚合多种子结果分析  
python data_analysis/unified_analyzer.py --batch exp_*/log.json

# 💻 单一实验详细分析
python data_analysis/unified_analyzer.py --lnn-log single_exp/log.json
```

### 数据分析工具管理

```bash
# 📁 查看新架构下的工具
ls data_analysis/tools/

# 🔧 运行工具迁移
python migrate_existing_analysis_tools.py

# ✅ 验证分析系统
python test_unified_analysis_interface.py

# 📊 查看分析结果目录结构
tree data_analysis/results/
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

# 🚀 CIFAR-100训练（自动数据收集）
python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml

# 📊 生成分析报告（新推荐）
python data_analysis/launcher.py --task cifar100 --analysis report

# 📈 统一分析方式（推荐）
python data_analysis/unified_analyzer.py --lnn-log path/to/log.json

# 🔍 系统状态检查
python super_launcher.py --status

# 📋 查看配置选项
python life_NN/configs/enhanced_config_manager.py --list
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

### 新手用户（数据收集版）

1. **系统检查**: `python super_launcher.py --status`
2. **快速训练**: `python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/creditcardfraud.yaml`
3. **观察训练过程**: 关注数据收集器初始化和神经元生命周期统计
4. **生成分析报告**: `python data_analysis/launcher.py --task credit --analysis report`
5. **查看优化建议**: 打开生成的报告文件，了解超参数优化建议

### 专业用户（完整数据分析）

1. **启动训练**: `python life_NN/run_unified_experiment.py --config life_NN/configs/tasks/cifar100.yaml`
2. **监控训练**: 观察数据收集过程和网络进化统计
3. **多维度分析**: 
   - `python data_analysis/launcher.py --task cifar100 --analysis sensitivity`
   - `python data_analysis/launcher.py --task cifar100 --analysis lifecycle`
   - `python data_analysis/launcher.py --task cifar100 --analysis evolution`
4. **性能调优**: 根据分析结果调整配置参数
5. **对比实验**: 使用不同配置重复训练，积累对比数据

### 研究人员（深度技术分析）

1. **增强数据收集**: 使用增强版训练器获取更详细的LNN数据
2. **多任务对比**: 在CIFAR-100、Credit、PTB上进行对比实验
3. **技术深度分析**: 
   - 神经元生命周期模式分析
   - 网络拓扑演化规律研究
   - 超参数敏感性深度挖掘
4. **自定义配置**: 修改配置文件测试新的LNN技术想法
5. **综合报告**: 使用Python API进行自定义分析和报告生成

### 快速验证流程（5分钟）

1. **快速测试**: `python test_simple_data_collection.py`
2. **查看数据**: `python data_analysis/launcher.py --task cifar100 --analysis report`
3. **验证功能**: 确认数据收集和分析管道正常工作

---

## 📖 相关文档

- **[README.md](README.md)** - 项目总览和快速开始
- **[NAVIGATION.md](NAVIGATION.md)** - 文档导航指南
- **[File_index.md](File_index.md)** - 完整项目文件索引
- **[生命神经网络技术文档3.0.md](生命神经网络技术文档3.0.md)** - 最新核心技术原理
- **[数据收集训练快速使用指南.md](数据收集训练快速使用指南.md)** - 数据收集功能详细指南
- **[数据分析系统集成完成报告.md](数据分析系统集成完成报告.md)** - 数据分析系统架构说明
- **[data_analysis/README.md](data_analysis/README.md)** - 数据分析工具使用说明

---

**🌟 记住：给定任意可训练的网络，引入生命神经网络技术后，网络能够根据训练任务自动进化到最佳状态——高准确率、强泛化性、最小网络体量！**

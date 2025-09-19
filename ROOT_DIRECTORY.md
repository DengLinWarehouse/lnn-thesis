# 生命神经网络项目根目录

> **项目状态**: ✅ 已优化，结构清晰  
> **最后整理**: 2025年9月19日  
> **版本**: v4.1 - 根目录优化版

## 📁 目录结构

### 🚀 核心功能目录
- **`life_NN/`** - 生命神经网络核心实现
- **`classic_NN/`** - 经典神经网络基线对比
- **`common/`** - 通用组件和工具
- **`data_analysis/`** - 数据分析系统（v4.0）
- **`management/`** - 统一管理系统（新）

### 📊 分析和工具
- **`analyze_logs/`** - 训练日志分析工具
- **`historical_data_analysis/`** - 历史数据分析
- **`accuracy_analysis_reports/`** - 准确率敏感性分析报告

### 📚 文档和指南  
- **`docs/`** - 完整文档系统
  - `technical_docs/` - 技术文档
  - `topic_guides/` - 主题指南  
  - `user_guides/` - 用户指南
- **`examples/`** - 使用示例代码
- **`reference_materials/`** - 参考资料

### 🔧 管理和配置
- **`config/`** - 主配置文件
- **`tests/`** - 测试代码
- **`logs/`** - 系统日志
- **`scripts/`** - 实用脚本

### 📦 其他目录
- **`deprecated/`** - 弃用的管理器（待清理）
- **`archived/`** - 归档文件

## 🚀 快速开始

### 启动训练
```bash
# 使用统一管理器（推荐）
python unified_manager.py --start-training cifar100:balanced

# 使用超级启动器  
python super_launcher.py --task cifar100 --strategy balanced
```

### 运行分析
```bash
# 数据分析
python data_analysis/launcher.py --task cifar100 --analysis report

# 日志分析
python -m analyze_logs
```

### 查看状态
```bash
python unified_manager.py --status
```

## 📖 主要文档

| 文档 | 位置 | 说明 |
|------|------|------|
| **项目导航** | `NAVIGATION.md` | 快速导航指南 |
| **文件索引** | `File_index.md` | 完整文件索引 |
| **命令参考** | `COMMAND_REFERENCE.md` | 统一命令手册 |
| **技术文档** | `docs/technical_docs/` | 技术规范和对比 |
| **用户指南** | `docs/user_guides/` | 使用说明 |

## 🎯 项目特色

- **🧬 生命神经网络技术**: 首创的神经元生死机制
- **📊 数据分析系统v4.0**: "工具+数据"分离架构
- **🎛️ 统一管理系统**: 单一入口点管理
- **📈 多维度评估**: 四维度神经元重要性评估
- **🔄 持续优化**: 项目结构不断优化改进

## 📞 支持

如需帮助，请查看：
- `docs/user_guides/新手使用指南.md`
- `NAVIGATION.md`
- 或使用 `python unified_manager.py --help`

# 分析工具迁移文档

## 迁移概述

本文档记录了从旧的分析工具架构到新的统一数据分析框架的迁移过程。

迁移时间: 2025-09-19 11:21:30

## 迁移的工具

### 1. analyze_logs 工具
- **主分析器**: `analyze_logs/main_analyzer.py` → `data_analysis/tools/log_analysis/main_analyzer.py`
- **交互式分析器**: `analyze_logs/interactive_analyzer.py` → `data_analysis/tools/log_analysis/interactive_analyzer.py`
- **可视化工具**: `analyze_logs/visualization/` → `data_analysis/tools/visualization/analyze_logs_legacy/`
- **统计分析工具**: `analyze_logs/analysis/` → `data_analysis/tools/statistical_analysis/analyze_logs_legacy/`
- **存储管理**: `analyze_logs/storage/` → `data_analysis/tools/log_analysis/storage/`

### 2. historical_data_analysis 工具
- **数据清理工具**: `historical_data_analysis/clean_and_merge_history.py` → `data_analysis/tools/historical_analysis/data_cleaner.py`
- **超参数洞察**: `historical_data_analysis/hyperparam_insights.py` → `data_analysis/tools/hyperparameter_optimization/insights_analyzer.py`
- **交互式仪表板**: `historical_data_analysis/interactive_dashboard.py` → `data_analysis/tools/visualization/interactive_dashboard.py`
- **仪表板启动器**: `historical_data_analysis/run_dashboard.py` → `data_analysis/tools/visualization/dashboard_launcher.py`

## 新的使用方式

### 统一启动器
```bash
# 运行敏感性分析
python data_analysis/launcher.py --task cifar100 --analysis sensitivity

# 运行生命周期分析
python data_analysis/launcher.py --task cifar100 --analysis lifecycle

# 生成优化报告
python data_analysis/launcher.py --task cifar100 --analysis report
```

### Python API
```python
from data_analysis.manager import DataAnalysisManager

# 创建分析管理器
analyzer = DataAnalysisManager("cifar100")

# 运行各种分析
analyzer.run_hyperparameter_analysis("sensitivity_analysis")
analyzer.run_lnn_technology_analysis("neuron_lifecycle")
analyzer.generate_optimization_report()
```

### 向后兼容接口
```python
from data_analysis.compat import analyze_logs, generate_dashboard

# 使用旧的函数名
analyze_logs(task="cifar100")
generate_dashboard(task="cifar100")
```

## 迁移后的优势

1. **统一管理**: 所有分析工具通过统一接口管理
2. **标准化输出**: 所有结果按标准格式保存到指定位置
3. **更好的组织**: 工具按功能分类，便于维护和扩展
4. **向后兼容**: 现有代码可以继续使用，无需大幅修改
5. **数据驱动**: 基于统一的数据收集和存储格式

## 注意事项

1. **路径变更**: 所有分析工具的位置都发生了变化
2. **依赖关系**: 部分工具可能需要更新导入路径
3. **配置文件**: 新框架使用统一的配置管理
4. **数据格式**: 建议使用新的数据收集器收集的标准格式数据

## 故障排除

### 问题1: 导入错误
**解决**: 使用新的导入路径或使用向后兼容接口

### 问题2: 数据格式不兼容
**解决**: 使用数据转换工具或重新收集数据

### 问题3: 配置文件错误
**解决**: 参考新的配置文件格式或使用默认配置

## 联系支持

如果在迁移过程中遇到问题，请查看：
- `data_analysis/README.md` - 新框架使用指南
- `data_analysis/compat.py` - 向后兼容接口
- `data_analysis/launcher.py` - 统一启动器

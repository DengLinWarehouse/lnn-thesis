# 数据分析系统

## 目录结构
- `tools/` - 所有分析工具
- `data/` - 训练采集的数据（按任务分类）
- `results/` - 分析结果（按分析目的组织）

## 使用方法
```python
from data_analysis.manager import DataAnalysisManager
analyzer = DataAnalysisManager("cifar100")
analyzer.run_hyperparameter_analysis("sensitivity_analysis")
```

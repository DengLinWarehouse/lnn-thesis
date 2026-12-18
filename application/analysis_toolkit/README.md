# Analysis Toolkit

用于论文的数据集清理、实验挖掘和高质量图表/表格生成的脚本集合。

## 目录内容

- `dataset_tools.py`：统计数据集、导出 CSV、绘制图5-1 风格分布图。
- `experiment_tools.py`：读取 `analysis_output/full_analysis.json`，生成表5-2、图5-4 等基础对比。
- `analyze_experiments.py`：完整实验 CLI（list/report/compare/full），从 `src/tools` 迁移而来。
- `compare_pruning_vs_lightweight.py`：LifeResNet vs MobileNetV3 对比试验报告。
- `advanced_reports.py`：扩展分析（策略汇总、训练曲线、混淆矩阵、超参散点）。
- `run_all_analysis.py`：一键串行执行常见分析（可选训练曲线/混淆矩阵）。

## 常用命令

```bash
# 激活环境后
cd .

# 数据集分析
python analysis_toolkit/dataset_tools.py summary --data-root data/input_data --out analysis_output/dataset_counts.csv
python analysis_toolkit/dataset_tools.py plot --data-root data/input_data --out analysis_output/fig5_1_dataset_distribution.png

# 实验基础报告
python analysis_toolkit/experiment_tools.py --analysis-file analysis_output/full_analysis.json comparison --out analysis_output/table5_2.csv
python analysis_toolkit/experiment_tools.py --analysis-file analysis_output/full_analysis.json sparsity-plot --out analysis_output/fig5_4_sparsity_vs_accuracy.png
python analysis_toolkit/analyze_experiments.py full -o analysis_output
python analysis_toolkit/compare_pruning_vs_lightweight.py --report-only

# 扩展分析
python analysis_toolkit/advanced_reports.py family-summary --out analysis_output/family_summary.csv
python analysis_toolkit/advanced_reports.py training-curves --exp-dirs <exp_dir1> <exp_dir2> --out analysis_output/training_curves.png
python analysis_toolkit/advanced_reports.py confusion --exp-dir <exp_dir> --out analysis_output/confusion_matrix.png
python analysis_toolkit/advanced_reports.py hyper-scatter --family connection --x-param connection_prune_ratio --trendline --out analysis_output/hyper_scatter_conn.png

# 一键执行全部（若不显式给出目录，会自动挑选有 training_history/final_detail 的最优实验）
python analysis_toolkit/run_all_analysis.py --data-root data/input_data --analysis-file analysis_output/full_analysis.json --output-dir analysis_output
python analysis_toolkit/run_all_analysis.py --disable-auto-curve --disable-auto-confusion  # 如需手动指定再加 --curve-exp-dirs/--confusion-exp-dirs
```

所有脚本均支持 `--help` 查看完整参数说明。默认输出 UTF-8 CSV/PNG，方便直接纳入论文。***

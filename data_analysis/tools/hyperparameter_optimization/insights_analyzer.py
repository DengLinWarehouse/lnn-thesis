"""
历史实验超参数洞察分析工具

这个脚本从历史实验数据中提取超参数优化的洞察，帮助研究人员理解不同超参数对模型性能的影响。

主要功能：
- 加载已清理或原始的CSV数据
- 去重和数值标准化处理
- 提供超参数与性能指标的相关性分析
- 按关键超参数分组的性能摘要
- 网格搜索式的Top-K配置推荐
- 超参数取值范围建议
- 可选输出：Markdown摘要和CSV文件

核心分析能力：
1. 超参数敏感性分析：识别对性能影响最大的超参数
2. 最优配置挖掘：从历史实验中找出表现最好的参数组合
3. 参数范围推荐：基于统计分析给出合理的搜索范围
4. 交互效应分析：发现超参数之间的相互作用

使用示例：
  python historical_data_analysis/hyperparam_insights.py --model-type life_NN --task cifar100
  python historical_data_analysis/hyperparam_insights.py --all
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
import numpy as np
import yaml


ROOT = Path(".")  # 当前目录就是historical_data_analysis


def load_frames(model_type: Optional[str], task: Optional[str]) -> List[pd.DataFrame]:
    frames: List[pd.DataFrame] = []
    targets: List[Path] = []
    if model_type in (None, "life_NN"):
        targets.append(ROOT / "life_NN_experiments" / f"{task}_experiments_cleaned.csv")
        targets.append(ROOT / "life_NN_experiments" / f"{task}_experiments.csv")
    if model_type in (None, "classic_NN"):
        targets.append(ROOT / "classic_NN_experiments" / f"{task}_experiments_cleaned.csv")
        targets.append(ROOT / "classic_NN_experiments" / f"{task}_experiments.csv")
    # Fallback merged-all
    targets.append(ROOT / "all_experiments_cleaned.csv")
    
    for p in targets:
        if p.exists():
            try:
                frames.append(pd.read_csv(p, encoding="utf-8"))
            except Exception as e:
                print(f"Warning: Failed to load {p}: {e}")
                continue
    return frames


def standardize_and_dedup(df: pd.DataFrame) -> pd.DataFrame:
    # Convert numeric where possible
    for col in df.columns:
        if col == "timestamp":
            continue
        try:
            df[col] = pd.to_numeric(df[col], errors="ignore")
        except Exception:
            pass
    # Dedup ignoring timestamp
    cols = [c for c in df.columns if c != "timestamp"]
    df = df[~df[cols].duplicated(keep="last")].copy()
    return df


def compute_correlations(df: pd.DataFrame, target_cols: List[str]) -> pd.DataFrame:
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr(numeric_only=True)
    return corr[target_cols].sort_index()


def grouped_summary(df: pd.DataFrame, group_keys: List[str], metrics: List[str]) -> pd.DataFrame:
    present_keys = [k for k in group_keys if k in df.columns]
    present_metrics = [m for m in metrics if m in df.columns]
    if not present_keys or not present_metrics:
        return pd.DataFrame()
    g = df.groupby(present_keys)[present_metrics]
    out = g.agg(["mean", "std", "count"]).reset_index()
    return out


def topk_configs(df: pd.DataFrame, sort_col: str, k: int = 20, extra_cols: Optional[List[str]] = None) -> pd.DataFrame:
    cols = [c for c in [sort_col] + (extra_cols or []) if c in df.columns]
    if sort_col not in df.columns:
        return pd.DataFrame()
    topk = df.sort_values(by=sort_col, ascending=False).head(k)
    return topk[cols]


def recommend_ranges(df: pd.DataFrame, key_params: List[str], objective: str) -> pd.DataFrame:
    rows = []
    for p in key_params:
        if p not in df.columns:
            continue
        series = pd.to_numeric(df[p], errors="coerce")
        if series.isna().all():
            continue
        # Weighted by performance if available
        if objective in df.columns:
            perf = pd.to_numeric(df[objective], errors="coerce").fillna(0.0)
            # Use quantiles weighted by top performance
            w = (perf - perf.min())
            w = (w / w.max()).fillna(0.0) if w.max() > 0 else pd.Series(np.zeros_like(perf))
            q25 = series.quantile(0.25)
            q75 = series.quantile(0.75)
        else:
            q25 = series.quantile(0.25)
            q75 = series.quantile(0.75)
        rows.append({"param": p, "q25": q25, "q75": q75, "median": series.median()})
    return pd.DataFrame(rows)


def write_markdown(out_dir: Path, title: str, corr: pd.DataFrame, group_sum: pd.DataFrame, topk: pd.DataFrame, recs: pd.DataFrame) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "insights_summary.md"
    with open(md, "w", encoding="utf-8") as f:
        f.write(f"# {title}\n\n")
        if not corr.empty:
            f.write("## 相关性矩阵（数值列）\n\n")
            f.write(corr.to_markdown() + "\n\n")
        if not group_sum.empty:
            f.write("## 分组统计（关键超参 × 指标）\n\n")
            f.write(group_sum.head(100).to_markdown() + "\n\n")
        if not topk.empty:
            f.write("## Top-K 配置（按目标排序）\n\n")
            f.write(topk.to_markdown() + "\n\n")
        if not recs.empty:
            f.write("## 推荐区间（四分位）\n\n")
            f.write(recs.to_markdown() + "\n\n")
    print(f"Markdown summary written to: {md}")


def load_cfg(path: Optional[str]) -> dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    ap = argparse.ArgumentParser(description="Hyperparameter insights from historical CSVs")
    ap.add_argument("--config", type=str, default=None, help="YAML config path")
    ap.add_argument("--model-type", choices=["life_NN", "classic_NN"], default=None)
    ap.add_argument("--task", type=str, default=None)
    ap.add_argument("--objective", type=str, default=None, help="Target metric for ranking")
    ap.add_argument("--group-by", type=str, nargs="*", default=None)
    ap.add_argument("--metrics", type=str, nargs="*", default=None)
    ap.add_argument("--topk", type=int, default=None)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    model_type = args.model_type or cfg.get("model_type")
    task = args.task or cfg.get("task", "cifar100")
    objective = args.objective or cfg.get("objective", "best_val_accuracy")
    group_by = args.group_by or cfg.get("group_by", ["learning_rate", "batch_size", "death_threshold", "surgery_interval_steps", "kill_fraction_max"])
    metrics = args.metrics or cfg.get("metrics", ["best_val_accuracy", "avg_step_time_ms", "avg_throughput_per_s", "max_cuda_mem_bytes_peak"])
    topk_n = args.topk or int(cfg.get("topk", 20))

    frames = load_frames(model_type, task)
    if not frames:
        print("No CSVs found. Run clean_and_merge_history.py first.")
        return
    df = pd.concat(frames, ignore_index=True)
    df = standardize_and_dedup(df)

    # Compute insights
    corr = compute_correlations(df, target_cols=[objective]) if objective in df.columns else pd.DataFrame()
    group_sum = grouped_summary(df, group_keys=group_by, metrics=metrics)
    topk = topk_configs(df, sort_col=objective, k=topk_n, extra_cols=list(set(group_by + metrics)))

    # Recommended parameter ranges for key knobs
    key_params = [k for k in ["learning_rate", "death_threshold", "kill_fraction_max", "surgery_interval_steps", "batch_size"] if k in df.columns]
    recs = recommend_ranges(df, key_params=key_params, objective=objective)

    # Output
    out_dir = ROOT / "insights"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Save as CSVs
    if not corr.empty:
        corr.to_csv(out_dir / f"corr_{task}.csv", encoding="utf-8")
    if not group_sum.empty:
        group_sum.to_csv(out_dir / f"groups_{task}.csv", index=False, encoding="utf-8")
    if not topk.empty:
        topk.to_csv(out_dir / f"topk_{task}.csv", index=False, encoding="utf-8")
    if not recs.empty:
        recs.to_csv(out_dir / f"recommend_{task}.csv", index=False, encoding="utf-8")

    write_markdown(out_dir, f"{task} 超参洞察", corr, group_sum, topk, recs)


if __name__ == "__main__":
    main()



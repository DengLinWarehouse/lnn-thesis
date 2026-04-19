"""Run the full suite of analysis/visualization scripts with one command."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

from dataset_tools import count_images, plot_distribution, save_counts_csv
from experiment_tools import (
    best_per_strategy,
    export_comparison,
    export_collapsed,
    load_records,
    plot_accuracy_distribution,
    plot_sparsity,
    plot_time_accuracy_tradeoff,
)
from advanced_reports import (
    confusion_report,
    family_summary,
    hyper_scatter,
    training_curves,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_ROOT = PROJECT_ROOT / "服务器训练实验数据"
SEARCH_ROOTS = [SERVER_ROOT]
if SERVER_ROOT.exists():
    for sub in SERVER_ROOT.iterdir():
        if sub.is_dir():
            SEARCH_ROOTS.append(sub)

EXP_DIR_CACHE: Dict[str, Optional[Path]] = {}

DEFAULT_HYPER_PARAMS = {
    "connection": "connection_prune_ratio",
    "neuron": "target_filter_ratio",
    "unified": "target_filter_ratio",
}


def parse_family_param_overrides(pairs: List[str]) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    for item in pairs or []:
        if "=" not in item:
            continue
        family, param = item.split("=", 1)
        mapping[family.strip()] = param.strip()
    return mapping


def run_all(
    data_root: Path,
    analysis_file: Path,
    output_dir: Path,
    curve_dirs: List[Path],
    confusion_dirs: List[Path],
    hyper_families: List[str],
    hyper_param_overrides: Dict[str, str],
    auto_curve: bool,
    auto_confusion: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    # Dataset summary / figure
    stats = count_images(data_root)
    save_counts_csv(stats, output_dir / "dataset_counts.csv")
    plot_distribution(stats, output_dir / "fig5_1_dataset_distribution.png")

    # Experiment comparisons
    df = load_records(analysis_file)
    export_comparison(best_per_strategy(df), output_dir / "table5_2.csv")
    plot_sparsity(df, output_dir / "fig5_4_sparsity_vs_accuracy.png")
    plot_accuracy_distribution(df, output_dir / "fig5_6_accuracy_distribution.png")
    plot_time_accuracy_tradeoff(df, output_dir / "fig5_7_time_vs_accuracy.png")
    export_collapsed(df, output_dir / "collapsed_runs.csv")

    # Family-level analytics
    family_summary(analysis_file, output_dir / "family_summary.csv")

    for family in hyper_families:
        param = hyper_param_overrides.get(family, DEFAULT_HYPER_PARAMS.get(family))
        if not param:
            continue
        out = output_dir / f"hyper_{family}_{param.replace('.', '_')}.png"
        hyper_scatter(analysis_file, family, param, out, trendline=True)

    # Optional training curves
    selected_curve_dirs = list(curve_dirs)
    if not selected_curve_dirs and auto_curve:
        selected_curve_dirs = select_experiments_with_artifacts(df, requirement="history")
    if selected_curve_dirs:
        training_curves(selected_curve_dirs, output_dir / "training_curves.png")

    # Optional confusion matrices
    selected_confusion_dirs = list(confusion_dirs)
    if not selected_confusion_dirs and auto_confusion:
        selected_confusion_dirs = select_experiments_with_artifacts(df, requirement="detail")
    for exp_dir in selected_confusion_dirs:
        safe_name = exp_dir.name.replace(" ", "_")
        confusion_report(exp_dir, output_dir / f"confusion_{safe_name}.png")

    print("[run_all_analysis] Completed all tasks.")


def select_experiments_with_artifacts(df, requirement: str) -> List[Path]:
    """Pick the best experiment per family with available artifacts."""
    selected: List[Path] = []
    for family in df["family"].dropna().unique():
        fam_df = df[df["family"] == family].sort_values("final_acc", ascending=False)
        for _, row in fam_df.iterrows():
            exp_dir = resolve_experiment_dir(row.get("path"))
            if not exp_dir:
                continue
            if requirement == "history" and not (exp_dir / "training_history.json").exists():
                continue
            if requirement == "detail" and not (exp_dir / "final_detail.json").exists():
                continue
            selected.append(exp_dir)
            break
    return selected


def resolve_experiment_dir(raw_path: Optional[str]) -> Optional[Path]:
    if not raw_path:
        return None
    normalized = Path(raw_path.replace("/", Path.sep))
    if normalized.exists():
        return normalized
    if not normalized.is_absolute():
        candidate = (PROJECT_ROOT / normalized).resolve()
        if candidate.exists():
            return candidate
    # try by experiment folder name
    exp_name = normalized.name
    if not exp_name:
        return None
    if exp_name in EXP_DIR_CACHE:
        return EXP_DIR_CACHE[exp_name]
    for root in SEARCH_ROOTS:
        if not root.exists():
            continue
        hits = list(root.rglob(exp_name))
        if hits:
            EXP_DIR_CACHE[exp_name] = hits[0]
            return hits[0]
    EXP_DIR_CACHE[exp_name] = None
    return None


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run all dataset/experiment analysis scripts.")
    parser.add_argument("--data-root", type=Path, default=Path("data/input_data"))
    parser.add_argument("--analysis-file", type=Path, default=Path("analysis_output/full_analysis.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("analysis_output"))
    parser.add_argument(
        "--curve-exp-dirs",
        nargs="*",
        default=[],
        help="Experiment directories with training_history.json for曲线对比",
    )
    parser.add_argument(
        "--confusion-exp-dirs",
        nargs="*",
        default=[],
        help="Experiment directories带 final_detail.json，用于生成混淆矩阵",
    )
    parser.add_argument(
        "--hyper-families",
        nargs="*",
        default=list(DEFAULT_HYPER_PARAMS.keys()),
        choices=list(DEFAULT_HYPER_PARAMS.keys()),
        help="要绘制超参散点的策略家族",
    )
    parser.add_argument(
        "--hyper-param",
        nargs="*",
        default=[],
        help="覆盖默认散点参数，格式 family=param (例如 connection=learning_rate)",
    )
    parser.add_argument("--disable-auto-curve", action="store_true", help="不自动选择训练曲线实验")
    parser.add_argument("--disable-auto-confusion", action="store_true", help="不自动选择混淆矩阵实验")
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()
    hyper_overrides = parse_family_param_overrides(args.hyper_param)
    curve_dirs = [Path(p).expanduser().resolve() for p in args.curve_exp_dirs]
    confusion_dirs = [Path(p).expanduser().resolve() for p in args.confusion_exp_dirs]
    run_all(
        data_root=args.data_root,
        analysis_file=args.analysis_file,
        output_dir=args.output_dir,
        curve_dirs=curve_dirs,
        confusion_dirs=confusion_dirs,
        hyper_families=args.hyper_families,
        hyper_param_overrides=hyper_overrides,
        auto_curve=not args.disable_auto_curve,
        auto_confusion=not args.disable_auto_confusion,
    )


if __name__ == "__main__":
    main()

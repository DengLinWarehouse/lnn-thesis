"""
Clean and merge historical experiment CSVs.

Features:
- Scan historical_data_analysis/ tree, load per-task CSVs for life_NN/classic_NN
- Drop duplicates ignoring the 'timestamp' column (keep latest occurrence)
- Best-effort numeric standardization for common numeric columns
- Write cleaned CSVs next to originals and merged summaries per model/all

Usage examples:
  python historical_data_analysis/clean_and_merge_history.py
  python historical_data_analysis/clean_and_merge_history.py --model-type life_NN --task cifar100
  python historical_data_analysis/clean_and_merge_history.py --outdir historical_data_analysis/cleaned
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd
import yaml


DEFAULT_ROOT = Path("historical_data_analysis")
MODEL_DIRS = {
    "life_NN": DEFAULT_ROOT / "life_NN_experiments",
    "classic_NN": DEFAULT_ROOT / "classic_NN_experiments",
}


def find_csvs(model_type: Optional[str], task: Optional[str]) -> List[Path]:
    targets: List[Path] = []
    model_types = [model_type] if model_type else list(MODEL_DIRS.keys())
    for mt in model_types:
        base = MODEL_DIRS.get(mt)
        if not base or not base.exists():
            continue
        if task:
            p = base / f"{task}_experiments.csv"
            if p.exists():
                targets.append(p)
        else:
            targets.extend(sorted(base.glob("*_experiments.csv")))
    return targets


STRING_COLUMNS_HINT = {
    "experiment_name",
    "model_type",
    "task",
    "log_path",
    "optimizer",
    "scheduler",
    "backbone",
    "head_type",
    "model_layers",
    "dataset_name",
}


def standardize_numeric(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if col in STRING_COLUMNS_HINT:
            continue
        if col == "timestamp":
            continue
        # Attempt numeric conversion where applicable
        try:
            converted = pd.to_numeric(out[col], errors="ignore")
            out[col] = converted
        except Exception:
            # Keep original on failure
            pass
    return out


def drop_duplicates_ignore_timestamp(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    cols = [c for c in df.columns if c != "timestamp"]
    if not cols:
        return df, 0
    # Keep last occurrence to preserve the most recent record
    before = len(df)
    dedup = df[~df[cols].duplicated(keep="last")].copy()
    removed = before - len(dedup)
    return dedup, removed


def clean_one(csv_path: Path, outdir: Optional[Path] = None) -> Path:
    df = pd.read_csv(csv_path, encoding="utf-8")
    df = standardize_numeric(df)
    df_clean, removed = drop_duplicates_ignore_timestamp(df)
    target_dir = outdir if outdir else csv_path.parent
    target_dir.mkdir(parents=True, exist_ok=True)
    out_path = target_dir / (csv_path.stem + "_cleaned.csv")
    df_clean.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Cleaned {csv_path.name}: {removed} duplicates removed → {out_path.name}")
    return out_path


def merge_by_model(model_type: str, cleaned_files: List[Path], outdir: Optional[Path] = None) -> Optional[Path]:
    if not cleaned_files:
        return None
    frames = []
    for p in cleaned_files:
        try:
            frames.append(pd.read_csv(p, encoding="utf-8"))
        except Exception:
            continue
    if not frames:
        return None
    merged = pd.concat(frames, ignore_index=True)
    merged = standardize_numeric(merged)
    merged, _ = drop_duplicates_ignore_timestamp(merged)
    if outdir is None:
        outdir = p.parent  # last file's parent
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / f"{model_type}_experiments_all_cleaned.csv"
    merged.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Merged {model_type}: {len(merged)} rows → {out_path}")
    return out_path


def merge_global(all_cleaned: List[Path], outdir: Optional[Path] = None) -> Optional[Path]:
    frames = []
    for p in all_cleaned:
        try:
            frames.append(pd.read_csv(p, encoding="utf-8"))
        except Exception:
            continue
    if not frames:
        return None
    merged = pd.concat(frames, ignore_index=True)
    merged = standardize_numeric(merged)
    merged, _ = drop_duplicates_ignore_timestamp(merged)
    outdir = outdir or DEFAULT_ROOT
    outdir.mkdir(parents=True, exist_ok=True)
    out_path = outdir / "all_experiments_cleaned.csv"
    merged.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Merged ALL: {len(merged)} rows → {out_path}")
    return out_path


def load_cfg(path: Optional[str]) -> dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean and merge historical experiment CSVs")
    ap.add_argument("--config", type=str, default=None, help="YAML config path")
    ap.add_argument("--model-type", choices=["life_NN", "classic_NN"], default=None)
    ap.add_argument("--task", type=str, default=None, help="Filter by task, e.g., cifar100/ptb/creditcardfraud")
    ap.add_argument("--outdir", type=str, default=None, help="Optional output directory for cleaned files")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    model_type = args.model_type or cfg.get("model_type")
    task = args.task or cfg.get("task")
    outdir = Path(args.outdir or cfg.get("outdir", "")).resolve() if (args.outdir or cfg.get("outdir")) else None

    csvs = find_csvs(model_type, task)
    if not csvs:
        print("No CSVs found to process.")
        return

    cleaned_by_model = {"life_NN": [], "classic_NN": []}
    for p in csvs:
        cleaned = clean_one(p, outdir=outdir)
        mt = "life_NN" if "life_NN_experiments" in str(p) else "classic_NN"
        cleaned_by_model[mt].append(cleaned)

    merged_outputs: List[Path] = []
    for mt, files in cleaned_by_model.items():
        out = merge_by_model(mt, files, outdir=outdir or (MODEL_DIRS[mt]))
        if out is not None:
            merged_outputs.append(out)

    merge_global(merged_outputs, outdir=outdir or DEFAULT_ROOT)


if __name__ == "__main__":
    main()



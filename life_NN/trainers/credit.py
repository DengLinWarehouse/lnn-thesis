"""
信用卡欺诈检测（表格数据）在生命神经网络（LNN）上的训练器实现。

功能与特点：
- 使用 `TabMLPBackbone` + LNN 头 `LifeMLP`（最后一层静态保护）。
- 从 CSV 读取数据，支持自动特征选择与标准化，分层划分 train/val/test。
- 按配置支持混合精度、Cosine 调度、类权重、效率与性能指标（AUC/PR-AUC/F1/Recall/Precision）。
"""
from __future__ import annotations

from typing import Dict, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from pathlib import Path

from life_NN.models.backbones import TabMLPBackbone
from life_NN.models.life_layers import LifeSequential, LifeLinear
from common.metrics import binary_cls_metrics, binary_roc_auc, binary_pr_auc
from common.config import get_device



class LifeMLP(nn.Module):
    """简化版 LNN 头：按层宽列表堆叠 LifeLinear 与 ReLU，最后一层静态。"""
    def __init__(self, layers: List[int], last_layer_static: bool = True) -> None:
        super().__init__()
        modules: List[nn.Module] = []
        for i in range(len(layers) - 1):
            in_f, out_f = int(layers[i]), int(layers[i + 1])
            is_last = (i == len(layers) - 2)
            modules.append(LifeLinear(in_f, out_f, kill_fraction_max=(0.0 if (last_layer_static and is_last) else 0.1)))
            if not is_last:
                modules.append(nn.ReLU())
        self.net = LifeSequential(modules)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(in_features: int, cfg: Dict) -> nn.Module:
    """构建 TabMLP 主干 + LNN 头，头部层级从配置读取（默认 [128, 64, 1]）。"""
    backbone = TabMLPBackbone(in_features)
    head_layers = [int(x) for x in cfg.get("model", {}).get("head", {}).get("layers", [128, 64, 1])]
    # 保证首层宽度与主干输出一致
    if head_layers[0] != backbone.net[-2].out_features:  # type: ignore
        head_layers[0] = backbone.net[-2].out_features  # type: ignore
    head = LifeMLP(head_layers, last_layer_static=True)
    return nn.Sequential(backbone, head)


def _load_credit_dataset(cfg: Dict) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader, torch.utils.data.DataLoader, int]:
    """
    从 CSV 加载信用卡欺诈检测数据，执行：
    - 特征选择（auto/all/列表），
    - 标准化（均值0方差1），
    - 分层划分 train/val/test，
    返回 dataloader 与特征维度。
    """
    path = Path(cfg["dataset"]["path"]) / "creditcardfraud.csv"
    df = pd.read_csv(path)
    target_col = cfg["dataset"].get("target", "Class")
    features_cfg = cfg["dataset"].get("features", "auto")
    y = df[target_col].astype(int).values

    if features_cfg == "all":
        feature_cols = [c for c in df.columns if c != target_col]
    elif features_cfg == "auto":
        feature_cols = [c for c in df.columns if c != target_col and np.issubdtype(df[c].dtype, np.number)]
    else:
        feature_cols = list(features_cfg)

    X = df[feature_cols].astype(float).values
    # 标准化
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True) + 1e-6
    X = (X - mean) / std

    # 分层划分
    rng = np.random.default_rng(int(cfg.get("current_seed", cfg.get("seed_list", [0])[0])))
    n = len(X)
    idx = np.arange(n)
    # 先 train/(val+test)
    train_ratio = float(cfg["dataset"].get("split", {}).get("train", 0.8))
    val_ratio = float(cfg["dataset"].get("split", {}).get("val", 0.1))
    test_ratio = float(cfg["dataset"].get("split", {}).get("test", 0.1))
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    # 分层：按 y 分别打乱后取比例
    def stratified_split(indices: np.ndarray, labels: np.ndarray, ratios: Tuple[float, float, float]):
        train_idx: List[int] = []
        val_idx: List[int] = []
        test_idx: List[int] = []
        for c in [0, 1]:
            c_idx = indices[labels[indices] == c]
            rng.shuffle(c_idx)
            n_c = len(c_idx)
            n_train = int(round(n_c * ratios[0]))
            n_val = int(round(n_c * ratios[1]))
            train_idx.extend(c_idx[:n_train])
            val_idx.extend(c_idx[n_train:n_train + n_val])
            test_idx.extend(c_idx[n_train + n_val:])
        return np.array(train_idx), np.array(val_idx), np.array(test_idx)

    train_idx, val_idx, test_idx = stratified_split(idx, y, (train_ratio, val_ratio, test_ratio))

    def to_loader(sel_idx: np.ndarray, shuffle: bool) -> torch.utils.data.DataLoader:
        x_t = torch.from_numpy(X[sel_idx]).float()
        y_t = torch.from_numpy(y[sel_idx]).float()
        ds = torch.utils.data.TensorDataset(x_t, y_t)
        return torch.utils.data.DataLoader(ds, batch_size=int(cfg["train"]["batch_size"]), shuffle=shuffle, num_workers=int(cfg["train"].get("num_workers", 0)), pin_memory=True)

    dl_train = to_loader(train_idx, shuffle=True)
    dl_val = to_loader(val_idx, shuffle=False)
    dl_test = to_loader(test_idx, shuffle=False)
    return dl_train, dl_val, dl_test, int(X.shape[1])


def train(cfg: Dict, feature_dim: int | None = None) -> None:
    device = get_device()
    
    # 设置日志目录并备份现有日志（如果是从头训练）
    log_dir = Path(cfg["output_dir"]) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    training_mode = cfg.get("training_mode", "resume_training")
    if training_mode == "train_from_scratch":
        print("=== TRAINING FROM SCRATCH MODE ===")
        if log_dir.exists():
            log_files = []
            for pattern in ["*.json", "*.csv", "*.log", "*.txt"]:
                for file_path in log_dir.glob(pattern):
                    if not file_path.name.startswith("backup"):
                        log_files.append(file_path)
            if log_files:
                import shutil
                backup_dir = log_dir / f"backup_{int(torch.randn(1).item() * 1000000)}"
                backup_dir.mkdir(exist_ok=True)
                for log_file in log_files:
                    shutil.move(str(log_file), str(backup_dir / log_file.name))
                print(f"Existing logs backed up to: {backup_dir}")
    
    # 数据加载（若外部未传 feature_dim，则自动从 CSV 推断）
    dl_train, dl_val, dl_test, inferred_dim = _load_credit_dataset(cfg)
    feature_dim = int(feature_dim or inferred_dim)

    model = build_model(feature_dim, cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg["train"]["optimizer"]["lr"]), weight_decay=float(cfg["train"]["optimizer"].get("weight_decay", 0.0)))
    from torch.amp import GradScaler, autocast
    amp_enabled = bool(cfg["train"].get("amp", True)) and (device.type == "cuda")
    scaler = GradScaler(device.type, enabled=amp_enabled)

    class_weighting = bool(cfg["train"].get("class_weighting", True))
    if class_weighting:
        # 计算类别权重：n_samples / (n_classes * bincount)
        labels = torch.cat([y for _, y in dl_train]).long()
        bincount = torch.bincount(labels, minlength=2).float()
        weights = (labels.numel() / (2.0 * bincount)).to(device)
    else:
        weights = torch.tensor([1.0, 1.0], device=device)

    def evaluate(dloader: torch.utils.data.DataLoader) -> Dict:
        model.eval()
        all_logits: List[torch.Tensor] = []
        all_targets: List[torch.Tensor] = []
        with torch.no_grad():
            for xb, yb in dloader:
                xb = xb.to(device)
                yb = yb.to(device)
                logits = model(xb)
                all_logits.append(logits.view(-1))
                all_targets.append(yb.view(-1))
        logits_cat = torch.cat(all_logits)
        targets_cat = torch.cat(all_targets)
        m = binary_cls_metrics(logits_cat, targets_cat)
        m["auc"] = binary_roc_auc(logits_cat, targets_cat)
        m["pr_auc"] = binary_pr_auc(logits_cat, targets_cat)
        return m

    best_auc = 0.0
    for epoch in range(int(cfg["train"]["epochs"])):
        model.train()
        for xb, yb in dl_train:
            xb = xb.to(device)
            yb = yb.to(device)
            with autocast(device.type, enabled=scaler.is_enabled()):
                logits = model(xb).view(-1)
                # 带权 BCE
                w = torch.where(yb > 0.5, weights[1], weights[0])
                loss = F.binary_cross_entropy_with_logits(logits, yb, weight=w)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)

        metrics_val = evaluate(dl_val)
        print(f"epoch={epoch+1} val_auc={metrics_val['auc']:.4f} pr_auc={metrics_val['pr_auc']:.4f} f1={metrics_val['f1']:.4f} recall={metrics_val['recall']:.4f}")
        if metrics_val["auc"] > best_auc:
            best_auc = metrics_val["auc"]
            print(f"New best AUC: {best_auc:.4f}")

    # 最终在测试集评估
    metrics_test = evaluate(dl_test)
    print(f"TEST auc={metrics_test['auc']:.4f} pr_auc={metrics_test['pr_auc']:.4f} f1={metrics_test['f1']:.4f} recall={metrics_test['recall']:.4f} precision={metrics_test['precision']:.4f}")



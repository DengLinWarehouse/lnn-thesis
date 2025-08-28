"""
Task-agnostic metric helpers with a minimal API surface.

Each function accepts raw predictions and targets as PyTorch tensors.
They intentionally avoid framework-heavy dependencies to keep this module
small and embeddable in various runners.
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
import numpy as np


@torch.no_grad()
def classification_topk(logits: torch.Tensor, targets: torch.Tensor, ks=(1,)) -> Dict[int, float]:
    """Compute top-k accuracy for multiclass classification.

    Args:
        logits: Float tensor of shape [batch, num_classes].
        targets: Long tensor of shape [batch].
        ks: Iterable of k values.

    Returns:
        Mapping from k to accuracy percentage.
    """
    max_k = max(ks)
    _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
    pred = pred.t()  # [max_k, batch]
    correct = pred.eq(targets.view(1, -1))
    res: Dict[int, float] = {}
    for k in ks:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        res[int(k)] = (correct_k / logits.size(0)).item() * 100.0
    return res


@torch.no_grad()
def binary_cls_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    """Binary classification metrics (precision/recall/f1) with threshold on sigmoid.

    Args:
        logits: Float tensor of shape [batch, 1].
        targets: Float or long tensor of shape [batch].
        threshold: Decision threshold on probability.

    Returns:
        Dict with precision, recall, f1.
    """
    probs = torch.sigmoid(logits.flatten())
    preds = (probs >= threshold).long()
    t = targets.long().flatten()
    tp = ((preds == 1) & (t == 1)).sum().item()
    fp = ((preds == 1) & (t == 0)).sum().item()
    fn = ((preds == 0) & (t == 1)).sum().item()
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (tp + fn + 1e-12)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return {"precision": precision, "recall": recall, "f1": f1}


@torch.no_grad()
def perplexity(loss: torch.Tensor) -> float:
    """Compute perplexity from average cross-entropy loss."""
    return float(torch.exp(loss.detach()).item())


@torch.no_grad()
def binary_roc_auc(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    计算二分类 ROC-AUC（无依赖 sklearn）。

    算法：按概率从大到小排序，计算累计 TPR/FPR 曲线，然后用梯形法进行积分。
    """
    probs = torch.sigmoid(logits.flatten()).detach().cpu().numpy()
    t = targets.long().flatten().detach().cpu().numpy()
    # 正负样本数
    pos = np.sum(t == 1)
    neg = np.sum(t == 0)
    if pos == 0 or neg == 0:
        return float("nan")
    # 排序
    order = np.argsort(-probs)
    t_sorted = t[order]
    # 累计 TP/FP
    tp = np.cumsum(t_sorted == 1)
    fp = np.cumsum(t_sorted == 0)
    tpr = tp / (pos + 1e-12)
    fpr = fp / (neg + 1e-12)
    # 在 (0,0) 与 (1,1) 端点补点，提升数值稳定性
    fpr = np.concatenate(([0.0], fpr, [1.0]))
    tpr = np.concatenate(([0.0], tpr, [1.0]))
    # 梯形积分
    auc = np.trapz(tpr, fpr)
    return float(auc)


@torch.no_grad()
def binary_pr_auc(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    计算二分类 PR-AUC（无依赖 sklearn）。

    注意：PR 曲线按召回率积分，使用分段常数插值的梯形法。
    """
    probs = torch.sigmoid(logits.flatten()).detach().cpu().numpy()
    t = targets.long().flatten().detach().cpu().numpy()
    pos = np.sum(t == 1)
    neg = np.sum(t == 0)
    if pos == 0:
        return float("nan")
    order = np.argsort(-probs)
    t_sorted = t[order]
    tp = np.cumsum(t_sorted == 1)
    fp = np.cumsum(t_sorted == 0)
    precision = tp / (tp + fp + 1e-12)
    recall = tp / (pos + 1e-12)
    # 补点：recall=0 时 precision=1；recall=1 时 precision=pos/(pos+neg)
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([1.0], precision, [pos / (pos + neg + 1e-12)]))
    auc = np.trapz(precision, recall)
    return float(auc)



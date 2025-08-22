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



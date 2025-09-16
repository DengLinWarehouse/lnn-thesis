"""
指标计算工具模块

提供各种评估指标的计算功能，替代原common.metrics模块。
"""

import torch
import torch.nn.functional as F
from typing import Tuple
import numpy as np


def classification_topk(outputs: torch.Tensor, targets: torch.Tensor, k: int = 1) -> float:
    """
    计算Top-K分类准确率
    
    Args:
        outputs: 模型输出 [batch_size, num_classes]
        targets: 真实标签 [batch_size]
        k: Top-K的K值
        
    Returns:
        float: Top-K准确率
    """
    with torch.no_grad():
        batch_size = targets.size(0)
        _, pred = outputs.topk(k, 1, True, True)
        pred = pred.t()
        correct = pred.eq(targets.view(1, -1).expand_as(pred))
        correct_k = correct[:k].reshape(-1).float().sum(0, keepdim=True)
        return correct_k.mul_(100.0 / batch_size).item()


def binary_cls_metrics(outputs: torch.Tensor, targets: torch.Tensor) -> Tuple[float, float, float]:
    """
    计算二分类指标：精度、召回率、F1分数
    
    Args:
        outputs: 模型输出 [batch_size, 2] 或 [batch_size]
        targets: 真实标签 [batch_size]
        
    Returns:
        Tuple[float, float, float]: (precision, recall, f1_score)
    """
    with torch.no_grad():
        if outputs.dim() == 2:
            # 如果是2维输出，取第二列（正类概率）
            probs = F.softmax(outputs, dim=1)[:, 1]
        else:
            # 如果是1维输出，直接使用
            probs = torch.sigmoid(outputs)
        
        preds = (probs > 0.5).float()
        targets = targets.float()
        
        tp = (preds * targets).sum().item()
        fp = (preds * (1 - targets)).sum().item()
        fn = ((1 - preds) * targets).sum().item()
        
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        
        return precision, recall, f1_score


def perplexity(loss) -> float:
    """
    计算困惑度（用于语言模型）
    
    Args:
        loss: 交叉熵损失 (可以是tensor或标量)
        
    Returns:
        float: 困惑度
    """
    # 如果是tensor，转换为CPU并获取标量值
    if hasattr(loss, 'cpu'):
        loss = loss.cpu().item()
    elif hasattr(loss, 'item'):
        loss = loss.item()
    return np.exp(loss)


def binary_roc_auc(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    """
    计算二分类ROC-AUC (使用PyTorch实现)
    
    Args:
        outputs: 模型输出
        targets: 真实标签
        
    Returns:
        float: ROC-AUC分数
    """
    with torch.no_grad():
        if outputs.dim() == 2:
            probs = F.softmax(outputs, dim=1)[:, 1]
        else:
            probs = torch.sigmoid(outputs)
        
        # 检查是否只有一个类别
        if targets.unique().numel() <= 1:
            return 0.5
            
        # 简化的AUC计算：使用排序方法
        # 将正负样本分开
        pos_probs = probs[targets == 1]
        neg_probs = probs[targets == 0]
        
        if len(pos_probs) == 0 or len(neg_probs) == 0:
            return 0.5
            
        # 计算正样本概率大于负样本概率的比例
        pos_expanded = pos_probs.unsqueeze(1)  # [n_pos, 1]
        neg_expanded = neg_probs.unsqueeze(0)  # [1, n_neg]
        
        # 计算正样本概率大于负样本概率的次数
        greater = (pos_expanded > neg_expanded).float().sum()
        equal = (pos_expanded == neg_expanded).float().sum() * 0.5
        
        total_pairs = len(pos_probs) * len(neg_probs)
        auc = (greater + equal) / total_pairs
        
        return auc.item()


def binary_pr_auc(outputs: torch.Tensor, targets: torch.Tensor) -> float:
    """
    计算二分类PR-AUC (使用PyTorch实现)
    
    Args:
        outputs: 模型输出
        targets: 真实标签
        
    Returns:
        float: PR-AUC分数
    """
    with torch.no_grad():
        if outputs.dim() == 2:
            probs = F.softmax(outputs, dim=1)[:, 1]
        else:
            probs = torch.sigmoid(outputs)
        
        # 检查是否只有一个类别
        if targets.unique().numel() <= 1:
            return targets.float().mean().item()
            
        # 按概率降序排序
        sorted_indices = torch.argsort(probs, descending=True)
        sorted_targets = targets[sorted_indices].float()
        
        # 计算累积的precision和recall
        tp_cumsum = torch.cumsum(sorted_targets, dim=0)
        total_positives = sorted_targets.sum()
        
        if total_positives == 0:
            return 0.0
            
        # Precision = TP / (TP + FP) = TP / (当前位置 + 1)
        positions = torch.arange(1, len(sorted_targets) + 1, device=sorted_targets.device, dtype=torch.float)
        precisions = tp_cumsum / positions
        
        # Recall = TP / total_positives
        recalls = tp_cumsum / total_positives
        
        # 使用梯形法则计算AUC
        # 在recall变化的点计算precision
        recall_changes = torch.diff(recalls, prepend=torch.tensor([0.0], device=recalls.device))
        pr_auc = torch.sum(precisions * recall_changes)
        
        return pr_auc.item()

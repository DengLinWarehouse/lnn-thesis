"""
任务无关的指标计算工具，提供简洁的API接口

每个函数都接受原始的预测结果和目标值作为PyTorch张量。
故意避免依赖笨重的框架，保持模块轻量化，可在各种运行器中嵌入使用。

主要功能：
- 分类任务的top-k准确率计算
- 二分类任务的精度、召回率、F1分数
- 语言模型的困惑度计算
- ROC-AUC和PR-AUC计算（不依赖sklearn）
"""
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn.functional as F
import numpy as np


@torch.no_grad()  # 禁用梯度计算，提高推理性能
def classification_topk(logits: torch.Tensor, targets: torch.Tensor, ks=(1,)) -> Dict[int, float]:
    """
    计算多分类任务的top-k准确率
    
    top-k准确率是指正确答案在模型预测的前k个最可能类别中的比例。
    例如，top-1准确率就是传统的准确率，top-5准确率是正确答案在前5个预测中的比例。
    
    参数:
        logits: 模型输出的原始分数，形状为[batch_size, num_classes]
        targets: 真实标签，形状为[batch_size]
        ks: 要计算的k值列表，默认为(1,)
    
    返回:
        从 k 到 准确率百分比的映射字典
    """
    # 找到最大的k值
    max_k = max(ks)
    # 获取每个样本的top-k预测类别索引
    _, pred = logits.topk(max_k, dim=1, largest=True, sorted=True)
    # 转置为[max_k, batch_size]方便后续处理
    pred = pred.t()
    # 检查预测是否与真实标签匹配
    correct = pred.eq(targets.view(1, -1))
    # 结果字典
    res: Dict[int, float] = {}
    # 对每个k值计算准确率
    for k in ks:
        # 计算前k个预测中正确的数量
        correct_k = correct[:k].reshape(-1).float().sum(0)
        # 转换为百分比
        res[int(k)] = (correct_k / logits.size(0)).item() * 100.0
    return res


@torch.no_grad()  # 禁用梯度计算
def binary_cls_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> Dict[str, float]:
    """
    二分类任务的指标计算（精度/召回率/F1分数）
    
    在sigmoid激活后使用阈值进行二分类决策。
    - 精度：预测为正例中真正例的比例
    - 召回率：所有真正例中被正确预测的比例
    - F1分数：精度和召回率的调和平均
    
    参数:
        logits: 模型输出的原始分数，形状为[batch_size, 1]
        targets: 真实标签，形状为[batch_size]
        threshold: 概率阈值，默认0.5
    
    返回:
        包含精度、召回率、F1分数的字典
    """
    # 将logits通过sigmoid转换为概率
    probs = torch.sigmoid(logits.flatten())
    # 根据阈值进行二分类决策
    preds = (probs >= threshold).long()
    # 将目标值转换为长整型并展平
    t = targets.long().flatten()
    # 计算混淆矩阵的各个值
    tp = ((preds == 1) & (t == 1)).sum().item()  # 真正例：预测为正，实际也为正
    fp = ((preds == 1) & (t == 0)).sum().item()  # 假正例：预测为正，实际为负
    fn = ((preds == 0) & (t == 1)).sum().item()  # 假负例：预测为负，实际为正
    # 计算精度：TP / (TP + FP)
    precision = tp / (tp + fp + 1e-12)  # 加小常数防止除零
    # 计算召回率：TP / (TP + FN)
    recall = tp / (tp + fn + 1e-12)
    # 计算F1分数：2 * 精度 * 召回率 / (精度 + 召回率)
    f1 = 2 * precision * recall / (precision + recall + 1e-12)
    return {"precision": precision, "recall": recall, "f1": f1}


@torch.no_grad()  # 禁用梯度计算
def perplexity(loss: torch.Tensor) -> float:
    """
    从平均交叉熵损失计算困惑度
    
    困惑度是评估语言模型的常用指标，表示模型对下一个词的不确定性。
    困惑度越低，说明模型越好。计算公式：perplexity = exp(loss)
    
    参数:
        loss: 平均交叉熵损失值
    
    返回:
        困惑度值
    """
    # 计算e的loss次幂，即困惑度
    return float(torch.exp(loss.detach()).item())


@torch.no_grad()  # 禁用梯度计算
def binary_roc_auc(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    计算二分类 ROC-AUC（不依赖 sklearn库）

    ROC-AUC是接收者操作特征曲线下的面积，衡量二分类器的性能。
    算法步骤：
    1. 按预测概率从大到小排序
    2. 计算累计的真正例率(TPR)和假正例率(FPR)
    3. 使用梯形法计算ROC曲线下面积
    
    参数:
        logits: 模型输出的原始分数
        targets: 真实标签
    
    返回:
        ROC-AUC值，范围[0, 1]，越接近1越好
    """
    # 将logits转换为概率并移到CPU
    probs = torch.sigmoid(logits.flatten()).detach().cpu().numpy()
    t = targets.long().flatten().detach().cpu().numpy()
    # 计算正负样本数量
    pos = np.sum(t == 1)  # 正样本数量
    neg = np.sum(t == 0)  # 负样本数量
    # 如果只有一类样本，无法计算AUC
    if pos == 0 or neg == 0:
        return float("nan")
    # 按概率从大到小排序
    order = np.argsort(-probs)
    t_sorted = t[order]
    # 计算累计的真正例和假正例数量
    tp = np.cumsum(t_sorted == 1)  # 累计真正例
    fp = np.cumsum(t_sorted == 0)  # 累计假正例
    # 计算真正例率和假正例率
    tpr = tp / (pos + 1e-12)  # TPR = TP / (TP + FN)
    fpr = fp / (neg + 1e-12)  # FPR = FP / (FP + TN)
    # 在起点(0,0)和终点(1,1)添加边界点，提升数值稳定性
    fpr = np.concatenate(([0.0], fpr, [1.0]))
    tpr = np.concatenate(([0.0], tpr, [1.0]))
    # 使用梯形法计算ROC曲线下面积
    auc = np.trapz(tpr, fpr)
    return float(auc)


@torch.no_grad()  # 禁用梯度计算
def binary_pr_auc(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """
    计算二分类 PR-AUC（不依赖 sklearn库）

    PR-AUC是精度-召回率曲线下的面积，特别适用于不平衡数据集。
    注意：PR曲线按召回率进行积分，使用分段常数插值的梯形法。
    
    参数:
        logits: 模型输出的原始分数
        targets: 真实标签
    
    返回:
        PR-AUC值，范围[0, 1]，越接近1越好
    """
    # 将logits转换为概率并移到CPU
    probs = torch.sigmoid(logits.flatten()).detach().cpu().numpy()
    t = targets.long().flatten().detach().cpu().numpy()
    # 计算正负样本数量
    pos = np.sum(t == 1)  # 正样本数量
    neg = np.sum(t == 0)  # 负样本数量
    # 如果没有正样本，无法计算PR-AUC
    if pos == 0:
        return float("nan")
    # 按概率从大到小排序
    order = np.argsort(-probs)
    t_sorted = t[order]
    # 计算累计的真正例和假正例数量
    tp = np.cumsum(t_sorted == 1)  # 累计真正例
    fp = np.cumsum(t_sorted == 0)  # 累计假正例
    # 计算精度和召回率
    precision = tp / (tp + fp + 1e-12)  # 精度 = TP / (TP + FP)
    recall = tp / (pos + 1e-12)        # 召回率 = TP / (TP + FN)
    # 添加边界点：召回率=0时精度=1；召回率=1时精度=正样本比例
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([1.0], precision, [pos / (pos + neg + 1e-12)]))
    # 使用梯形法计算PR曲线下面积
    auc = np.trapz(precision, recall)
    return float(auc)



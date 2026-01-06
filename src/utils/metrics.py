# -*- coding: utf-8 -*-
"""评估指标"""

import numpy as np
from typing import Dict, List
from collections import Counter


def compute_metrics(y_true: List[int], y_pred: List[int], num_classes: int = 3) -> Dict:
    """
    计算分类指标
    
    返回: accuracy, precision, recall, f1 (per class and macro)
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    
    # Accuracy
    accuracy = (y_true == y_pred).mean()
    
    # Per-class metrics
    precision = []
    recall = []
    f1 = []
    
    for c in range(num_classes):
        tp = ((y_pred == c) & (y_true == c)).sum()
        fp = ((y_pred == c) & (y_true != c)).sum()
        fn = ((y_pred != c) & (y_true == c)).sum()
        
        p = tp / (tp + fp) if (tp + fp) > 0 else 0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0
        f = 2 * p * r / (p + r) if (p + r) > 0 else 0
        
        precision.append(p)
        recall.append(r)
        f1.append(f)
    
    # Confusion matrix
    cm = np.zeros((num_classes, num_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'macro_precision': np.mean(precision),
        'macro_recall': np.mean(recall),
        'macro_f1': np.mean(f1),
        'confusion_matrix': cm
    }


# -*- coding: utf-8 -*-
"""
特征分析器

分析数据特征的统计特性和分布情况。

作者：DengLinWarehouse
版本：v1.0 - 特征分析模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader


class FeatureAnalyzer:
    """特征分析器"""
    
    def __init__(self):
        """初始化特征分析器"""
        self.feature_stats = {}
        self.analysis_cache = {}
    
    def analyze_feature_distribution(self, data: torch.Tensor) -> Dict[str, Any]:
        """
        分析特征分布
        
        参数:
            data: 输入数据张量
            
        返回:
            特征分布分析结果
        """
        # 将数据展平为 [batch_size, feature_dim]
        if data.dim() > 2:
            data_flat = data.view(data.size(0), -1)
        else:
            data_flat = data
        
        stats = {
            'mean': torch.mean(data_flat, dim=0),
            'std': torch.std(data_flat, dim=0),
            'min': torch.min(data_flat, dim=0)[0],
            'max': torch.max(data_flat, dim=0)[0],
            'median': torch.median(data_flat, dim=0)[0]
        }
        
        # 计算特征相关性
        if data_flat.size(1) > 1:
            correlation_matrix = torch.corrcoef(data_flat.T)
            stats['correlation_matrix'] = correlation_matrix
            stats['max_correlation'] = torch.max(torch.abs(correlation_matrix - torch.eye(correlation_matrix.size(0))))
        
        # 计算稀疏性
        sparsity = (data_flat == 0).float().mean(dim=0)
        stats['sparsity'] = sparsity
        stats['avg_sparsity'] = torch.mean(sparsity)
        
        return stats
    
    def detect_feature_importance(self, data: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        检测特征重要性
        
        参数:
            data: 输入数据
            targets: 目标标签
            
        返回:
            特征重要性分数
        """
        # 简单的基于方差的特征重要性
        if data.dim() > 2:
            data_flat = data.view(data.size(0), -1)
        else:
            data_flat = data
        
        # 计算每个特征的方差
        feature_vars = torch.var(data_flat, dim=0)
        
        # 归一化重要性分数
        importance_scores = feature_vars / (torch.sum(feature_vars) + 1e-8)
        
        return importance_scores
    
    def analyze_data_quality(self, data: torch.Tensor) -> Dict[str, float]:
        """
        分析数据质量
        
        参数:
            data: 输入数据
            
        返回:
            数据质量指标
        """
        if data.dim() > 2:
            data_flat = data.view(data.size(0), -1)
        else:
            data_flat = data
        
        quality_metrics = {}
        
        # 缺失值比例（假设NaN为缺失值）
        missing_ratio = torch.isnan(data_flat).float().mean().item()
        quality_metrics['missing_ratio'] = missing_ratio
        
        # 异常值比例（基于3-sigma规则）
        mean_vals = torch.mean(data_flat, dim=0)
        std_vals = torch.std(data_flat, dim=0)
        outlier_mask = torch.abs(data_flat - mean_vals) > 3 * std_vals
        outlier_ratio = outlier_mask.float().mean().item()
        quality_metrics['outlier_ratio'] = outlier_ratio
        
        # 数据范围一致性
        ranges = torch.max(data_flat, dim=0)[0] - torch.min(data_flat, dim=0)[0]
        range_consistency = 1.0 - torch.std(ranges) / (torch.mean(ranges) + 1e-8)
        quality_metrics['range_consistency'] = range_consistency.item()
        
        return quality_metrics

# -*- coding: utf-8 -*-
"""
数据集分析器

分析整个数据集的特性和统计信息。

作者：DengLinWarehouse
版本：v1.0 - 数据集分析模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader


class DatasetProfiler:
    """数据集分析器"""
    
    def __init__(self):
        """初始化数据集分析器"""
        self.dataset_stats = {}
        self.profiling_cache = {}
    
    def profile_dataset(self, dataloader: DataLoader, max_batches: int = 100) -> Dict[str, Any]:
        """
        分析数据集概况
        
        参数:
            dataloader: 数据加载器
            max_batches: 最大分析批次数
            
        返回:
            数据集分析结果
        """
        print(f"🔍 开始分析数据集概况...")
        
        total_samples = 0
        batch_sizes = []
        input_shapes = []
        target_info = {}
        
        for i, (inputs, targets) in enumerate(dataloader):
            if i >= max_batches:
                break
                
            batch_size = inputs.size(0)
            batch_sizes.append(batch_size)
            total_samples += batch_size
            
            # 记录输入形状
            if i == 0:
                input_shapes.append(list(inputs.shape[1:]))  # 排除batch维度
            
            # 分析目标信息
            if i == 0:
                target_info['shape'] = list(targets.shape[1:]) if targets.dim() > 1 else []
                target_info['dtype'] = str(targets.dtype)
                
                if targets.dtype in [torch.long, torch.int]:
                    # 分类任务
                    unique_classes = torch.unique(targets)
                    target_info['num_classes'] = len(unique_classes)
                    target_info['class_range'] = [int(unique_classes.min()), int(unique_classes.max())]
                else:
                    # 回归任务
                    target_info['value_range'] = [float(targets.min()), float(targets.max())]
        
        profile = {
            'total_samples_analyzed': total_samples,
            'avg_batch_size': np.mean(batch_sizes),
            'input_shape': input_shapes[0] if input_shapes else None,
            'target_info': target_info,
            'estimated_dataset_size': len(dataloader.dataset) if hasattr(dataloader, 'dataset') else 'unknown'
        }
        
        print(f"📊 数据集分析完成:")
        print(f"   分析样本数: {total_samples}")
        print(f"   输入形状: {profile['input_shape']}")
        print(f"   目标信息: {target_info}")
        
        return profile
    
    def estimate_memory_requirements(self, dataloader: DataLoader, model_params: int = 1000000) -> Dict[str, float]:
        """
        估计内存需求
        
        参数:
            dataloader: 数据加载器
            model_params: 模型参数数量估计
            
        返回:
            内存需求估计（MB）
        """
        # 获取一个批次来估计
        sample_batch = next(iter(dataloader))
        inputs, targets = sample_batch
        
        # 计算单个样本的内存占用（字节）
        input_memory_per_sample = inputs[0].numel() * 4  # 假设float32
        target_memory_per_sample = targets[0].numel() * 4 if targets.dim() > 0 else 4
        
        batch_size = inputs.size(0)
        
        memory_estimates = {
            'input_batch_mb': (input_memory_per_sample * batch_size) / (1024 * 1024),
            'target_batch_mb': (target_memory_per_sample * batch_size) / (1024 * 1024),
            'model_params_mb': (model_params * 4) / (1024 * 1024),  # 参数内存
            'gradients_mb': (model_params * 4) / (1024 * 1024),     # 梯度内存
            'optimizer_state_mb': (model_params * 8) / (1024 * 1024)  # 优化器状态（Adam需要2倍参数内存）
        }
        
        # 总内存估计
        total_memory = sum(memory_estimates.values())
        memory_estimates['total_estimated_mb'] = total_memory
        memory_estimates['total_estimated_gb'] = total_memory / 1024
        
        return memory_estimates
    
    def analyze_class_distribution(self, dataloader: DataLoader, max_samples: int = 10000) -> Dict[str, Any]:
        """
        分析类别分布（适用于分类任务）
        
        参数:
            dataloader: 数据加载器
            max_samples: 最大分析样本数
            
        返回:
            类别分布分析结果
        """
        all_targets = []
        samples_collected = 0
        
        for inputs, targets in dataloader:
            all_targets.append(targets)
            samples_collected += targets.size(0)
            
            if samples_collected >= max_samples:
                break
        
        all_targets = torch.cat(all_targets, dim=0)[:max_samples]
        
        if all_targets.dtype in [torch.long, torch.int]:
            # 分类任务
            unique_classes, counts = torch.unique(all_targets, return_counts=True)
            class_distribution = {
                'num_classes': len(unique_classes),
                'class_counts': counts.tolist(),
                'class_labels': unique_classes.tolist(),
                'class_proportions': (counts.float() / len(all_targets)).tolist()
            }
            
            # 计算类别不平衡度
            proportions = counts.float() / len(all_targets)
            entropy = -torch.sum(proportions * torch.log(proportions + 1e-8))
            max_entropy = torch.log(torch.tensor(len(unique_classes), dtype=torch.float))
            balance_score = entropy / max_entropy if max_entropy > 0 else 1.0
            
            class_distribution['balance_score'] = balance_score.item()
            class_distribution['imbalance_ratio'] = (counts.max().float() / counts.min().float()).item()
            
            return class_distribution
        else:
            # 回归任务
            return {
                'task_type': 'regression',
                'value_range': [float(all_targets.min()), float(all_targets.max())],
                'mean': float(all_targets.mean()),
                'std': float(all_targets.std())
            }

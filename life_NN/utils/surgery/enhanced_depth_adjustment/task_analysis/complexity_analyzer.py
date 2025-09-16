# -*- coding: utf-8 -*-
"""
任务复杂度分析器

分析训练任务的复杂度，为自适应初始化提供依据。

作者：DengLinWarehouse
版本：v1.0 - 复杂度分析模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
import math


class TaskComplexityAnalyzer:
    """任务复杂度分析器"""
    
    def __init__(self):
        """初始化复杂度分析器"""
        self.complexity_metrics = {}
        self.analysis_results = {}
    
    def analyze_task_complexity(self, 
                               train_loader: DataLoader,
                               task_type: str = "classification",
                               sample_size: int = 1000) -> Dict[str, float]:
        """
        分析任务复杂度
        
        参数:
            train_loader: 训练数据加载器
            task_type: 任务类型 ("classification", "regression", "sequence")
            sample_size: 分析样本数量
        
        返回:
            复杂度分析结果字典
        """
        print(f"🔍 开始分析任务复杂度 (任务类型: {task_type})")
        
        # 收集样本数据
        samples_x, samples_y = self._collect_samples(train_loader, sample_size)
        
        # 1. 数据复杂度分析
        data_complexity = self._analyze_data_complexity(samples_x)
        
        # 2. 标签复杂度分析
        label_complexity = self._analyze_label_complexity(samples_y, task_type)
        
        # 3. 学习复杂度分析
        learning_complexity = self._analyze_learning_complexity(samples_x, samples_y, task_type)
        
        # 4. 收敛复杂度估计
        convergence_complexity = self._estimate_convergence_complexity(samples_x, samples_y, task_type)
        
        # 综合复杂度评估
        complexity_scores = {
            'data_complexity': data_complexity,
            'label_complexity': label_complexity,
            'learning_complexity': learning_complexity,
            'convergence_complexity': convergence_complexity
        }
        
        # 计算综合复杂度
        weights = {'data_complexity': 0.3, 'label_complexity': 0.2, 
                  'learning_complexity': 0.3, 'convergence_complexity': 0.2}
        
        overall_complexity = sum(complexity_scores[key] * weights[key] 
                               for key in weights.keys())
        complexity_scores['overall_complexity'] = overall_complexity
        
        # 复杂度等级分类
        if overall_complexity < 0.3:
            complexity_level = "简单"
        elif overall_complexity < 0.7:
            complexity_level = "中等"
        else:
            complexity_level = "复杂"
        
        complexity_scores['complexity_level'] = complexity_level
        
        print(f"📊 任务复杂度分析完成:")
        print(f"   数据复杂度: {data_complexity:.3f}")
        print(f"   标签复杂度: {label_complexity:.3f}")
        print(f"   学习复杂度: {learning_complexity:.3f}")
        print(f"   收敛复杂度: {convergence_complexity:.3f}")
        print(f"   综合复杂度: {overall_complexity:.3f} ({complexity_level})")
        
        self.complexity_metrics = complexity_scores
        return complexity_scores
    
    def _collect_samples(self, train_loader: DataLoader, sample_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """收集分析样本"""
        samples_x = []
        samples_y = []
        collected = 0
        
        for batch_x, batch_y in train_loader:
            batch_size = batch_x.size(0)
            samples_x.append(batch_x)
            samples_y.append(batch_y)
            collected += batch_size
            
            if collected >= sample_size:
                break
        
        samples_x = torch.cat(samples_x, dim=0)[:sample_size]
        samples_y = torch.cat(samples_y, dim=0)[:sample_size]
        
        return samples_x, samples_y
    
    def _analyze_data_complexity(self, samples_x: torch.Tensor) -> float:
        """分析数据复杂度"""
        # 1. 维度复杂度
        input_dim = samples_x.numel() // samples_x.size(0)  # 每个样本的总维度
        dim_complexity = min(math.log10(input_dim) / 6.0, 1.0)  # 归一化到[0,1]
        
        # 2. 数据分布复杂度
        samples_flat = samples_x.view(samples_x.size(0), -1)
        
        # 计算每个特征的方差
        feature_vars = torch.var(samples_flat, dim=0)
        var_complexity = torch.mean(feature_vars).item()
        var_complexity = min(var_complexity / 2.0, 1.0)  # 归一化
        
        # 3. 数据稀疏性
        zero_ratio = (samples_flat == 0).float().mean().item()
        sparsity_complexity = 1.0 - zero_ratio  # 稀疏性越低，复杂度越高
        
        # 4. 数据范围复杂度
        data_range = (torch.max(samples_flat) - torch.min(samples_flat)).item()
        range_complexity = min(data_range / 10.0, 1.0)  # 归一化
        
        # 综合数据复杂度
        data_complexity = (dim_complexity * 0.4 + var_complexity * 0.3 + 
                          sparsity_complexity * 0.2 + range_complexity * 0.1)
        
        return float(data_complexity)
    
    def _analyze_label_complexity(self, samples_y: torch.Tensor, task_type: str) -> float:
        """分析标签复杂度"""
        if task_type == "classification":
            # 分类任务：类别数量和分布
            unique_labels = torch.unique(samples_y)
            num_classes = len(unique_labels)
            
            # 类别数量复杂度
            class_complexity = min(math.log10(num_classes) / 3.0, 1.0)  # 归一化到[0,1]
            
            # 类别分布不平衡度
            label_counts = torch.bincount(samples_y.long())
            label_probs = label_counts.float() / len(samples_y)
            entropy = -torch.sum(label_probs * torch.log(label_probs + 1e-8))
            max_entropy = math.log(num_classes)
            balance_complexity = entropy / max_entropy if max_entropy > 0 else 0.0
            
            label_complexity = (class_complexity * 0.6 + balance_complexity * 0.4)
            
        elif task_type == "regression":
            # 回归任务：目标值的分布和范围
            target_var = torch.var(samples_y).item()
            var_complexity = min(target_var / 10.0, 1.0)
            
            target_range = (torch.max(samples_y) - torch.min(samples_y)).item()
            range_complexity = min(target_range / 100.0, 1.0)
            
            label_complexity = (var_complexity * 0.6 + range_complexity * 0.4)
            
        else:  # sequence或其他任务
            # 序列长度和复杂度
            if samples_y.dim() > 1:
                seq_length = samples_y.size(1)
                length_complexity = min(seq_length / 1000.0, 1.0)
                
                # 序列变化复杂度
                if samples_y.dtype in [torch.long, torch.int]:
                    unique_tokens = len(torch.unique(samples_y))
                    vocab_complexity = min(math.log10(unique_tokens) / 4.0, 1.0)
                else:
                    vocab_complexity = 0.5
                
                label_complexity = (length_complexity * 0.5 + vocab_complexity * 0.5)
            else:
                label_complexity = 0.3  # 默认中等复杂度
        
        return float(label_complexity)
    
    def _analyze_learning_complexity(self, samples_x: torch.Tensor, 
                                   samples_y: torch.Tensor, task_type: str) -> float:
        """分析学习复杂度（基于简单模型的表现）"""
        try:
            # 使用简单的线性模型评估学习难度
            samples_flat = samples_x.view(samples_x.size(0), -1)
            input_dim = samples_flat.size(1)
            
            if task_type == "classification":
                num_classes = len(torch.unique(samples_y))
                simple_model = nn.Linear(input_dim, num_classes)
                criterion = nn.CrossEntropyLoss()
                target = samples_y.long()
            else:  # regression
                simple_model = nn.Linear(input_dim, 1)
                criterion = nn.MSELoss()
                target = samples_y.float().unsqueeze(1) if samples_y.dim() == 1 else samples_y.float()
            
            # 简单训练几步
            optimizer = torch.optim.SGD(simple_model.parameters(), lr=0.01)
            initial_loss = None
            final_loss = None
            
            for step in range(10):  # 只训练10步
                optimizer.zero_grad()
                outputs = simple_model(samples_flat.float())
                loss = criterion(outputs, target)
                
                if step == 0:
                    initial_loss = loss.item()
                if step == 9:
                    final_loss = loss.item()
                
                loss.backward()
                optimizer.step()
            
            # 根据损失下降情况评估学习复杂度
            if initial_loss is not None and final_loss is not None and initial_loss > 0:
                improvement_ratio = (initial_loss - final_loss) / initial_loss
                learning_complexity = max(0.0, 1.0 - improvement_ratio * 2.0)  # 改善越小，复杂度越高
            else:
                learning_complexity = 0.5  # 默认中等复杂度
            
        except Exception as e:
            print(f"⚠️ 学习复杂度分析出错: {e}")
            learning_complexity = 0.5  # 默认中等复杂度
        
        return float(learning_complexity)
    
    def _estimate_convergence_complexity(self, samples_x: torch.Tensor, 
                                       samples_y: torch.Tensor, task_type: str) -> float:
        """估计收敛复杂度"""
        # 基于数据特征估计收敛难度
        samples_flat = samples_x.view(samples_x.size(0), -1)
        
        # 1. 特征相关性复杂度
        if samples_flat.size(1) > 1:
            corr_matrix = torch.corrcoef(samples_flat.T)
            high_corr_pairs = (torch.abs(corr_matrix) > 0.8).sum().item() - samples_flat.size(1)  # 排除对角线
            corr_complexity = min(high_corr_pairs / (samples_flat.size(1) ** 2), 1.0)
        else:
            corr_complexity = 0.0
        
        # 2. 梯度估计复杂度（基于数据分布）
        feature_stds = torch.std(samples_flat, dim=0)
        std_variation = torch.std(feature_stds).item()
        gradient_complexity = min(std_variation / 2.0, 1.0)
        
        # 3. 样本密度复杂度
        sample_size = samples_x.size(0)
        input_dim = samples_flat.size(1)
        density_ratio = sample_size / max(input_dim, 1)
        density_complexity = max(0.0, 1.0 - density_ratio / 100.0)  # 密度越低，复杂度越高
        
        # 综合收敛复杂度
        convergence_complexity = (corr_complexity * 0.4 + gradient_complexity * 0.3 + 
                                density_complexity * 0.3)
        
        return float(convergence_complexity)

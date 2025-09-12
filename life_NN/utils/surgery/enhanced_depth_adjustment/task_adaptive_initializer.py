# -*- coding: utf-8 -*-
"""
任务复杂度自适应初始化器
解决生命神经网络对初始架构设计的依赖问题

核心功能：
1. 自动分析任务复杂度
2. 根据复杂度智能配置初始网络架构
3. 设置适应性进化策略参数
4. 提供"差网络"到"优秀网络"的进化路径

作者：DengLinWarehouse
版本：v1.0 - 任务自适应初始化
"""

from typing import Dict, List, Optional, Tuple, Any, Union
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
import math

from life_NN.models.layers.life_linear import LifeLinear
from life_NN.models.layers.life_conv import LifeConv2d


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


class TaskAdaptiveInitializer:
    """任务自适应初始化器"""
    
    def __init__(self):
        """初始化任务自适应初始化器"""
        self.complexity_analyzer = TaskComplexityAnalyzer()
        self.initialization_templates = self._build_initialization_templates()
    
    def _build_initialization_templates(self) -> Dict[str, Dict]:
        """构建初始化模板库"""
        return {
            "简单": {
                "initial_depth": 3,
                "initial_width_multiplier": 1.0,
                "evolution_strategy": "conservative",
                "life_params": {
                    "life_init": 2.0,
                    "death_threshold": 0.15,
                    "life_decay": 0.002,
                    "surgery_interval": 300
                },
                "insertion_params": {
                    "insertion_probability": 0.3,
                    "max_insertions_per_epoch": 1,
                    "cooldown_period": 200
                }
            },
            
            "中等": {
                "initial_depth": 4,
                "initial_width_multiplier": 1.2,
                "evolution_strategy": "balanced",
                "life_params": {
                    "life_init": 2.5,
                    "death_threshold": 0.12,
                    "life_decay": 0.001,
                    "surgery_interval": 200
                },
                "insertion_params": {
                    "insertion_probability": 0.5,
                    "max_insertions_per_epoch": 2,
                    "cooldown_period": 100
                }
            },
            
            "复杂": {
                "initial_depth": 5,
                "initial_width_multiplier": 1.5,
                "evolution_strategy": "aggressive",
                "life_params": {
                    "life_init": 3.0,
                    "death_threshold": 0.10,
                    "life_decay": 0.0005,
                    "surgery_interval": 100
                },
                "insertion_params": {
                    "insertion_probability": 0.7,
                    "max_insertions_per_epoch": 3,
                    "cooldown_period": 50
                }
            }
        }
    
    def adaptive_network_initialization(self,
                                      train_loader: DataLoader,
                                      task_type: str = "classification",
                                      base_architecture: Optional[Dict] = None) -> Dict[str, Any]:
        """
        自适应网络初始化
        
        参数:
            train_loader: 训练数据加载器
            task_type: 任务类型
            base_architecture: 基础架构配置（可选）
        
        返回:
            初始化配置字典
        """
        print(f"🚀 开始任务自适应网络初始化")
        
        # 1. 分析任务复杂度
        complexity_scores = self.complexity_analyzer.analyze_task_complexity(
            train_loader, task_type
        )
        
        complexity_level = complexity_scores['complexity_level']
        
        # 2. 选择初始化模板
        template = self.initialization_templates[complexity_level]
        
        # 3. 分析数据特征
        sample_batch = next(iter(train_loader))
        input_shape = sample_batch[0].shape[1:]  # 去除batch维度
        
        if task_type == "classification":
            if len(sample_batch[1].shape) == 1:  # 标量标签
                num_classes = len(torch.unique(sample_batch[1]))
            else:  # one-hot编码
                num_classes = sample_batch[1].shape[1]
        else:
            num_classes = 1  # 回归任务
        
        # 4. 生成自适应架构配置
        architecture_config = self._generate_adaptive_architecture(
            input_shape, num_classes, template, complexity_scores
        )
        
        # 5. 生成进化策略配置
        evolution_config = self._generate_evolution_config(template, complexity_scores)
        
        # 6. 生成救援模式配置
        rescue_config = self._generate_rescue_config(complexity_scores)
        
        initialization_config = {
            'complexity_analysis': complexity_scores,
            'architecture_config': architecture_config,
            'evolution_config': evolution_config,
            'rescue_config': rescue_config,
            'task_info': {
                'task_type': task_type,
                'input_shape': input_shape,
                'num_classes': num_classes,
                'complexity_level': complexity_level
            }
        }
        
        print(f"✅ 任务自适应初始化完成:")
        print(f"   复杂度等级: {complexity_level}")
        print(f"   初始深度: {architecture_config['initial_depth']}")
        print(f"   进化策略: {template['evolution_strategy']}")
        print(f"   救援模式阈值: {rescue_config['activation_threshold']}")
        
        return initialization_config
    
    def _generate_adaptive_architecture(self,
                                      input_shape: Tuple[int, ...],
                                      num_classes: int,
                                      template: Dict,
                                      complexity_scores: Dict) -> Dict[str, Any]:
        """生成自适应架构配置"""
        initial_depth = template['initial_depth']
        width_multiplier = template['initial_width_multiplier']
        
        # 根据复杂度微调参数
        complexity_adjustment = complexity_scores['overall_complexity']
        adjusted_depth = max(2, int(initial_depth + complexity_adjustment * 2))
        adjusted_width_multiplier = width_multiplier * (1.0 + complexity_adjustment * 0.5)
        
        if len(input_shape) == 1:  # 全连接网络
            input_dim = input_shape[0]
            
            # 计算隐藏层宽度
            hidden_dims = []
            current_dim = input_dim
            
            for i in range(adjusted_depth - 1):  # 不包括输出层
                # 逐层递减，但保持合理的宽度
                if i == 0:  # 第一个隐藏层
                    hidden_dim = max(64, int(current_dim * adjusted_width_multiplier))
                else:
                    hidden_dim = max(32, int(hidden_dims[-1] * 0.7))
                
                hidden_dims.append(hidden_dim)
                current_dim = hidden_dim
            
            architecture_config = {
                'network_type': 'fully_connected',
                'input_dim': input_dim,
                'hidden_dims': hidden_dims,
                'output_dim': num_classes,
                'initial_depth': adjusted_depth,
                'width_multiplier': adjusted_width_multiplier
            }
            
        elif len(input_shape) == 3:  # 卷积网络 (C, H, W)
            in_channels = input_shape[0]
            
            # 计算卷积层配置
            conv_channels = []
            current_channels = in_channels
            
            # 卷积层数量（通常比总深度少，因为还有全连接层）
            num_conv_layers = max(2, adjusted_depth - 2)
            
            for i in range(num_conv_layers):
                if i == 0:
                    out_channels = max(32, int(64 * adjusted_width_multiplier))
                else:
                    out_channels = min(512, int(conv_channels[-1] * 1.5))
                
                conv_channels.append(out_channels)
                current_channels = out_channels
            
            # 估算全连接层输入维度（简化计算）
            # 假设经过池化后特征图大小约为原来的1/4
            estimated_spatial_size = (input_shape[1] // 4) * (input_shape[2] // 4)
            fc_input_dim = conv_channels[-1] * estimated_spatial_size
            
            # 全连接层配置
            fc_hidden_dim = max(128, int(fc_input_dim * 0.1 * adjusted_width_multiplier))
            
            architecture_config = {
                'network_type': 'convolutional',
                'input_shape': input_shape,
                'conv_channels': conv_channels,
                'fc_hidden_dim': fc_hidden_dim,
                'output_dim': num_classes,
                'initial_depth': adjusted_depth,
                'width_multiplier': adjusted_width_multiplier
            }
            
        else:
            raise ValueError(f"不支持的输入形状: {input_shape}")
        
        return architecture_config
    
    def _generate_evolution_config(self, template: Dict, complexity_scores: Dict) -> Dict[str, Any]:
        """生成进化策略配置"""
        base_life_params = template['life_params'].copy()
        base_insertion_params = template['insertion_params'].copy()
        
        # 根据复杂度微调参数
        complexity_factor = complexity_scores['overall_complexity']
        
        # 调整生命参数
        base_life_params['life_init'] *= (1.0 + complexity_factor * 0.3)
        base_life_params['death_threshold'] *= (1.0 - complexity_factor * 0.2)
        base_life_params['life_decay'] *= (1.0 - complexity_factor * 0.3)
        
        # 调整插入参数
        base_insertion_params['insertion_probability'] *= (1.0 + complexity_factor * 0.2)
        base_insertion_params['max_insertions_per_epoch'] = max(1, 
            int(base_insertion_params['max_insertions_per_epoch'] * (1.0 + complexity_factor * 0.5)))
        
        evolution_config = {
            'strategy_name': template['evolution_strategy'],
            'life_params': base_life_params,
            'insertion_params': base_insertion_params,
            'adaptive_thresholds': {
                'performance_improvement_threshold': 0.01 * (1.0 + complexity_factor),
                'stability_threshold': 0.90 + complexity_factor * 0.05,
                'stagnation_patience': max(5, int(10 * (1.0 + complexity_factor)))
            }
        }
        
        return evolution_config
    
    def _generate_rescue_config(self, complexity_scores: Dict) -> Dict[str, Any]:
        """生成救援模式配置"""
        complexity_factor = complexity_scores['overall_complexity']
        
        # 复杂任务需要更敏感的救援触发
        rescue_config = {
            'activation_threshold': 0.4 - complexity_factor * 0.1,  # 复杂任务更容易触发救援
            'accuracy_threshold': 0.3 + complexity_factor * 0.1,   # 复杂任务允许更低的准确率
            'loss_threshold': 2.0 + complexity_factor * 1.0,       # 复杂任务允许更高的损失
            'gradient_norm_threshold': 0.01 * (1.0 - complexity_factor * 0.5),
            'stagnation_epochs': max(5, int(10 * (1.0 - complexity_factor * 0.3))),
            'rescue_insertion_probability': 0.9,
            'rescue_max_insertions': max(3, int(5 * (1.0 + complexity_factor)))
        }
        
        return rescue_config
    
    def create_adaptive_network(self, initialization_config: Dict[str, Any]) -> nn.Module:
        """
        根据初始化配置创建自适应网络
        
        参数:
            initialization_config: 初始化配置字典
        
        返回:
            创建的自适应网络
        """
        architecture_config = initialization_config['architecture_config']
        evolution_config = initialization_config['evolution_config']
        
        if architecture_config['network_type'] == 'fully_connected':
            network = self._create_adaptive_fc_network(architecture_config, evolution_config)
        elif architecture_config['network_type'] == 'convolutional':
            network = self._create_adaptive_conv_network(architecture_config, evolution_config)
        else:
            raise ValueError(f"不支持的网络类型: {architecture_config['network_type']}")
        
        return network
    
    def _create_adaptive_fc_network(self, arch_config: Dict, evo_config: Dict) -> nn.Module:
        """创建自适应全连接网络"""
        from life_NN.models.layers.life_sequential import LifeSequential
        
        layers = []
        life_params = evo_config['life_params']
        
        # 输入层到第一个隐藏层
        layers.append(LifeLinear(
            in_features=arch_config['input_dim'],
            out_features=arch_config['hidden_dims'][0],
            life_init=life_params['life_init'],
            death_threshold=life_params['death_threshold'],
            life_decay=life_params['life_decay'],
            name="AdaptiveFC_Layer0"
        ))
        layers.append(nn.ReLU())
        
        # 隐藏层
        for i in range(1, len(arch_config['hidden_dims'])):
            layers.append(LifeLinear(
                in_features=arch_config['hidden_dims'][i-1],
                out_features=arch_config['hidden_dims'][i],
                life_init=life_params['life_init'],
                death_threshold=life_params['death_threshold'],
                life_decay=life_params['life_decay'],
                name=f"AdaptiveFC_Layer{i}"
            ))
            layers.append(nn.ReLU())
        
        # 输出层（保护层，不参与生命机制）
        layers.append(nn.Linear(
            in_features=arch_config['hidden_dims'][-1],
            out_features=arch_config['output_dim']
        ))
        
        network = LifeSequential(layers)
        
        # 设置进化参数
        network.evolution_config = evo_config
        network.architecture_config = arch_config
        
        return network
    
    def _create_adaptive_conv_network(self, arch_config: Dict, evo_config: Dict) -> nn.Module:
        """创建自适应卷积网络"""
        from life_NN.models.layers.life_sequential import LifeSequential
        
        layers = []
        life_params = evo_config['life_params']
        
        # 卷积层
        in_channels = arch_config['input_shape'][0]
        for i, out_channels in enumerate(arch_config['conv_channels']):
            layers.append(LifeConv2d(
                in_channels=in_channels,
                out_channels=out_channels,
                kernel_size=3,
                padding=1,
                life_init=life_params['life_init'],
                death_threshold=life_params['death_threshold'],
                life_decay=life_params['life_decay'],
                name=f"AdaptiveConv_Layer{i}"
            ))
            layers.append(nn.ReLU())
            
            # 每两层添加一个池化层
            if (i + 1) % 2 == 0:
                layers.append(nn.MaxPool2d(2, 2))
            
            in_channels = out_channels
        
        # 全局平均池化和展平
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        layers.append(nn.Flatten())
        
        # 全连接层
        layers.append(LifeLinear(
            in_features=arch_config['conv_channels'][-1],
            out_features=arch_config['fc_hidden_dim'],
            life_init=life_params['life_init'],
            death_threshold=life_params['death_threshold'],
            life_decay=life_params['life_decay'],
            name="AdaptiveFC_Hidden"
        ))
        layers.append(nn.ReLU())
        
        # 输出层（保护层）
        layers.append(nn.Linear(
            in_features=arch_config['fc_hidden_dim'],
            out_features=arch_config['output_dim']
        ))
        
        network = LifeSequential(layers)
        
        # 设置进化参数
        network.evolution_config = evo_config
        network.architecture_config = arch_config
        
        return network

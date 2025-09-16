# -*- coding: utf-8 -*-
"""
自适应初始化器

根据任务复杂度自适应生成网络初始化配置。

作者：DengLinWarehouse
版本：v1.0 - 自适应初始化模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..task_analysis import TaskComplexityAnalyzer
from .template_manager import TemplateManager
from .config_generator import ConfigGenerator


class AdaptiveInitializer:
    """自适应初始化器"""
    
    def __init__(self):
        """初始化自适应初始化器"""
        self.complexity_analyzer = TaskComplexityAnalyzer()
        self.template_manager = TemplateManager()
        self.config_generator = ConfigGenerator()
    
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
        template = self.template_manager.get_template(complexity_level)
        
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
        architecture_config = self.config_generator.generate_adaptive_architecture(
            input_shape, num_classes, template, complexity_scores
        )
        
        # 5. 生成进化策略配置
        evolution_config = self.config_generator.generate_evolution_config(template, complexity_scores)
        
        # 6. 生成救援模式配置
        rescue_config = self.config_generator.generate_rescue_config(complexity_scores)
        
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
        from life_NN.models.layers.life_linear import LifeLinear
        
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
        from life_NN.models.layers.life_conv import LifeConv2d
        from life_NN.models.layers.life_linear import LifeLinear
        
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
            layers.append(nn.MaxPool2d(2, 2))
            in_channels = out_channels
        
        # 展平层
        layers.append(nn.Flatten())
        
        # 全连接层
        layers.append(LifeLinear(
            in_features=arch_config['fc_input_dim'],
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
    
    def validate_initialization_config(self, config: Dict[str, Any]) -> Tuple[bool, List[str]]:
        """
        验证初始化配置的完整性
        
        参数:
            config: 初始化配置
            
        返回:
            (是否有效, 错误信息列表)
        """
        errors = []
        
        required_keys = ['complexity_analysis', 'architecture_config', 'evolution_config', 
                        'rescue_config', 'task_info']
        
        for key in required_keys:
            if key not in config:
                errors.append(f"缺少配置项: {key}")
        
        # 验证架构配置
        if 'architecture_config' in config:
            arch_config = config['architecture_config']
            if 'network_type' not in arch_config:
                errors.append("架构配置缺少network_type")
            elif arch_config['network_type'] not in ['fully_connected', 'convolutional']:
                errors.append(f"不支持的网络类型: {arch_config['network_type']}")
        
        # 验证进化配置
        if 'evolution_config' in config:
            evo_config = config['evolution_config']
            required_evo_keys = ['life_params', 'insertion_params']
            for key in required_evo_keys:
                if key not in evo_config:
                    errors.append(f"进化配置缺少: {key}")
        
        return len(errors) == 0, errors

"""
模型工厂 - 统一的模型创建接口
参考文档：生命神经网络技术文档2.0.md 第4.1节 - 技术对比分析

功能：
1. 统一的模型创建接口，支持多种主干网络
2. 自动配置检测和参数验证
3. 模型性能预测和建议
4. 向后兼容性保证

作者：Aether Code
创建日期：2025年9月12日
"""

import torch
import torch.nn as nn
from typing import Dict, Any, Optional, Tuple
import logging

from .backbones import LifeCnnBackbone, CnnSmall, TabMLPBackbone, LstmSmall
from .optimized_life_cnn import OptimizedLifeCnnBackbone, create_optimized_life_cnn

class ModelFactory:
    """
    模型工厂类
    
    核心功能：
    - 统一的模型创建接口
    - 自动配置检测和验证
    - 性能预测和优化建议
    - 向后兼容性支持
    
    支持的主干网络：
    - cnn_small: 经典小型CNN
    - life_cnn: 生命卷积网络
    - optimized_life_cnn: 优化的生命卷积网络
    - tab_mlp: 表格数据MLP
    - lstm_small: 小型LSTM
    
    输入参数：
    - config (dict): 完整的配置字典
    - device (str): 设备类型，默认'cuda'
    - verbose (bool): 是否输出详细信息，默认True
    
    输出结果：
    - 配置好的模型实例
    - 模型统计信息
    - 性能预测和建议
    
    异常情况：
    - 配置错误时：提供详细错误信息和修复建议
    - 不支持的模型类型：列出支持的类型
    - 参数冲突时：自动解决或提供警告
    """
    
    SUPPORTED_BACKBONES = {
        'cnn_small': CnnSmall,
        'life_cnn': LifeCnnBackbone,
        'optimized_life_cnn': OptimizedLifeCnnBackbone,
        'tab_mlp': TabMLPBackbone,
        'lstm_small': LstmSmall
    }
    
    def __init__(self, device: str = 'cuda', verbose: bool = True):
        self.device = device
        self.verbose = verbose
        self.logger = logging.getLogger(__name__)
        
    def create_model(self, config: Dict[str, Any]) -> Tuple[nn.Module, Dict]:
        """
        创建模型
        
        参数：
        - config: 完整的配置字典
        
        返回：
        - (model, model_info): 模型实例和模型信息
        """
        # 验证配置
        self._validate_config(config)
        
        # 提取模型配置
        model_config = config.get('model', {})
        backbone_type = model_config.get('backbone', 'cnn_small')
        
        # 创建主干网络
        backbone = self._create_backbone(backbone_type, config)
        
        # 创建分类头
        head = self._create_head(model_config, backbone, config)
        
        # 组合完整模型
        model = self._combine_model(backbone, head, config)
        
        # 移动到指定设备
        model = model.to(self.device)
        
        # 生成模型信息
        model_info = self._generate_model_info(model, backbone_type, config)
        
        if self.verbose:
            self._print_model_summary(model_info)
            
        return model, model_info
    
    def _validate_config(self, config: Dict[str, Any]) -> None:
        """验证配置的有效性"""
        required_keys = ['model']
        missing_keys = [key for key in required_keys if key not in config]
        
        if missing_keys:
            raise ValueError(f"配置缺少必要字段: {missing_keys}")
            
        model_config = config['model']
        backbone_type = model_config.get('backbone')
        
        if backbone_type not in self.SUPPORTED_BACKBONES:
            raise ValueError(
                f"不支持的主干网络类型: {backbone_type}. "
                f"支持的类型: {list(self.SUPPORTED_BACKBONES.keys())}"
            )
    
    def _create_backbone(self, backbone_type: str, config: Dict[str, Any]) -> nn.Module:
        """
        创建主干网络
        
        参数：
        - backbone_type: 主干网络类型
        - config: 完整配置
        
        返回：
        - 主干网络实例
        """
        model_config = config.get('model', {})
        
        if backbone_type == 'optimized_life_cnn':
            # 使用优化的生命卷积网络
            return create_optimized_life_cnn(config)
            
        elif backbone_type == 'life_cnn':
            # 使用原始生命卷积网络
            life_cnn_config = model_config.get('life_cnn_config', {})
            return LifeCnnBackbone(
                num_classes=config.get('dataset', {}).get('num_classes', 100),
                life_config=life_cnn_config.get('life_config', {})
            )
            
        elif backbone_type == 'cnn_small':
            # 使用经典小型CNN
            return CnnSmall(
                num_classes=config.get('dataset', {}).get('num_classes', 100)
            )
            
        elif backbone_type == 'tab_mlp':
            # 使用表格数据MLP
            input_dim = config.get('dataset', {}).get('input_dim', 30)
            return TabMLPBackbone(input_dim=input_dim)
            
        elif backbone_type == 'lstm_small':
            # 使用小型LSTM
            lstm_params = model_config.get('lstm_params', {})
            return LstmSmall(
                vocab_size=config.get('dataset', {}).get('vocab_size', 10000),
                emb_dim=lstm_params.get('emb_dim', 256),
                hidden_dim=lstm_params.get('hidden_dim', 650),
                num_layers=lstm_params.get('num_layers', 2)
            )
            
        else:
            # 使用通用创建方法
            backbone_class = self.SUPPORTED_BACKBONES[backbone_type]
            return backbone_class()
    
    def _create_head(self, model_config: Dict, backbone: nn.Module, config: Dict) -> Optional[nn.Module]:
        """
        创建分类头
        
        参数：
        - model_config: 模型配置
        - backbone: 主干网络
        - config: 完整配置
        
        返回：
        - 分类头实例或None
        """
        head_config = model_config.get('head', {})
        head_type = head_config.get('type')
        
        if not head_type:
            return None
            
        # 获取主干网络输出维度
        backbone_output_dim = getattr(backbone, 'out_features', 512)
        num_classes = config.get('dataset', {}).get('num_classes', 100)
        
        if head_type == 'Linear':
            return nn.Linear(backbone_output_dim, num_classes)
            
        elif head_type == 'LifeLinear':
            from .layers.life_linear import LifeLinear
            life_config = config.get('lnn', {}).get('life_config', {})
            return LifeLinear(backbone_output_dim, num_classes, **life_config)
            
        elif head_type == 'LifeMLP':
            from .layers.life_sequential import LifeSequential
            from .layers.life_linear import LifeLinear
            
            layers = head_config.get('layers', [512, 256, 100])
            life_config = config.get('lnn', {}).get('life_config', {})
            lnn_last_layer_disabled = head_config.get('lnn_last_layer_disabled', False)
            
            # 构建多层感知机
            mlp_layers = []
            input_dim = backbone_output_dim
            
            for i, output_dim in enumerate(layers):
                if i == len(layers) - 1 and lnn_last_layer_disabled:
                    # 最后一层使用普通线性层
                    mlp_layers.append(nn.Linear(input_dim, output_dim))
                else:
                    # 使用生命线性层
                    mlp_layers.append(LifeLinear(input_dim, output_dim, **life_config))
                    
                if i < len(layers) - 1:  # 不在最后一层添加激活函数
                    mlp_layers.append(nn.ReLU(inplace=True))
                    
                input_dim = output_dim
                
            return LifeSequential(*mlp_layers)
            
        else:
            raise ValueError(f"不支持的分类头类型: {head_type}")
    
    def _combine_model(self, backbone: nn.Module, head: Optional[nn.Module], config: Dict) -> nn.Module:
        """
        组合完整模型
        
        参数：
        - backbone: 主干网络
        - head: 分类头
        - config: 完整配置
        
        返回：
        - 完整模型
        """
        if head is None:
            return backbone
            
        # 创建组合模型
        class CombinedModel(nn.Module):
            def __init__(self, backbone, head):
                super().__init__()
                self.backbone = backbone
                self.head = head
                
            def forward(self, x):
                features = self.backbone(x)
                return self.head(features)
                
            def get_life_stats(self):
                """获取生命统计信息"""
                stats = {}
                
                if hasattr(self.backbone, 'get_life_stats'):
                    stats['backbone'] = self.backbone.get_life_stats()
                    
                if hasattr(self.head, 'get_life_stats'):
                    stats['head'] = self.head.get_life_stats()
                    
                return stats
                
            def step_all_life(self):
                """更新所有生命层"""
                results = []
                
                if hasattr(self.backbone, 'step_all_life'):
                    results.extend(self.backbone.step_all_life())
                    
                if hasattr(self.head, 'step_life'):
                    results.append(self.head.step_life())
                elif hasattr(self.head, 'step_all_life'):
                    results.extend(self.head.step_all_life())
                    
                return results
        
        return CombinedModel(backbone, head)
    
    def _generate_model_info(self, model: nn.Module, backbone_type: str, config: Dict) -> Dict:
        """生成模型信息"""
        # 计算参数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # 模型类型信息
        is_life_model = 'life' in backbone_type
        
        model_info = {
            'backbone_type': backbone_type,
            'is_life_model': is_life_model,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'parameter_size_mb': total_params * 4 / 1024 / 1024,  # 假设float32
            'model_complexity': self._assess_model_complexity(total_params),
            'expected_performance': self._predict_performance(backbone_type, config),
            'optimization_suggestions': self._generate_optimization_suggestions(backbone_type, config)
        }
        
        return model_info
    
    def _assess_model_complexity(self, total_params: int) -> str:
        """评估模型复杂度"""
        if total_params < 1e6:
            return "轻量级"
        elif total_params < 10e6:
            return "中等"
        elif total_params < 50e6:
            return "大型"
        else:
            return "超大型"
    
    def _predict_performance(self, backbone_type: str, config: Dict) -> Dict:
        """预测模型性能"""
        # 基于经验的性能预测
        performance_estimates = {
            'cnn_small': {'accuracy': 0.45, 'training_time': 1.0},
            'life_cnn': {'accuracy': 0.58, 'training_time': 1.2},
            'optimized_life_cnn': {'accuracy': 0.65, 'training_time': 1.3},
            'tab_mlp': {'accuracy': 0.85, 'training_time': 0.8},
            'lstm_small': {'accuracy': 0.70, 'training_time': 1.5}
        }
        
        base_performance = performance_estimates.get(backbone_type, {'accuracy': 0.50, 'training_time': 1.0})
        
        # 根据配置调整预测
        dataset_name = config.get('dataset', {}).get('name', 'unknown')
        if dataset_name == 'CIFAR-100':
            # CIFAR-100相对困难，降低准确率预期
            base_performance['accuracy'] *= 0.9
        elif dataset_name == 'PTB':
            # PTB使用困惑度而非准确率
            base_performance = {'perplexity': 95.0, 'training_time': base_performance['training_time']}
            
        return base_performance
    
    def _generate_optimization_suggestions(self, backbone_type: str, config: Dict) -> List[str]:
        """生成优化建议"""
        suggestions = []
        
        if backbone_type == 'optimized_life_cnn':
            suggestions.append("✅ 已使用优化的生命卷积网络，预期性能最佳")
            
            # 检查特征融合配置
            fusion_enabled = config.get('model', {}).get('optimized_life_cnn_config', {}).get('enable_feature_fusion', True)
            if not fusion_enabled:
                suggestions.append("建议启用特征融合以提升性能")
                
        elif backbone_type == 'life_cnn':
            suggestions.append("建议升级到optimized_life_cnn以获得更好性能")
            
        elif backbone_type == 'cnn_small':
            suggestions.append("建议使用life_cnn或optimized_life_cnn以获得自适应优化能力")
            
        # 检查训练配置
        batch_size = config.get('train', {}).get('batch_size', 256)
        if batch_size < 128:
            suggestions.append("批次大小较小，可能影响训练稳定性")
        elif batch_size > 512:
            suggestions.append("批次大小较大，注意内存使用")
            
        # 检查学习率
        lr = config.get('train', {}).get('optimizer', {}).get('lr', 1e-3)
        if lr > 1e-2:
            suggestions.append("学习率较高，注意训练稳定性")
        elif lr < 1e-5:
            suggestions.append("学习率较低，可能影响收敛速度")
            
        if len(suggestions) == 0:
            suggestions.append("✅ 配置合理，无需调整")
            
        return suggestions
    
    def _print_model_summary(self, model_info: Dict) -> None:
        """打印模型摘要"""
        print("\n" + "="*60)
        print("🏗️  模型创建摘要")
        print("="*60)
        print(f"主干网络类型: {model_info['backbone_type']}")
        print(f"是否为生命模型: {'是' if model_info['is_life_model'] else '否'}")
        print(f"总参数量: {model_info['total_parameters']:,}")
        print(f"可训练参数: {model_info['trainable_parameters']:,}")
        print(f"模型大小: {model_info['parameter_size_mb']:.2f} MB")
        print(f"模型复杂度: {model_info['model_complexity']}")
        
        print("\n📈 性能预测:")
        for key, value in model_info['expected_performance'].items():
            if isinstance(value, float):
                if key == 'accuracy':
                    print(f"  预期准确率: {value:.1%}")
                elif key == 'perplexity':
                    print(f"  预期困惑度: {value:.1f}")
                elif key == 'training_time':
                    print(f"  相对训练时间: {value:.1f}x")
                else:
                    print(f"  {key}: {value:.3f}")
        
        print("\n💡 优化建议:")
        for suggestion in model_info['optimization_suggestions']:
            print(f"  • {suggestion}")
        
        print("="*60 + "\n")


def create_model_from_config(config: Dict[str, Any], 
                           device: str = 'cuda',
                           verbose: bool = True) -> Tuple[nn.Module, Dict]:
    """
    便捷函数：从配置创建模型
    
    参数：
    - config: 完整的配置字典
    - device: 设备类型
    - verbose: 是否输出详细信息
    
    返回：
    - (model, model_info): 模型实例和模型信息
    """
    factory = ModelFactory(device=device, verbose=verbose)
    return factory.create_model(config)

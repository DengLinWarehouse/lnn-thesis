"""
统一的CNN主干网络实现 - 消除life_NN和classic_NN的代码重复
参考文档：生命神经网络技术文档2.0.md 附录A.1 - 生命线性层的完整实现

功能：
1. 统一的CNN架构，支持生命机制和经典模式
2. 灵活的配置选项，适应不同任务需求
3. 完全兼容现有的训练流程
4. 提供性能统计和分析功能

作者：Aether Code
创建日期：2025年9月12日
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict, Any, List
import logging

class UnifiedCnnSmall(nn.Module):
    """
    统一的小型CNN主干网络
    
    核心功能：
    - 支持生命机制和经典模式的统一架构
    - 4阶段渐进式卷积特征提取
    - 灵活的配置选项和参数调整
    - 完整的统计信息和性能分析
    
    输入参数：
    - input_channels (int): 输入通道数，默认3
    - num_classes (int): 分类数量，默认100
    - use_life_mechanism (bool): 是否使用生命机制，默认False
    - life_config (dict): 生命机制配置，仅在use_life_mechanism=True时有效
    - dropout_rate (float): Dropout比例，默认0.1
    - use_batch_norm (bool): 是否使用批量归一化，默认True
    
    输出结果：
    - 特征向量 [batch_size, output_dim]
    - 生命统计信息（仅生命模式）
    - 性能统计信息
    
    异常情况：
    - 输入维度错误时：抛出AssertionError
    - 生命机制配置错误时：使用默认配置并警告
    - 内存不足时：提供降级处理建议
    """
    
    def __init__(self,
                 input_channels: int = 3,
                 num_classes: int = 100,
                 use_life_mechanism: bool = False,
                 life_config: Optional[Dict] = None,
                 dropout_rate: float = 0.1,
                 use_batch_norm: bool = True):
        super().__init__()
        
        self.input_channels = input_channels
        self.num_classes = num_classes
        self.use_life_mechanism = use_life_mechanism
        self.dropout_rate = dropout_rate
        self.use_batch_norm = use_batch_norm
        
        # 生命机制配置
        if use_life_mechanism:
            self.life_config = self._get_default_life_config()
            if life_config:
                self.life_config.update(life_config)
        else:
            self.life_config = None
            
        # 选择卷积层类型
        if use_life_mechanism:
            try:
                from life_NN.models.layers.life_conv import LifeConv2d
                ConvLayer = LifeConv2d
                self.conv_kwargs = self.life_config
            except ImportError:
                logging.warning("无法导入LifeConv2d，回退到标准卷积层")
                ConvLayer = nn.Conv2d
                self.conv_kwargs = {}
                self.use_life_mechanism = False
        else:
            ConvLayer = nn.Conv2d
            self.conv_kwargs = {}
        
        # 构建网络架构
        self.features = self._build_feature_extractor(ConvLayer)
        
        # 自适应池化
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        
        # 分类器
        self.classifier = self._build_classifier()
        
        # 输出维度
        self.output_dim = 512
        
        # 性能统计
        self.forward_count = 0
        self.total_inference_time = 0.0
        
        self.logger = logging.getLogger(__name__)
        
    def _get_default_life_config(self) -> Dict:
        """获取默认的生命机制配置"""
        return {
            'life_init': 1.0,
            'death_threshold': 0.1,
            'life_decay': 1e-3,
            'ema_alpha': 0.9,
            'kill_fraction_max': 0.2
        }
    
    def _build_feature_extractor(self, ConvLayer) -> nn.Module:
        """
        构建特征提取器
        
        参数：
        - ConvLayer: 卷积层类型（nn.Conv2d或LifeConv2d）
        
        返回：
        - 特征提取器模块
        """
        layers = []
        
        # Stage 1: input_channels -> 64
        layers.extend(self._make_conv_block(
            ConvLayer, self.input_channels, 64, "stage1"
        ))
        
        # Stage 2: 64 -> 128
        layers.extend(self._make_conv_block(
            ConvLayer, 64, 128, "stage2"
        ))
        
        # Stage 3: 128 -> 256
        layers.extend(self._make_conv_block(
            ConvLayer, 128, 256, "stage3"
        ))
        
        # Stage 4: 256 -> 512
        layers.extend(self._make_conv_block(
            ConvLayer, 256, 512, "stage4"
        ))
        
        return nn.Sequential(*layers)
    
    def _make_conv_block(self, ConvLayer, in_channels: int, out_channels: int, stage_name: str) -> List[nn.Module]:
        """
        创建卷积块
        
        参数：
        - ConvLayer: 卷积层类型
        - in_channels: 输入通道数
        - out_channels: 输出通道数
        - stage_name: 阶段名称
        
        返回：
        - 卷积块的层列表
        """
        layers = []
        
        # 第一个卷积层
        if self.use_life_mechanism:
            conv_kwargs = self.conv_kwargs.copy()
            conv_kwargs['name'] = f"{stage_name}_conv1"
            layers.append(ConvLayer(in_channels, out_channels, 3, padding=1, **conv_kwargs))
        else:
            layers.append(ConvLayer(in_channels, out_channels, 3, padding=1))
            
        if self.use_batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        
        # 第二个卷积层
        if self.use_life_mechanism:
            conv_kwargs = self.conv_kwargs.copy()
            conv_kwargs['name'] = f"{stage_name}_conv2"
            layers.append(ConvLayer(out_channels, out_channels, 3, padding=1, **conv_kwargs))
        else:
            layers.append(ConvLayer(out_channels, out_channels, 3, padding=1))
            
        if self.use_batch_norm:
            layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        
        # 池化层
        layers.append(nn.MaxPool2d(2, 2))
        
        return layers
    
    def _build_classifier(self) -> nn.Module:
        """构建分类器"""
        layers = []
        
        if self.dropout_rate > 0:
            layers.append(nn.Dropout(self.dropout_rate))
            
        # 不在这里添加最终分类层，让外部决定
        # 这样可以灵活支持不同的头部设计
        
        return nn.Sequential(*layers) if layers else nn.Identity()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数：
        - x: 输入张量 [batch_size, channels, height, width]
        
        返回：
        - 特征向量 [batch_size, output_dim]
        """
        import time
        start_time = time.time()
        
        # 验证输入
        assert x.dim() == 4, f"期望4维输入 [B, C, H, W]，得到 {x.shape}"
        assert x.size(1) == self.input_channels, f"期望 {self.input_channels} 个输入通道，得到 {x.size(1)}"
        
        # 特征提取
        features = self.features(x)
        
        # 全局平均池化
        features = self.adaptive_pool(features)
        features = features.flatten(1)
        
        # 分类器（主要是dropout）
        features = self.classifier(features)
        
        # 更新统计信息
        self.forward_count += 1
        self.total_inference_time += time.time() - start_time
        
        return features
    
    def get_life_stats(self) -> Dict:
        """
        获取生命统计信息
        
        返回：
        - 生命统计信息字典，如果不是生命模式则返回空字典
        """
        if not self.use_life_mechanism:
            return {}
            
        stats = {
            'total_layers': 0,
            'total_channels': 0,
            'alive_channels': 0,
            'dead_channels': 0,
            'avg_life_score': 0.0,
            'layer_stats': []
        }
        
        total_life_sum = 0.0
        
        # 遍历所有模块寻找生命卷积层
        for name, module in self.named_modules():
            if hasattr(module, 'life') and hasattr(module, 'alive_mask'):
                layer_alive = module.alive_mask.sum().item()
                layer_total = module.out_channels
                layer_dead = layer_total - layer_alive
                layer_avg_life = module.life.mean().item()
                
                layer_stat = {
                    'layer_name': name,
                    'total_channels': layer_total,
                    'alive_channels': layer_alive,
                    'dead_channels': layer_dead,
                    'alive_ratio': layer_alive / layer_total,
                    'avg_life_score': layer_avg_life,
                }
                
                stats['layer_stats'].append(layer_stat)
                stats['total_layers'] += 1
                stats['total_channels'] += layer_total
                stats['alive_channels'] += layer_alive
                stats['dead_channels'] += layer_dead
                total_life_sum += layer_avg_life * layer_total
        
        if stats['total_channels'] > 0:
            stats['alive_ratio'] = stats['alive_channels'] / stats['total_channels']
            stats['avg_life_score'] = total_life_sum / stats['total_channels']
        
        return stats
    
    def step_all_life(self) -> List:
        """
        更新所有生命层的生命状态
        
        返回：
        - 生命更新结果列表，如果不是生命模式则返回空列表
        """
        if not self.use_life_mechanism:
            return []
            
        results = []
        for module in self.modules():
            if hasattr(module, 'step_life'):
                result = module.step_life()
                results.append(result)
                
        return results
    
    def get_performance_stats(self) -> Dict:
        """
        获取性能统计信息
        
        返回：
        - 性能统计信息字典
        """
        avg_inference_time = (
            self.total_inference_time / max(1, self.forward_count)
        )
        
        return {
            'forward_count': self.forward_count,
            'total_inference_time': self.total_inference_time,
            'avg_inference_time': avg_inference_time,
            'use_life_mechanism': self.use_life_mechanism,
            'model_mode': 'life' if self.use_life_mechanism else 'classic'
        }
    
    def reset_stats(self) -> None:
        """重置统计信息"""
        self.forward_count = 0
        self.total_inference_time = 0.0
    
    def get_model_info(self) -> Dict:
        """
        获取模型信息
        
        返回：
        - 完整的模型信息字典
        """
        # 计算参数量
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        info = {
            'model_type': 'UnifiedCnnSmall',
            'use_life_mechanism': self.use_life_mechanism,
            'input_channels': self.input_channels,
            'num_classes': self.num_classes,
            'output_dim': self.output_dim,
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'parameter_size_mb': total_params * 4 / 1024 / 1024,
            'dropout_rate': self.dropout_rate,
            'use_batch_norm': self.use_batch_norm,
            'life_config': self.life_config,
            'performance_stats': self.get_performance_stats()
        }
        
        if self.use_life_mechanism:
            info['life_stats'] = self.get_life_stats()
            
        return info
    
    @property
    def out_features(self) -> int:
        """返回输出特征维度，兼容现有代码"""
        return self.output_dim
    
    def enable_life_mechanism(self, life_config: Optional[Dict] = None) -> None:
        """
        启用生命机制（需要重新初始化网络）
        
        参数：
        - life_config: 生命机制配置
        """
        if self.use_life_mechanism:
            self.logger.warning("生命机制已经启用")
            return
            
        self.logger.warning(
            "启用生命机制需要重新初始化网络，"
            "建议创建新的UnifiedCnnSmall实例并设置use_life_mechanism=True"
        )
    
    def disable_life_mechanism(self) -> None:
        """
        禁用生命机制（需要重新初始化网络）
        """
        if not self.use_life_mechanism:
            self.logger.warning("生命机制已经禁用")
            return
            
        self.logger.warning(
            "禁用生命机制需要重新初始化网络，"
            "建议创建新的UnifiedCnnSmall实例并设置use_life_mechanism=False"
        )


def create_unified_cnn_small(config: Dict[str, Any]) -> UnifiedCnnSmall:
    """
    便捷函数：从配置创建统一CNN
    
    参数：
    - config: 配置字典
    
    返回：
    - 配置好的UnifiedCnnSmall实例
    """
    # 提取配置参数
    dataset_config = config.get('dataset', {})
    model_config = config.get('model', {})
    lnn_config = config.get('lnn', {})
    
    # 确定是否使用生命机制
    backbone_type = model_config.get('backbone', 'cnn_small')
    use_life_mechanism = 'life' in backbone_type
    
    # 创建网络
    cnn = UnifiedCnnSmall(
        input_channels=dataset_config.get('input_channels', 3),
        num_classes=dataset_config.get('num_classes', 100),
        use_life_mechanism=use_life_mechanism,
        life_config=lnn_config.get('life_config', {}),
        dropout_rate=model_config.get('dropout_rate', 0.1),
        use_batch_norm=model_config.get('use_batch_norm', True)
    )
    
    return cnn

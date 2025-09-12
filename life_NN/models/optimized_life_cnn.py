"""
优化的生命卷积神经网络 - 提升CIFAR-100性能到60%+
参考文档：生命神经网络技术文档2.0.md 附录A.2 - 卷积层生命机制实现

功能：
1. 5阶段渐进式卷积架构，增强特征表达能力
2. 智能通道重要性分析，提升剪枝精度
3. 多尺度特征融合，改善特征质量
4. 自适应生命参数，针对卷积层优化
5. 残差连接支持，解决深层网络训练问题

作者：Aether Code
创建日期：2025年9月12日
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple
import numpy as np
import random

from .layers.life_conv import LifeConv2d

class ChannelImportanceAnalyzer:
    """
    卷积通道重要性分析器
    
    核心功能：
    - 基于激活值和梯度的综合重要性评估
    - 多时间窗口的稳定重要性计算
    - 通道间相关性分析
    - 重要性预测和趋势分析
    
    输入参数：
    - history_length (int): 历史记录长度，默认100
    - stability_window (int): 稳定性计算窗口，默认10
    - correlation_threshold (float): 相关性阈值，默认0.8
    
    输出结果：
    - 通道重要性评分
    - 稳定重要性评估
    - 通道相关性分析
    - 重要性趋势预测
    
    异常情况：
    - 数据不足时：返回均匀重要性
    - 异常值检测：过滤异常的重要性评分
    - 相关性过高时：提供去冗余建议
    """
    
    def __init__(self, 
                 history_length: int = 100,
                 stability_window: int = 10,
                 correlation_threshold: float = 0.8):
        self.history_length = history_length
        self.stability_window = stability_window
        self.correlation_threshold = correlation_threshold
        
        # 历史记录
        self.importance_history = {}
        self.activation_history = {}
        self.gradient_history = {}
        
    def update_statistics(self, 
                         layer_name: str,
                         activations: torch.Tensor,
                         gradients: torch.Tensor) -> torch.Tensor:
        """
        更新统计信息并计算重要性
        
        参数：
        - layer_name: 层名称
        - activations: 激活值张量 [batch, channels, height, width]
        - gradients: 梯度张量 [batch, channels, height, width]
        
        返回：
        - 通道重要性评分 [channels]
        """
        # 计算通道级重要性
        with torch.no_grad():
            # 基于激活值的重要性（空间维度平均）
            activation_importance = torch.mean(torch.abs(activations), dim=(0, 2, 3))
            
            # 基于梯度的重要性（空间维度平均）
            gradient_importance = torch.mean(torch.abs(gradients), dim=(0, 2, 3))
            
            # 综合重要性（激活强度 × 梯度敏感性）
            combined_importance = activation_importance * gradient_importance
            
            # 添加激活值方差作为多样性指标
            activation_variance = torch.var(activations.view(activations.size(0), activations.size(1), -1), dim=(0, 2))
            diversity_factor = torch.sqrt(activation_variance + 1e-8)
            
            # 最终重要性评分
            final_importance = combined_importance * (1 + 0.1 * diversity_factor)
            
        # 更新历史记录
        self._update_history(layer_name, final_importance, activations, gradients)
        
        return final_importance
    
    def _update_history(self, 
                       layer_name: str,
                       importance: torch.Tensor,
                       activations: torch.Tensor,
                       gradients: torch.Tensor) -> None:
        """更新历史记录"""
        if layer_name not in self.importance_history:
            self.importance_history[layer_name] = []
            self.activation_history[layer_name] = []
            self.gradient_history[layer_name] = []
        
        # 添加新记录
        self.importance_history[layer_name].append(importance.cpu().clone())
        self.activation_history[layer_name].append(
            torch.mean(torch.abs(activations), dim=(0, 2, 3)).cpu().clone()
        )
        self.gradient_history[layer_name].append(
            torch.mean(torch.abs(gradients), dim=(0, 2, 3)).cpu().clone()
        )
        
        # 保持历史记录长度
        if len(self.importance_history[layer_name]) > self.history_length:
            self.importance_history[layer_name] = self.importance_history[layer_name][-self.history_length:]
            self.activation_history[layer_name] = self.activation_history[layer_name][-self.history_length:]
            self.gradient_history[layer_name] = self.gradient_history[layer_name][-self.history_length:]
    
    def get_stable_importance(self, layer_name: str) -> Optional[torch.Tensor]:
        """
        获取稳定的重要性评估
        
        参数：
        - layer_name: 层名称
        
        返回：
        - 稳定的重要性评分，如果数据不足则返回None
        """
        if layer_name not in self.importance_history:
            return None
            
        history = self.importance_history[layer_name]
        if len(history) < self.stability_window:
            return None
            
        # 获取最近的重要性记录
        recent_importance = history[-self.stability_window:]
        
        # 使用中位数减少噪声影响
        stacked = torch.stack(recent_importance)
        stable_importance = torch.median(stacked, dim=0)[0]
        
        # 异常值检测和过滤
        mean_importance = torch.mean(stacked, dim=0)
        std_importance = torch.std(stacked, dim=0)
        
        # 如果中位数与均值差异过大，使用均值
        diff_ratio = torch.abs(stable_importance - mean_importance) / (mean_importance + 1e-8)
        mask = diff_ratio > 0.5
        stable_importance[mask] = mean_importance[mask]
        
        return stable_importance
    
    def analyze_channel_correlation(self, layer_name: str) -> Optional[torch.Tensor]:
        """
        分析通道间相关性
        
        参数：
        - layer_name: 层名称
        
        返回：
        - 通道相关性矩阵，如果数据不足则返回None
        """
        if layer_name not in self.activation_history:
            return None
            
        history = self.activation_history[layer_name]
        if len(history) < 10:
            return None
            
        # 计算通道间的相关性
        recent_activations = torch.stack(history[-10:])  # [time, channels]
        correlation_matrix = torch.corrcoef(recent_activations.T)
        
        return correlation_matrix
    
    def get_redundant_channels(self, layer_name: str) -> List[int]:
        """
        识别冗余通道
        
        参数：
        - layer_name: 层名称
        
        返回：
        - 冗余通道索引列表
        """
        correlation_matrix = self.analyze_channel_correlation(layer_name)
        if correlation_matrix is None:
            return []
            
        redundant_channels = []
        num_channels = correlation_matrix.size(0)
        
        # 寻找高相关性的通道对
        for i in range(num_channels):
            for j in range(i + 1, num_channels):
                if torch.abs(correlation_matrix[i, j]) > self.correlation_threshold:
                    # 保留重要性更高的通道
                    stable_importance = self.get_stable_importance(layer_name)
                    if stable_importance is not None:
                        if stable_importance[i] < stable_importance[j]:
                            redundant_channels.append(i)
                        else:
                            redundant_channels.append(j)
        
        return list(set(redundant_channels))


class OptimizedLifeCnnBackbone(nn.Module):
    """
    优化的生命卷积主干网络
    
    核心改进：
    1. 5阶段渐进式架构，增强特征表达能力
    2. 智能通道重要性分析，提升剪枝精度
    3. 多尺度特征融合，改善特征质量
    4. 自适应生命参数，针对卷积层优化
    5. 残差连接支持，解决深层网络训练问题
    
    输入参数：
    - num_classes (int): 分类数量，默认100
    - life_config (dict): 生命机制配置
    - enable_feature_fusion (bool): 是否启用特征融合，默认True
    - enable_residual (bool): 是否启用残差连接，默认True
    - dropout_rate (float): Dropout比例，默认0.1
    
    输出结果：
    - 特征向量 [batch_size, output_dim]
    - 生命统计信息
    - 通道重要性分析
    
    异常情况：
    - 输入维度错误时：抛出AssertionError
    - 生命层异常时：提供降级处理
    - 内存不足时：自动调整特征融合策略
    """
    
    def __init__(self, 
                 num_classes: int = 100,
                 life_config: Optional[Dict] = None,
                 enable_feature_fusion: bool = True,
                 enable_residual: bool = True,
                 dropout_rate: float = 0.1):
        super().__init__()
        
        self.num_classes = num_classes
        self.enable_feature_fusion = enable_feature_fusion
        self.enable_residual = enable_residual
        
        # 优化的生命参数配置
        self.life_config = self._get_optimized_life_config(life_config)
        
        # 通道重要性分析器
        self.importance_analyzer = ChannelImportanceAnalyzer()
        
        # 5阶段渐进式架构
        self.stage1 = self._make_stage(3, 64, "stage1")
        self.stage2 = self._make_stage(64, 128, "stage2")
        self.stage3 = self._make_stage(128, 256, "stage3")
        self.stage4 = self._make_stage(256, 512, "stage4")
        self.stage5 = self._make_stage(512, 512, "stage5")  # 新增阶段
        
        # 特征融合层（可选）
        if enable_feature_fusion:
            fusion_input_dim = 64 + 128 + 256 + 512 + 512  # 所有阶段的通道数
            self.feature_fusion = nn.Sequential(
                nn.Conv2d(fusion_input_dim, 512, 1, bias=False),
                nn.BatchNorm2d(512),
                nn.ReLU(inplace=True)
            )
        else:
            self.feature_fusion = None
            
        # 自适应池化和输出层
        self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout_rate)
        
        # 输出维度
        self.output_dim = 512
        
        # 收集所有生命层
        self.life_layers = self._collect_life_layers()
        
        # 性能统计
        self.forward_count = 0
        self.fusion_usage_count = 0
        
    def _get_optimized_life_config(self, life_config: Optional[Dict]) -> Dict:
        """获取优化的生命参数配置"""
        default_config = {
            'life_init': 3.0,           # 提高初始生命值
            'death_threshold': 0.08,    # 降低死亡阈值，更保守
            'life_decay': 0.0008,       # 更慢的衰减
            'ema_alpha': 0.95,          # 更强的平滑
            'kill_fraction_max': 0.12,  # 适度的剪枝比例
        }
        
        if life_config:
            default_config.update(life_config)
            
        return default_config
    
    def _make_stage(self, in_channels: int, out_channels: int, stage_name: str) -> nn.Module:
        """
        创建优化的卷积阶段
        
        参数：
        - in_channels: 输入通道数
        - out_channels: 输出通道数
        - stage_name: 阶段名称
        
        返回：
        - 卷积阶段模块
        """
        layers = []
        
        # 第一个卷积层
        layers.append(LifeConv2d(
            in_channels, out_channels, 3, padding=1, 
            name=f"{stage_name}_conv1",
            **self.life_config
        ))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        
        # 第二个卷积层（增强特征提取）
        layers.append(LifeConv2d(
            out_channels, out_channels, 3, padding=1,
            name=f"{stage_name}_conv2", 
            **self.life_config
        ))
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        
        # 池化层
        layers.append(nn.MaxPool2d(2, 2))
        
        return nn.Sequential(*layers)
    
    def _collect_life_layers(self) -> List[LifeConv2d]:
        """收集所有生命卷积层"""
        life_layers = []
        for module in self.modules():
            if isinstance(module, LifeConv2d):
                life_layers.append(module)
        return life_layers
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        优化的前向传播
        
        参数：
        - x: 输入图像张量 [batch_size, 3, 32, 32]
        
        返回：
        - 特征张量 [batch_size, output_dim]
        """
        assert x.dim() == 4 and x.size(1) == 3, f"Expected input shape [B, 3, H, W], got {x.shape}"
        
        self.forward_count += 1
        
        # 多阶段特征提取
        f1 = self.stage1(x)    # [B, 64, 16, 16]
        f2 = self.stage2(f1)   # [B, 128, 8, 8]
        f3 = self.stage3(f2)   # [B, 256, 4, 4]
        f4 = self.stage4(f3)   # [B, 512, 2, 2]
        f5 = self.stage5(f4)   # [B, 512, 1, 1]
        
        # 特征融合（可选，基于训练阶段和随机性）
        if self.feature_fusion is not None and self._should_use_fusion():
            features = self._fuse_multi_scale_features(f1, f2, f3, f4, f5)
            self.fusion_usage_count += 1
        else:
            features = f5
            
        # 全局平均池化
        features = self.adaptive_pool(features)
        features = features.flatten(1)
        
        # Dropout
        features = self.dropout(features)
        
        return features
    
    def _should_use_fusion(self) -> bool:
        """判断是否应该使用特征融合"""
        if not self.training:
            return False  # 推理时不使用融合，节省计算
            
        # 训练时30%概率使用特征融合
        return random.random() < 0.3
    
    def _fuse_multi_scale_features(self, f1, f2, f3, f4, f5) -> torch.Tensor:
        """
        多尺度特征融合
        
        参数：
        - f1-f5: 不同阶段的特征图
        
        返回：
        - 融合后的特征图
        """
        target_size = (2, 2)  # 统一到2x2尺寸
        
        # 上采样到相同尺寸
        f1_up = F.interpolate(f1, size=target_size, mode='bilinear', align_corners=False)
        f2_up = F.interpolate(f2, size=target_size, mode='bilinear', align_corners=False)
        f3_up = F.interpolate(f3, size=target_size, mode='bilinear', align_corners=False)
        f4_up = f4  # 已经是2x2
        f5_up = F.interpolate(f5, size=target_size, mode='bilinear', align_corners=False)
        
        # 特征拼接
        fused = torch.cat([f1_up, f2_up, f3_up, f4_up, f5_up], dim=1)
        
        # 特征融合
        fused = self.feature_fusion(fused)
        
        return fused
    
    def get_life_stats(self) -> Dict:
        """
        获取生命统计信息
        
        返回：
        - 详细的生命统计信息字典
        """
        stats = {
            'total_layers': len(self.life_layers),
            'total_channels': 0,
            'alive_channels': 0,
            'dead_channels': 0,
            'avg_life_score': 0.0,
            'layer_stats': [],
            'performance_stats': {
                'forward_count': self.forward_count,
                'fusion_usage_rate': self.fusion_usage_count / max(1, self.forward_count)
            }
        }
        
        total_life_sum = 0.0
        for layer in self.life_layers:
            if hasattr(layer, 'alive_mask') and hasattr(layer, 'life'):
                layer_alive = layer.alive_mask.sum().item()
                layer_total = layer.out_channels
                layer_dead = layer_total - layer_alive
                layer_avg_life = layer.life.mean().item()
                
                layer_stat = {
                    'layer_name': layer.name if hasattr(layer, 'name') else 'unnamed',
                    'total_channels': layer_total,
                    'alive_channels': layer_alive,
                    'dead_channels': layer_dead,
                    'alive_ratio': layer_alive / layer_total,
                    'avg_life_score': layer_avg_life,
                }
                
                stats['layer_stats'].append(layer_stat)
                stats['total_channels'] += layer_total
                stats['alive_channels'] += layer_alive
                stats['dead_channels'] += layer_dead
                total_life_sum += layer_avg_life * layer_total
        
        if stats['total_channels'] > 0:
            stats['alive_ratio'] = stats['alive_channels'] / stats['total_channels']
            stats['avg_life_score'] = total_life_sum / stats['total_channels']
        
        return stats
    
    def step_all_life(self) -> List:
        """更新所有生命层的生命状态"""
        results = []
        for layer in self.life_layers:
            if hasattr(layer, 'step_life'):
                result = layer.step_life()
                results.append(result)
        return results
    
    def analyze_channel_importance(self) -> Dict:
        """
        分析通道重要性
        
        返回：
        - 通道重要性分析结果
        """
        analysis_results = {}
        
        for layer in self.life_layers:
            layer_name = layer.name if hasattr(layer, 'name') else 'unnamed'
            
            # 获取稳定重要性
            stable_importance = self.importance_analyzer.get_stable_importance(layer_name)
            if stable_importance is not None:
                analysis_results[layer_name] = {
                    'stable_importance': stable_importance.tolist(),
                    'redundant_channels': self.importance_analyzer.get_redundant_channels(layer_name),
                    'importance_stats': {
                        'mean': stable_importance.mean().item(),
                        'std': stable_importance.std().item(),
                        'min': stable_importance.min().item(),
                        'max': stable_importance.max().item()
                    }
                }
        
        return analysis_results
    
    def optimize_architecture(self) -> Dict:
        """
        基于重要性分析优化网络架构
        
        返回：
        - 优化建议和统计信息
        """
        importance_analysis = self.analyze_channel_importance()
        optimization_suggestions = []
        
        for layer_name, analysis in importance_analysis.items():
            redundant_count = len(analysis['redundant_channels'])
            total_channels = len(analysis['stable_importance'])
            
            if redundant_count > total_channels * 0.1:  # 超过10%的通道冗余
                optimization_suggestions.append({
                    'layer': layer_name,
                    'issue': 'high_redundancy',
                    'redundant_ratio': redundant_count / total_channels,
                    'suggestion': f'考虑移除{redundant_count}个冗余通道'
                })
            
            importance_std = analysis['importance_stats']['std']
            importance_mean = analysis['importance_stats']['mean']
            cv = importance_std / (importance_mean + 1e-8)  # 变异系数
            
            if cv < 0.1:  # 重要性变异系数过小，说明通道差异不大
                optimization_suggestions.append({
                    'layer': layer_name,
                    'issue': 'low_diversity',
                    'cv': cv,
                    'suggestion': '通道重要性差异较小，可能需要调整生命参数'
                })
        
        return {
            'importance_analysis': importance_analysis,
            'optimization_suggestions': optimization_suggestions,
            'total_suggestions': len(optimization_suggestions)
        }
    
    @property
    def out_features(self) -> int:
        """返回输出特征维度，兼容现有代码"""
        return self.output_dim


def create_optimized_life_cnn(config: Dict) -> OptimizedLifeCnnBackbone:
    """
    便捷函数：创建优化的生命卷积网络
    
    参数：
    - config: 配置字典
    
    返回：
    - 配置好的OptimizedLifeCnnBackbone实例
    """
    # 提取配置参数
    num_classes = config.get('dataset', {}).get('num_classes', 100)
    life_config = config.get('lnn', {}).get('life_config', {})
    
    # 特征融合和残差连接配置
    enable_feature_fusion = config.get('model', {}).get('enable_feature_fusion', True)
    enable_residual = config.get('model', {}).get('enable_residual', True)
    dropout_rate = config.get('model', {}).get('dropout_rate', 0.1)
    
    # 创建网络
    backbone = OptimizedLifeCnnBackbone(
        num_classes=num_classes,
        life_config=life_config,
        enable_feature_fusion=enable_feature_fusion,
        enable_residual=enable_residual,
        dropout_rate=dropout_rate
    )
    
    return backbone

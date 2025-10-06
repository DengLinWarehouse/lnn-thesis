# -*- coding: utf-8 -*-
"""
改进的层级插入位置查找器

解决"未找到合适的层级插入位置"问题的专用模块。
针对CIFAR-100和其他任务中层级进化策略失效的核心问题。

主要改进：
1. 更宽容的层类型处理 - 支持混合类型网络结构
2. 智能跳跃非关键层 - 自动处理激活函数、正则化层等
3. 降低插入阈值 - 提高插入成功率
4. 增强调试能力 - 详细的诊断信息

作者：Aether Code
创建日期：2025年9月30日
基于：层级插入失败问题的深度分析
"""

from typing import Dict, List, Optional, Any, Tuple, Union
import torch
import torch.nn as nn
import numpy as np
from dataclasses import dataclass

from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential


@dataclass
class InsertionCandidate:
    """插入候选位置信息"""
    position: int                             # 插入位置索引
    score: float                              # 插入得分
    prev_layer: Optional[nn.Module]           # 前一层
    next_layer: Optional[nn.Module]           # 后一层
    layer_type: str                           # 建议的新层类型
    layer_config: Dict[str, Any]              # 新层配置
    insertion_reason: str                     # 插入原因
    compatibility_level: str                  # 兼容性级别: "perfect", "good", "acceptable", "risky"
    debug_info: Dict[str, Any]               # 调试信息


class ImprovedInsertionFinder:
    """改进的插入位置查找器"""
    
    def __init__(self, 
                 min_insertion_score: float = 0.45,  # 提高阈值防止过度插入
                 enable_debug: bool = False,  # 默认关闭详细调试，提升日志效率
                 enable_summary: bool = True,  # 启用简洁摘要信息
                 allow_risky_insertions: bool = False,  # 禁用风险插入
                 max_network_depth: int = 20):
        """
        初始化改进的插入位置查找器
        
        参数:
            min_insertion_score: 最小插入分数阈值（提高到0.45防止过度插入）
            enable_debug: 是否启用详细调试信息
            allow_risky_insertions: 是否允许风险较高的插入
            max_network_depth: 最大网络深度限制
        """
        self.min_insertion_score = min_insertion_score
        self.enable_debug = enable_debug
        self.enable_summary = enable_summary
        self.allow_risky_insertions = allow_risky_insertions
        self.max_network_depth = max_network_depth
        
        # 统计信息
        self.search_statistics = {
            'total_searches': 0,
            'successful_searches': 0,
            'candidates_found': 0,
            'insertion_attempts': 0,
            'successful_insertions': 0
        }
        
        # 可插入的层类型组合
        self.compatible_layer_pairs = [
            # 完全兼容的组合
            (LifeLinear, LifeLinear),
            (LifeConv2d, LifeConv2d),
            # 跨类型兼容（需要适配层）
            (LifeConv2d, LifeLinear),  # 通过Flatten或AdaptiveAvgPool2d连接
        ]
        
        # 非关键层类型（可以跳过或处理的层）
        self.non_critical_layers = (
            nn.ReLU, nn.GELU, nn.Tanh, nn.Sigmoid, nn.LeakyReLU, nn.ELU,
            nn.Dropout, nn.Dropout2d,
            nn.BatchNorm1d, nn.BatchNorm2d, nn.LayerNorm,
            nn.MaxPool2d, nn.AvgPool2d, nn.AdaptiveAvgPool2d, nn.AdaptiveMaxPool2d,
            nn.Flatten,
            nn.Identity,
        )
    
    def find_insertion_candidates(self, 
                                network: nn.Module,
                                reasons: List[str],
                                layer_health_summary: Optional[Dict[int, Dict[str, float]]] = None) -> List[InsertionCandidate]:
        """
        寻找插入候选位置（改进版）
        
        参数:
            network: 目标网络
            reasons: 插入原因列表
            layer_health_summary: 层级健康状况摘要
        
        返回:
            插入候选位置列表
        """
        self.search_statistics['total_searches'] += 1
        candidates = []
        
        # 获取网络层列表
        layers = self._extract_network_layers(network)
        
        # 检查网络深度限制 - 静默返回，不输出重复的深度限制信息
        if len(layers) >= self.max_network_depth:
            return []
        
        # 寻找所有可能的插入位置
        for i in range(len(layers)):
            # 获取前后层的信息
            prev_layer, next_layer = self._get_adjacent_critical_layers(layers, i)
            
            if prev_layer is None and next_layer is None:
                continue  # 无法找到有效的相邻层
            
            # 评估插入可行性
            candidate = self._evaluate_insertion_position(
                position=i,
                prev_layer=prev_layer,
                next_layer=next_layer,
                reasons=reasons,
                layer_health_summary=layer_health_summary,
                all_layers=layers
            )
            
            if candidate and candidate.score >= self.min_insertion_score:
                candidates.append(candidate)
                # 移除详细的候选位置日志，减少输出噪音
        
        # 如果没有找到高分候选，但允许风险插入，则降低标准
        if not candidates and self.allow_risky_insertions:
            if self.enable_debug:
                print(f"    ⚠️ 未找到高分候选，尝试风险插入（阈值降低到0.05）...")
            
            for i in range(len(layers)):
                prev_layer, next_layer = self._get_adjacent_critical_layers(layers, i)
                
                if prev_layer is None and next_layer is None:
                    continue
                
                candidate = self._evaluate_insertion_position(
                    position=i,
                    prev_layer=prev_layer,
                    next_layer=next_layer,
                    reasons=reasons,
                    layer_health_summary=layer_health_summary,
                    all_layers=layers
                )
                
                if candidate and candidate.score >= 0.05:  # 极低阈值
                    candidate.compatibility_level = "risky"
                    candidates.append(candidate)
                    if self.enable_debug:
                        print(f"    ⚠️ 风险候选位置 {i}: {candidate.layer_type} (得分: {candidate.score:.3f})")
        
        # 更新统计信息
        if candidates:
            self.search_statistics['successful_searches'] += 1
            self.search_statistics['candidates_found'] += len(candidates)
        
        # 按得分排序
        candidates.sort(key=lambda x: x.score, reverse=True)
        
        # 只在成功找到候选时显示摘要，失败时完全静默
        if self.enable_summary and candidates and len(candidates) > 5:  # 只有找到较多候选时才显示
            print(f"[SUCCESS] 找到{len(candidates)}个候选位置, 最佳得分{candidates[0].score:.2f}")
        
        return candidates
    
    def _extract_network_layers(self, network: nn.Module) -> List[nn.Module]:
        """提取网络层列表"""
        if hasattr(network, 'layers'):
            return list(network.layers)
        elif hasattr(network, 'features') and hasattr(network, 'classifier'):
            # 处理像VGG这样的网络
            layers = []
            if hasattr(network.features, 'children'):
                layers.extend(list(network.features.children()))
            if hasattr(network.classifier, 'children'):
                layers.extend(list(network.classifier.children()))
            return layers
        else:
            return list(network.children())
    
    def _get_adjacent_critical_layers(self, layers: List[nn.Module], position: int) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
        """
        获取指定位置的相邻关键层（跳过非关键层）
        
        参数:
            layers: 网络层列表
            position: 目标位置
        
        返回:
            (前一个关键层, 后一个关键层)的元组
        """
        prev_layer = None
        next_layer = None
        
        # 向前查找关键层
        for i in range(position - 1, -1, -1):
            if self._is_critical_layer(layers[i]):
                prev_layer = layers[i]
                break
        
        # 向后查找关键层
        for i in range(position, len(layers)):
            if self._is_critical_layer(layers[i]):
                next_layer = layers[i]
                break
        
        return prev_layer, next_layer
    
    def _is_critical_layer(self, layer: nn.Module) -> bool:
        """判断是否为关键层（生命层或重要的非生命层）"""
        # 生命层始终是关键层
        if isinstance(layer, (LifeLinear, LifeConv2d)):
            return True
        
        # 重要的非生命层
        important_layers = (nn.Linear, nn.Conv2d, nn.Conv1d, nn.ConvTranspose2d)
        if isinstance(layer, important_layers):
            return True
        
        return False
    
    def _evaluate_insertion_position(self,
                                   position: int,
                                   prev_layer: Optional[nn.Module],
                                   next_layer: Optional[nn.Module],
                                   reasons: List[str],
                                   layer_health_summary: Optional[Dict[int, Dict[str, float]]],
                                   all_layers: List[nn.Module]) -> Optional[InsertionCandidate]:
        """
        评估指定位置的插入可行性
        
        参数:
            position: 插入位置
            prev_layer: 前一层
            next_layer: 后一层
            reasons: 插入原因
            layer_health_summary: 层级健康摘要
            all_layers: 所有层的列表
        
        返回:
            插入候选对象或None
        """
        if prev_layer is None or next_layer is None:
            return None
        
        # 计算基础得分
        base_score = 0.3  # 降低基础得分
        
        # 兼容性评估
        compatibility_score, compatibility_level, layer_type = self._assess_layer_compatibility(prev_layer, next_layer)
        
        # 健康状况加成
        health_bonus = self._calculate_health_bonus(position, layer_health_summary)
        
        # 原因加成
        reason_bonus = self._calculate_reason_bonus(reasons)
        
        # 位置加成（避免在网络开头或结尾插入）
        position_bonus = self._calculate_position_bonus(position, len(all_layers))
        
        # 网络结构合理性检查
        structure_penalty = self._calculate_structure_penalty(position, all_layers)
        
        # 计算最终得分
        final_score = base_score + compatibility_score + health_bonus + reason_bonus + position_bonus - structure_penalty
        final_score = min(1.0, max(0.0, final_score))
        
        # 生成层配置
        layer_config = self._generate_layer_config(prev_layer, next_layer, layer_type)
        
        # 生成调试信息
        debug_info = {
            'base_score': base_score,
            'compatibility_score': compatibility_score,
            'health_bonus': health_bonus,
            'reason_bonus': reason_bonus,
            'position_bonus': position_bonus,
            'prev_layer_type': type(prev_layer).__name__,
            'next_layer_type': type(next_layer).__name__,
            'suggested_layer_type': layer_type
        }
        
        return InsertionCandidate(
            position=position,
            score=final_score,
            prev_layer=prev_layer,
            next_layer=next_layer,
            layer_type=layer_type,
            layer_config=layer_config,
            insertion_reason=', '.join(reasons),
            compatibility_level=compatibility_level,
            debug_info=debug_info
        )
    
    def _assess_layer_compatibility(self, prev_layer: nn.Module, next_layer: nn.Module) -> Tuple[float, str, str]:
        """
        智能评估层兼容性和最适合的层类型
        
        返回:
            (兼容性得分, 兼容性级别, 建议的层类型)
        """
        # 情况1：Life层之间的直接兼容
        if isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeLinear):
            if hasattr(prev_layer, 'out_features') and hasattr(next_layer, 'in_features'):
                if prev_layer.out_features == next_layer.in_features:
                    return 0.4, "perfect", "LifeLinear"
                else:
                    return 0.3, "good", "LifeLinear"
            else:
                return 0.2, "acceptable", "LifeLinear"
        
        elif isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeConv2d):
            if hasattr(prev_layer, 'out_channels') and hasattr(next_layer, 'in_channels'):
                if prev_layer.out_channels == next_layer.in_channels:
                    return 0.4, "perfect", "LifeConv2d"
                else:
                    return 0.3, "good", "LifeConv2d"
            else:
                return 0.2, "acceptable", "LifeConv2d"
        
        # 情况2：跨类型Life层 - 智能选择过渡层
        elif isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeLinear):
            # 在卷积层和全连接层之间，优先考虑卷积层来保持特征提取能力
            return 0.35, "good", "LifeConv2d"
        
        elif isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeConv2d):
            # 全连接层到卷积层，选择全连接层更合适
            return 0.25, "acceptable", "LifeLinear"
        
        # 情况3：Life层与标准层的兼容性 - 智能推断
        elif isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, (nn.Linear, nn.Conv2d)):
            if isinstance(next_layer, nn.Conv2d):
                return 0.3, "good", "LifeConv2d"  # 保持卷积特性
            else:  # next_layer is nn.Linear
                return 0.3, "good", "LifeConv2d"  # 过渡层用卷积更好
        
        elif isinstance(prev_layer, (nn.Conv2d, nn.Linear)) and isinstance(next_layer, LifeConv2d):
            if isinstance(prev_layer, nn.Conv2d):
                return 0.3, "good", "LifeConv2d"  # 保持卷积特性
            else:  # prev_layer is nn.Linear  
                return 0.25, "acceptable", "LifeLinear"  # 全连接后继续全连接
        
        elif isinstance(prev_layer, LifeLinear) and isinstance(next_layer, (nn.Linear, nn.Conv2d)):
            if isinstance(next_layer, nn.Linear):
                return 0.3, "good", "LifeLinear"  # 保持全连接特性
            else:  # next_layer is nn.Conv2d
                return 0.25, "acceptable", "LifeLinear"  # 全连接到卷积
        
        elif isinstance(prev_layer, (nn.Conv2d, nn.Linear)) and isinstance(next_layer, LifeLinear):
            if isinstance(prev_layer, nn.Linear):
                return 0.3, "good", "LifeLinear"  # 保持全连接特性
            else:  # prev_layer is nn.Conv2d
                return 0.3, "good", "LifeConv2d"  # 保持卷积特性过渡
        
        # 情况4：标准层之间 - 基于网络架构智能选择
        elif isinstance(prev_layer, (nn.Conv2d, nn.Conv1d, nn.ConvTranspose2d)) or isinstance(next_layer, (nn.Conv2d, nn.Conv1d, nn.ConvTranspose2d)):
            return 0.25, "acceptable", "LifeConv2d"  # 卷积架构中插入卷积层
        
        elif isinstance(prev_layer, (nn.Linear,)) or isinstance(next_layer, (nn.Linear,)):
            return 0.25, "acceptable", "LifeLinear"  # 全连接架构中插入全连接层
        
        # 情况5：激活层或其他中间层 - 基于上下文推断
        else:
            # 智能推断：查看更广的上下文来决定层类型
            layer_type = self._infer_layer_type_from_context(prev_layer, next_layer)
            return 0.2, "acceptable", layer_type
    
    def _infer_layer_type_from_context(self, prev_layer: nn.Module, next_layer: nn.Module) -> str:
        """
        基于上下文智能推断最适合的层类型
        
        参数:
            prev_layer: 前一层
            next_layer: 后一层
        
        返回:
            建议的层类型："LifeConv2d" 或 "LifeLinear"
        """
        # 检查层的输入输出维度特征
        prev_has_spatial = self._has_spatial_dimensions(prev_layer)
        next_has_spatial = self._has_spatial_dimensions(next_layer)
        
        # 如果前后层都有空间维度，选择卷积层
        if prev_has_spatial and next_has_spatial:
            return "LifeConv2d"
        
        # 如果前后层都没有空间维度，选择全连接层  
        elif not prev_has_spatial and not next_has_spatial:
            return "LifeLinear"
        
        # 混合情况：根据网络的整体特征来决定
        # 对于图像分类任务，早期倾向于使用卷积，后期使用全连接
        else:
            # 简单启发式：如果任一层有空间特征，倾向于使用卷积层
            if prev_has_spatial or next_has_spatial:
                return "LifeConv2d"
            else:
                return "LifeLinear"
    
    def _has_spatial_dimensions(self, layer: nn.Module) -> bool:
        """
        判断层是否处理空间维度数据
        
        参数:
            layer: 要检查的层
        
        返回:
            True如果是空间维度层，否则False
        """
        # 明确的空间维度层
        spatial_layers = (
            nn.Conv2d, nn.Conv1d, nn.Conv3d, nn.ConvTranspose2d,
            LifeConv2d,
            nn.BatchNorm2d, nn.BatchNorm1d, nn.BatchNorm3d,
            nn.MaxPool2d, nn.MaxPool1d, nn.MaxPool3d,
            nn.AvgPool2d, nn.AvgPool1d, nn.AvgPool3d,
            nn.AdaptiveMaxPool2d, nn.AdaptiveAvgPool2d,
        )
        
        if isinstance(layer, spatial_layers):
            return True
        
        # 检查是否有空间维度相关的属性
        spatial_attrs = ['kernel_size', 'stride', 'padding', 'dilation', 
                        'out_channels', 'in_channels']
        
        for attr in spatial_attrs:
            if hasattr(layer, attr):
                return True
        
        return False
    
    def _calculate_health_bonus(self, position: int, layer_health_summary: Optional[Dict[int, Dict[str, float]]]) -> float:
        """计算健康状况加成"""
        if not layer_health_summary:
            return 0.1  # 默认小加成
        
        # 检查相邻层的健康状况
        prev_health = layer_health_summary.get(position - 1, {}).get('overall_health', 0.5)
        next_health = layer_health_summary.get(position, {}).get('overall_health', 0.5)
        
        # 如果相邻层健康状况差，插入新层的价值更高
        avg_health = (prev_health + next_health) / 2
        health_bonus = (1.0 - avg_health) * 0.2
        
        return health_bonus
    
    def _calculate_reason_bonus(self, reasons: List[str]) -> float:
        """计算插入原因加成"""
        bonus = 0.0
        
        reason_weights = {
            'performance_stagnation': 0.15,  # 性能停滞
            'gradient_anomaly': 0.2,         # 梯度异常
            'capacity_enhancement': 0.1,      # 容量增强
            'depth_optimization': 0.25,      # 深度优化
            'forced_insertion': 0.3,         # 强制插入
        }
        
        for reason in reasons:
            bonus += reason_weights.get(reason, 0.05)
        
        return min(bonus, 0.3)  # 最大加成限制
    
    def _calculate_position_bonus(self, position: int, total_layers: int) -> float:
        """计算位置加成（中间位置更适合插入）"""
        if total_layers <= 2:
            return 0.0
        
        # 避免在开头或结尾插入
        relative_position = position / total_layers
        
        if relative_position < 0.1 or relative_position > 0.9:
            return -0.1  # 开头或结尾位置减分
        elif 0.3 <= relative_position <= 0.7:
            return 0.1   # 中间位置加分
        else:
            return 0.0   # 其他位置无加成
    
    def _calculate_structure_penalty(self, position: int, all_layers: List[nn.Module]) -> float:
        """
        计算网络结构合理性惩罚
        
        目的：防止插入过多相同类型的层，保持网络结构合理性
        """
        penalty = 0.0
        
        # 检查周围层的类型分布
        window_size = min(10, len(all_layers))  # 检查窗口大小
        start_idx = max(0, position - window_size // 2)
        end_idx = min(len(all_layers), position + window_size // 2)
        
        # 统计窗口内的层类型
        layer_types = {}
        life_layers_count = 0
        activation_layers_count = 0
        
        for i in range(start_idx, end_idx):
            layer = all_layers[i]
            layer_type = type(layer).__name__
            layer_types[layer_type] = layer_types.get(layer_type, 0) + 1
            
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                life_layers_count += 1
            elif isinstance(layer, self.non_critical_layers):
                activation_layers_count += 1
        
        # 如果生命层过多而激活层过少，增加惩罚
        if life_layers_count > 0:
            activation_ratio = activation_layers_count / life_layers_count
            if activation_ratio < 0.3:  # 激活层占比过低
                penalty += 0.2
        
        # 如果连续的LifeLinear层过多，增加惩罚
        consecutive_life_layers = 0
        for i in range(max(0, position - 5), min(len(all_layers), position + 5)):
            if isinstance(all_layers[i], (LifeLinear, LifeConv2d)):
                consecutive_life_layers += 1
            else:
                consecutive_life_layers = 0
                break
        
        if consecutive_life_layers > 3:
            penalty += 0.3 * (consecutive_life_layers - 3)
        
        # 网络总深度惩罚
        current_depth = len(all_layers)
        if current_depth > 15:
            penalty += 0.1 * (current_depth - 15) / self.max_network_depth
        
        return min(penalty, 0.5)  # 最大惩罚限制
    
    def _generate_layer_config(self, prev_layer: nn.Module, next_layer: nn.Module, layer_type: str) -> Dict[str, Any]:
        """生成新层的配置"""
        config = {'layer_type': layer_type}
        
        if layer_type == "LifeLinear":
            # 确定输入和输出特征数
            if hasattr(prev_layer, 'out_features'):
                config['in_features'] = prev_layer.out_features
            elif hasattr(prev_layer, 'out_channels'):
                config['in_features'] = prev_layer.out_channels
            else:
                config['in_features'] = 128  # 默认值
            
            if hasattr(next_layer, 'in_features'):
                config['out_features'] = next_layer.in_features
            else:
                config['out_features'] = config['in_features']  # 保持维度
            
            config['bias'] = True
            config['life_init'] = 3.0
            
        elif layer_type == "LifeConv2d":
            # 确定输入和输出通道数
            if hasattr(prev_layer, 'out_channels'):
                config['in_channels'] = prev_layer.out_channels
            else:
                config['in_channels'] = 64  # 默认值
            
            if hasattr(next_layer, 'in_channels'):
                config['out_channels'] = next_layer.in_channels
            else:
                config['out_channels'] = config['in_channels']  # 保持通道数
            
            config['kernel_size'] = 3
            config['padding'] = 1
            config['bias'] = True
            config['life_init'] = 3.0
        
        return config
    
    def _diagnose_insertion_failure(self, network: nn.Module, layers: List[nn.Module], reasons: List[str]):
        """诊断插入失败的原因"""
        print(f"🔍 插入失败诊断:")
        print(f"    网络类型: {type(network).__name__}")
        print(f"    总层数: {len(layers)}")
        
        # 统计层类型
        layer_types = {}
        critical_layers = 0
        for i, layer in enumerate(layers):
            layer_type = type(layer).__name__
            layer_types[layer_type] = layer_types.get(layer_type, 0) + 1
            if self._is_critical_layer(layer):
                critical_layers += 1
        
        print(f"    层类型分布: {layer_types}")
        print(f"    关键层数量: {critical_layers}")
        print(f"    生命层数量: {sum(1 for layer in layers if isinstance(layer, (LifeLinear, LifeConv2d)))}")
        
        if critical_layers < 2:
            print(f"    ❌ 关键层数量不足，无法进行插入")
        
        # 检查相邻关键层
        print(f"    相邻关键层分析:")
        for i in range(len(layers)):
            prev_layer, next_layer = self._get_adjacent_critical_layers(layers, i)
            if prev_layer and next_layer:
                print(f"      位置 {i}: {type(prev_layer).__name__} -> {type(next_layer).__name__}")
    
    def get_statistics(self) -> Dict[str, Any]:
        """获取搜索统计信息"""
        return self.search_statistics.copy()
    
    def reset_statistics(self):
        """重置统计信息"""
        self.search_statistics = {
            'total_searches': 0,
            'successful_searches': 0,
            'candidates_found': 0,
            'insertion_attempts': 0,
            'successful_insertions': 0
        }

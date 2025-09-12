"""
层级依赖图管理模块

负责管理网络中层级之间的依赖关系和连接约束。
"""

from typing import List, Optional, Tuple
import torch
import torch.nn as nn

from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
from .config import LayerDynamicsConfig


class LayerDependencyGraph:
    """层级依赖关系图，管理层间连接和约束"""
    
    def __init__(self, network: LifeSequential):
        self.network = network
        self.dependency_matrix = self._build_dependency_matrix()
        self.critical_paths = self._identify_critical_paths()
    
    def _get_network_layers(self):
        """获取网络层列表，兼容不同的网络类型"""
        if hasattr(self.network, 'layers'):
            return self.network.layers
        elif hasattr(self.network, '_modules'):
            # 对于 nn.Sequential 类型，获取子模块列表
            return list(self.network.children())
        else:
            # 兜底方案：尝试作为 iterable
            return list(self.network)
    
    def _build_dependency_matrix(self) -> torch.Tensor:
        """构建层间依赖矩阵"""
        layers = self._get_network_layers()
        n_layers = len(layers)
        deps = torch.zeros(n_layers, n_layers, dtype=torch.bool)
        
        # 建立顺序连接
        for i in range(n_layers - 1):
            deps[i, i + 1] = True
        
        # 检测跳跃连接（如果实现了）
        for i, layer in enumerate(layers):
            if hasattr(layer, 'skip_connections'):
                for target_idx in layer.skip_connections:
                    if 0 <= target_idx < n_layers:
                        deps[i, target_idx] = True
        
        return deps
    
    def _identify_critical_paths(self) -> List[List[int]]:
        """识别关键路径"""
        layers = self._get_network_layers()
        n_layers = len(layers)
        if n_layers == 0:
            return []
        
        # 简单实现：从输入到输出的直接路径
        paths = []
        
        # 主路径：0 -> 1 -> 2 -> ... -> n-1
        if n_layers > 0:
            main_path = list(range(n_layers))
            paths.append(main_path)
        
        return paths
    
    def validate_removal(self, layer_idx: int) -> bool:
        """验证移除特定层是否会破坏关键路径"""
        layers = self._get_network_layers()
        n_layers = len(layers)
        
        # 检查基本约束
        if n_layers <= LayerDynamicsConfig.MIN_NETWORK_DEPTH:
            return False
        
        if layer_idx == 0 or layer_idx == n_layers - 1:
            return False  # 不能移除第一层或最后一层
        
        # 检查是否能建立跨层连接
        prev_layer_idx = self._find_prev_life_layer(layer_idx)
        next_layer_idx = self._find_next_life_layer(layer_idx)
        
        if prev_layer_idx is None or next_layer_idx is None:
            return False
        
        # 检查维度兼容性
        layers = self._get_network_layers()
        prev_layer = layers[prev_layer_idx]
        next_layer = layers[next_layer_idx]
        
        return self._check_dimension_compatibility(prev_layer, next_layer)
    
    def _find_prev_life_layer(self, layer_idx: int) -> Optional[int]:
        """找到前一个生命层"""
        layers = self._get_network_layers()
        for i in range(layer_idx - 1, -1, -1):
            layer = layers[i]
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                return i
        return None
    
    def _find_next_life_layer(self, layer_idx: int) -> Optional[int]:
        """找到后一个生命层"""
        layers = self._get_network_layers()
        for i in range(layer_idx + 1, len(layers)):
            layer = layers[i]
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                return i
        return None
    
    def _check_dimension_compatibility(self, layer1: nn.Module, layer2: nn.Module) -> bool:
        """检查两层之间的维度兼容性"""
        # 获取输出维度
        out_dim1 = None
        if isinstance(layer1, LifeLinear):
            out_dim1 = layer1.out_features
        elif isinstance(layer1, LifeConv2d):
            out_dim1 = layer1.out_channels
        
        # 获取输入维度
        in_dim2 = None
        if isinstance(layer2, LifeLinear):
            in_dim2 = layer2.in_features
        elif isinstance(layer2, LifeConv2d):
            in_dim2 = layer2.in_channels
        
        # 如果可以获取维度信息，检查兼容性
        if out_dim1 is not None and in_dim2 is not None:
            return out_dim1 == in_dim2
        
        # 如果无法确定，保守地返回True（允许动态适应）
        return True
    
    def suggest_insertion_points(self) -> List[Tuple[int, float]]:
        """建议新层插入位置及其得分"""
        candidates = []
        layers = self._get_network_layers()
        n_layers = len(layers)
        
        # 分析每个可能的插入点
        for i in range(1, n_layers):  # 不在开头或结尾插入
            score = self._score_insertion_point(i)
            if score > 0:
                candidates.append((i, score))
        
        # 按得分排序
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates
    
    def _score_insertion_point(self, position: int) -> float:
        """评估插入点的得分"""
        # 这里是简化的评分逻辑
        # 在实际实现中，应该考虑梯度流、激活分布等因素
        
        layers = self._get_network_layers()
        n_layers = len(layers)
        if position <= 0 or position >= n_layers:
            return 0.0
        
        # 优先在网络中间插入
        middle = n_layers // 2
        distance_from_middle = abs(position - middle)
        position_score = 1.0 / (1.0 + distance_from_middle)
        
        return position_score

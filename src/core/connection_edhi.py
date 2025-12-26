"""
连接级 EDHI (Effective Differentiation Health Index)
=====================================================

将神经元级的 EDHI 概念扩展到连接级剪枝/生长。

核心思想：
- 神经元级 EDHI：评估分裂后的子神经元是否有效分化
- 连接级 EDHI：评估新生长的连接是否发挥了作用

对于连接级进化，我们需要评估：
1. 新添加的连接是否对网络有贡献（Connection Utility）
2. 剪枝后网络是否保持功能（Pruning Safety）

创建日期: 2025-12-20
版本: v1.0
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Set
from dataclasses import dataclass, field
from collections import defaultdict
import math


@dataclass
class ConnectionGrowthRecord:
    """新生长连接的记录"""
    layer_idx: int
    connection_indices: Tuple  # (row, col) 或 (out_c, in_c, kh, kw)
    birth_step: int
    initial_weight: float
    current_importance: float = 0.0
    importance_history: List[float] = field(default_factory=list)
    is_alive: bool = True


class ConnectionEDHI:
    """
    连接级 EDHI 评估器
    
    评估新生长连接的有效性和贡献度。
    
    核心指标：
    1. Connection Utility Score (CUS)：连接的功能贡献度
       CUS = importance / mean_layer_importance
       
    2. Connection Differentiation Index (CDI)：连接的独特性
       衡量新连接是否与现有连接形成有意义的差异
       
    3. Effective CDI (ECDI)：综合有效性指标
       ECDI = CDI * UtilityGate(CUS)
    
    UtilityGate:
       当 CUS < 0.5 * mean 时开始惩罚
       UtilityGate = sigmoid((CUS - 0.5*mean) / (0.5*mean) * k)
    """
    
    def __init__(
        self, 
        warmup_steps: int = 100,
        utility_threshold: float = 0.5,
        sigmoid_k: float = 2.0
    ):
        """
        Args:
            warmup_steps: 新连接的预热期（期间不计算 UtilityGate）
            utility_threshold: 功能贡献阈值（相对于层平均）
            sigmoid_k: Sigmoid 斜率
        """
        self.warmup_steps = warmup_steps
        self.utility_threshold = utility_threshold
        self.sigmoid_k = sigmoid_k
        
        # 生长记录
        self.growth_records: Dict[int, List[ConnectionGrowthRecord]] = defaultdict(list)
        self.current_step = 0
        
        # 统计信息
        self.total_grown = 0
        self.total_survived = 0
        self.total_pruned_early = 0  # 在预热期结束前被剪枝
    
    def register_growth(
        self, 
        layer_idx: int, 
        new_indices: torch.Tensor,
        initial_weights: torch.Tensor
    ):
        """
        注册新生长的连接
        
        Args:
            layer_idx: 层索引
            new_indices: 新连接索引 [2, N] 或 [4, N]
            initial_weights: 初始权重值 [N]
        """
        num_new = new_indices.size(1)
        
        for i in range(num_new):
            if new_indices.size(0) == 2:
                indices = (new_indices[0, i].item(), new_indices[1, i].item())
            else:
                indices = tuple(new_indices[:, i].tolist())
            
            record = ConnectionGrowthRecord(
                layer_idx=layer_idx,
                connection_indices=indices,
                birth_step=self.current_step,
                initial_weight=initial_weights[i].item() if initial_weights is not None else 0.0
            )
            self.growth_records[layer_idx].append(record)
            self.total_grown += 1
    
    def update_importance(self, layer_idx: int, all_importance: torch.Tensor, edge_indices: torch.Tensor):
        """
        更新层中所有连接的重要性分数
        
        Args:
            layer_idx: 层索引
            all_importance: 所有连接的重要性 [num_connections]
            edge_indices: 连接索引 [2, num_connections] 或 [4, num_connections]
        """
        if layer_idx not in self.growth_records:
            return
        
        # 构建索引到重要性的映射
        importance_map = {}
        for i in range(edge_indices.size(1)):
            if edge_indices.size(0) == 2:
                key = (edge_indices[0, i].item(), edge_indices[1, i].item())
            else:
                key = tuple(edge_indices[:, i].tolist())
            importance_map[key] = all_importance[i].item()
        
        # 更新记录
        for record in self.growth_records[layer_idx]:
            if not record.is_alive:
                continue
            
            if record.connection_indices in importance_map:
                imp = importance_map[record.connection_indices]
                record.current_importance = imp
                record.importance_history.append(imp)
            else:
                # 连接已被剪枝
                record.is_alive = False
                age = self.current_step - record.birth_step
                if age < self.warmup_steps:
                    self.total_pruned_early += 1
    
    def step(self):
        """步进计数器"""
        self.current_step += 1
    
    def compute_edhi(
        self, 
        layer_idx: int, 
        layer_mean_importance: float
    ) -> Dict[Tuple, float]:
        """
        计算层中所有新生长连接的 EDHI
        
        Args:
            layer_idx: 层索引
            layer_mean_importance: 层的平均连接重要性
        
        Returns:
            连接索引到 EDHI 的映射
        """
        if layer_idx not in self.growth_records:
            return {}
        
        edhi_scores = {}
        
        for record in self.growth_records[layer_idx]:
            if not record.is_alive:
                continue
            
            age = self.current_step - record.birth_step
            
            # 计算 CDI (Connection Differentiation Index)
            # 基于重要性的变化趋势
            cdi = self._compute_cdi(record)
            
            # 计算 UtilityGate
            if age < self.warmup_steps:
                # 预热期：UtilityGate = 1.0
                utility_gate = 1.0
            else:
                utility_gate = self._compute_utility_gate(
                    record.current_importance, 
                    layer_mean_importance
                )
            
            # EDHI = CDI * UtilityGate
            edhi = cdi * utility_gate
            edhi_scores[record.connection_indices] = edhi
        
        return edhi_scores
    
    def _compute_cdi(self, record: ConnectionGrowthRecord) -> float:
        """
        计算连接分化指数 (CDI)
        
        基于重要性的变化趋势：
        - 如果重要性持续增长，说明连接正在被网络利用
        - 如果重要性停滞或下降，说明连接可能是冗余的
        """
        history = record.importance_history
        
        if len(history) < 2:
            return 1.0  # 数据不足，返回中性值
        
        # 计算趋势：后半段平均 vs 前半段平均
        mid = len(history) // 2
        first_half = sum(history[:mid]) / max(mid, 1)
        second_half = sum(history[mid:]) / max(len(history) - mid, 1)
        
        if first_half < 1e-8:
            # 如果前半段接近 0，只看后半段是否有增长
            if second_half > 1e-8:
                return 1.0  # 有增长
            else:
                return 0.5  # 始终为 0
        
        # 增长率
        growth_rate = (second_half - first_half) / first_half
        
        # 映射到 [0, 1]：使用 tanh
        cdi = 0.5 + 0.5 * math.tanh(growth_rate)
        
        return cdi
    
    def _compute_utility_gate(self, importance: float, mean_importance: float) -> float:
        """
        计算功能门控
        
        UtilityGate = sigmoid((importance - threshold) / threshold * k)
        
        当 importance < threshold 时，UtilityGate < 0.5
        当 importance > threshold 时，UtilityGate > 0.5
        """
        if mean_importance < 1e-8:
            return 1.0  # 避免除零
        
        threshold = self.utility_threshold * mean_importance
        normalized = (importance - threshold) / max(threshold, 1e-8)
        
        gate = 1.0 / (1.0 + math.exp(-self.sigmoid_k * normalized))
        
        return gate
    
    def get_survival_rate(self, layer_idx: Optional[int] = None) -> float:
        """
        获取连接存活率
        
        Args:
            layer_idx: 层索引（None 表示全局）
        
        Returns:
            存活率 (0-1)
        """
        if layer_idx is not None:
            records = self.growth_records.get(layer_idx, [])
        else:
            records = [r for recs in self.growth_records.values() for r in recs]
        
        if not records:
            return 1.0
        
        alive = sum(1 for r in records if r.is_alive)
        return alive / len(records)
    
    def get_edhi_statistics(self) -> Dict:
        """获取 EDHI 统计摘要"""
        all_edhi = []
        
        for layer_idx in self.growth_records:
            # 使用占位符平均重要性
            edhi_scores = self.compute_edhi(layer_idx, 0.1)
            all_edhi.extend(edhi_scores.values())
        
        if not all_edhi:
            return {
                'mean_edhi': 0.0,
                'min_edhi': 0.0,
                'max_edhi': 0.0,
                'survival_rate': 1.0,
                'total_grown': self.total_grown,
                'total_alive': sum(1 for recs in self.growth_records.values() for r in recs if r.is_alive),
                'pruned_early_rate': 0.0,
            }
        
        return {
            'mean_edhi': sum(all_edhi) / len(all_edhi),
            'min_edhi': min(all_edhi),
            'max_edhi': max(all_edhi),
            'survival_rate': self.get_survival_rate(),
            'total_grown': self.total_grown,
            'total_alive': sum(1 for recs in self.growth_records.values() for r in recs if r.is_alive),
            'pruned_early_rate': self.total_pruned_early / max(self.total_grown, 1),
        }
    
    def should_prune_connection(
        self, 
        layer_idx: int, 
        connection_indices: Tuple,
        edhi_threshold: float = 0.3
    ) -> bool:
        """
        判断连接是否应该被剪枝（基于 EDHI）
        
        Args:
            layer_idx: 层索引
            connection_indices: 连接索引
            edhi_threshold: EDHI 阈值
        
        Returns:
            True 表示应该剪枝
        """
        if layer_idx not in self.growth_records:
            return False
        
        for record in self.growth_records[layer_idx]:
            if record.connection_indices == connection_indices and record.is_alive:
                age = self.current_step - record.birth_step
                
                # 预热期不剪枝
                if age < self.warmup_steps:
                    return False
                
                # 计算 EDHI（使用简化版本）
                cdi = self._compute_cdi(record)
                
                return cdi < edhi_threshold
        
        return False
    
    def reset(self):
        """重置所有记录"""
        self.growth_records.clear()
        self.current_step = 0
        self.total_grown = 0
        self.total_survived = 0
        self.total_pruned_early = 0


class ConnectionEDHITracker:
    """
    连接级 EDHI 追踪器
    
    集成到训练循环中，自动追踪生长连接的健康状况。
    """
    
    def __init__(
        self, 
        model: nn.Module,
        warmup_steps: int = 100,
        check_interval: int = 50
    ):
        """
        Args:
            model: 模型
            warmup_steps: 预热步数
            check_interval: 检查间隔
        """
        self.model = model
        self.edhi = ConnectionEDHI(warmup_steps=warmup_steps)
        self.check_interval = check_interval
        
        # 发现稀疏层
        self.sparse_layers: List[nn.Module] = []
        self.layer_names: Dict[nn.Module, str] = {}
        self._discover_layers()
    
    def _discover_layers(self):
        """发现稀疏层"""
        from src.core.sparse_life_linear import SparseLifeLinear
        from src.core.sparse_life_conv import SparseLifeConv2d
        
        for name, module in self.model.named_modules():
            if isinstance(module, (SparseLifeLinear, SparseLifeConv2d)):
                self.sparse_layers.append(module)
                self.layer_names[module] = name
    
    def on_growth(self, layer_idx: int, new_indices: torch.Tensor, initial_weights: torch.Tensor):
        """
        生长事件回调
        
        Args:
            layer_idx: 层索引
            new_indices: 新连接索引
            initial_weights: 初始权重
        """
        self.edhi.register_growth(layer_idx, new_indices, initial_weights)
    
    def on_step(self):
        """
        步进回调（每个训练步调用）
        """
        self.edhi.step()
        
        # 定期更新重要性
        if self.edhi.current_step % self.check_interval == 0:
            self._update_all_importance()
    
    def _update_all_importance(self):
        """更新所有层的连接重要性"""
        from src.core.sparse_life_linear import SparseLifeLinear
        from src.core.sparse_life_conv import SparseLifeConv2d
        
        for i, layer in enumerate(self.sparse_layers):
            if isinstance(layer, SparseLifeLinear):
                importance = layer.connection_importance
                indices = layer.edge_indices
            elif isinstance(layer, SparseLifeConv2d):
                importance = layer.connection_importance
                indices = layer.connection_indices
            else:
                continue
            
            if importance is not None and indices is not None:
                self.edhi.update_importance(i, importance, indices)
    
    def get_unhealthy_connections(
        self, 
        edhi_threshold: float = 0.3
    ) -> Dict[str, List[Tuple]]:
        """
        获取不健康的连接（可能需要剪枝）
        
        Returns:
            层名到不健康连接列表的映射
        """
        unhealthy = {}
        
        for i, layer in enumerate(self.sparse_layers):
            layer_name = self.layer_names[layer]
            
            if hasattr(layer, 'connection_importance'):
                mean_imp = layer.connection_importance.mean().item()
            else:
                mean_imp = 0.1
            
            edhi_scores = self.edhi.compute_edhi(i, mean_imp)
            
            bad_connections = [
                idx for idx, score in edhi_scores.items()
                if score < edhi_threshold
            ]
            
            if bad_connections:
                unhealthy[layer_name] = bad_connections
        
        return unhealthy
    
    def get_summary(self) -> Dict:
        """获取追踪摘要"""
        stats = self.edhi.get_edhi_statistics()
        stats['num_layers'] = len(self.sparse_layers)
        return stats


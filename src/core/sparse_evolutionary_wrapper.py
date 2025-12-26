"""
SparseEvolutionaryWrapper - 稀疏进化包装器
==========================================

管理多个 SparseLifeLinear 层的级联同步，
当神经元死亡时自动调整下游层的输入维度。

核心功能：
1. 层间依赖管理 (chain_map)
2. 全局连接级剪枝
3. 级联同步（神经元死亡传播）
4. 连接级生长

创建日期: 2025-12-16
版本: v1.0
"""

import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import List, Dict, Optional, Union, Tuple

from src.core.sparse_life_linear import SparseLifeLinear
from src.core.connection_importance import ConnectionImportanceEvaluator


class SparseEvolutionaryWrapper:
    """
    稀疏进化包装器 - 管理多层 SparseLifeLinear 的级联同步
    
    核心职责：
    1. 管理层间依赖关系 (chain_map)
    2. 协调全局剪枝/生长操作
    3. 当神经元死亡时，自动同步下游层的输入维度
    
    使用示例：
    ```python
    wrapper = SparseEvolutionaryWrapper(optimizer, model)
    wrapper.chain_layers(model.fc1, model.fc2)  # fc1 -> fc2
    wrapper.attach_hooks()
    
    # 训练循环中
    wrapper.evolve(prune_ratio=0.1, grow_ratio=0.3)
    ```
    """
    
    def __init__(self, optimizer: Optimizer, model: nn.Module, 
                 importance_beta: float = 0.99):
        """
        Args:
            optimizer: 优化器
            model: 包含 SparseLifeLinear 层的模型
            importance_beta: 重要性 EMA 系数
        """
        self.optimizer = optimizer
        self.model = model
        self.importance_beta = importance_beta
        
        # 自动发现所有 SparseLifeLinear 层
        self.sparse_layers: List[SparseLifeLinear] = []
        self.evaluators: Dict[SparseLifeLinear, ConnectionImportanceEvaluator] = {}
        
        # 层间依赖：prev_layer -> [next_layers]
        self.chain_map: Dict[SparseLifeLinear, List[nn.Module]] = {}
        
        # 普通 Linear 层的适配（用于处理 Sparse -> Dense 的级联）
        self.dense_successors: Dict[SparseLifeLinear, List[nn.Linear]] = {}
        
        self._discover_layers(model)
        
        # 统计
        self.total_pruned_connections = 0
        self.total_grown_connections = 0
        self.total_pruned_neurons = 0
        self.evolution_history = []
        
    def _discover_layers(self, model: nn.Module):
        """递归发现所有 SparseLifeLinear 层"""
        for name, module in model.named_modules():
            if isinstance(module, SparseLifeLinear):
                self.sparse_layers.append(module)
                self.evaluators[module] = ConnectionImportanceEvaluator(
                    module, beta=self.importance_beta
                )
    
    def chain_layers(self, prev_layer: SparseLifeLinear, 
                     next_layer: Union[SparseLifeLinear, nn.Linear]):
        """
        建立层间依赖关系
        
        当 prev_layer 的神经元死亡时，自动调整 next_layer 的输入维度。
        
        Args:
            prev_layer: 前一层（SparseLifeLinear）
            next_layer: 后一层（SparseLifeLinear 或 nn.Linear）
        """
        if prev_layer not in self.chain_map:
            self.chain_map[prev_layer] = []
        
        if next_layer not in self.chain_map[prev_layer]:
            self.chain_map[prev_layer].append(next_layer)
        
        # 区分稀疏和稠密后继
        if isinstance(next_layer, nn.Linear) and not isinstance(next_layer, SparseLifeLinear):
            if prev_layer not in self.dense_successors:
                self.dense_successors[prev_layer] = []
            if next_layer not in self.dense_successors[prev_layer]:
                self.dense_successors[prev_layer].append(next_layer)
    
    def attach_hooks(self):
        """挂载所有评估器的梯度钩子"""
        for evaluator in self.evaluators.values():
            evaluator.attach()
    
    def detach_hooks(self):
        """移除所有评估器的梯度钩子"""
        for evaluator in self.evaluators.values():
            evaluator.detach()
    
    def reset_importance(self):
        """重置所有层的重要性分数"""
        for evaluator in self.evaluators.values():
            evaluator.reset()
    
    @torch.no_grad()
    def evolve(self, prune_ratio: float = 0.1, grow_ratio: float = 0.3,
               enable_neuron_death: bool = True) -> Dict:
        """
        执行一次全局进化操作
        
        流程：
        1. 对每层执行连接级剪枝
        2. 检测并删除死亡神经元
        3. 级联同步下游层
        4. 对每层执行连接级生长
        
        Args:
            prune_ratio: 剪枝比例
            grow_ratio: 生长比例（相对于剪枝数量）
            enable_neuron_death: 是否启用神经元死亡删除
            
        Returns:
            进化统计信息
        """
        stats = {
            'total_pruned_connections': 0,
            'total_grown_connections': 0,
            'total_pruned_neurons': 0,
            'layer_stats': [],
        }
        
        # 按顺序处理每一层（确保级联正确传播）
        for layer in self.sparse_layers:
            layer_stat = self._evolve_layer(
                layer, prune_ratio, grow_ratio, enable_neuron_death
            )
            stats['layer_stats'].append(layer_stat)
            stats['total_pruned_connections'] += layer_stat['pruned_connections']
            stats['total_grown_connections'] += layer_stat['grown_connections']
            stats['total_pruned_neurons'] += layer_stat['pruned_neurons']
        
        self.total_pruned_connections += stats['total_pruned_connections']
        self.total_grown_connections += stats['total_grown_connections']
        self.total_pruned_neurons += stats['total_pruned_neurons']
        
        self.evolution_history.append(stats)
        
        return stats
    
    def _evolve_layer(self, layer: SparseLifeLinear, 
                      prune_ratio: float, grow_ratio: float,
                      enable_neuron_death: bool) -> Dict:
        """对单个层执行进化"""
        stat = {
            'layer': layer,
            'before_connections': layer.num_connections,
            'before_out_features': layer.out_features,
            'pruned_connections': 0,
            'grown_connections': 0,
            'pruned_neurons': 0,
        }
        
        # 1. 连接级剪枝
        if prune_ratio > 0:
            keep_mask = layer.get_pruning_candidates(prune_ratio)
            num_pruned = layer.prune_connections(self.optimizer, keep_mask)
            stat['pruned_connections'] = num_pruned
            
            # 重置评估器
            if layer in self.evaluators:
                self.evaluators[layer].reset()
        
        # 2. 检测并删除死亡神经元（如果启用）
        if enable_neuron_death:
            dead_count, alive_indices = layer.prune_dead_neurons_with_callback(self.optimizer)
            stat['pruned_neurons'] = dead_count
            
            # 3. 级联同步下游层
            if dead_count > 0 and alive_indices is not None:
                self._cascade_sync(layer, alive_indices)
        
        # 4. 连接级生长
        if grow_ratio > 0 and stat['pruned_connections'] > 0:
            num_grow = int(stat['pruned_connections'] * grow_ratio)
            if num_grow > 0:
                new_edges = layer.get_growth_candidates(num_grow)
                num_grown = layer.grow_connections(self.optimizer, new_edges)
                stat['grown_connections'] = num_grown
                
                # 重置评估器
                if layer in self.evaluators:
                    self.evaluators[layer].reset()
        
        stat['after_connections'] = layer.num_connections
        stat['after_out_features'] = layer.out_features
        
        return stat
    
    def _cascade_sync(self, layer: SparseLifeLinear, alive_indices: torch.Tensor):
        """
        级联同步：当 layer 的神经元被删除后，同步下游层的输入维度
        
        Args:
            layer: 发生神经元删除的层
            alive_indices: 存活神经元的索引
        """
        if layer not in self.chain_map:
            return
        
        successors = self.chain_map[layer]
        
        for next_layer in successors:
            if isinstance(next_layer, SparseLifeLinear):
                # SparseLifeLinear: 使用 prune_in_dim
                removed = next_layer.prune_in_dim(self.optimizer, alive_indices)
                print(f"  [级联] SparseLifeLinear 输入维度同步: 删除 {removed} 个连接")
                
                # 重置该层的评估器
                if next_layer in self.evaluators:
                    self.evaluators[next_layer].reset()
                    
            elif isinstance(next_layer, nn.Linear):
                # 普通 nn.Linear: 需要切片权重矩阵
                self._sync_dense_layer(next_layer, alive_indices)
    
    def _sync_dense_layer(self, layer: nn.Linear, keep_indices: torch.Tensor):
        """
        同步普通 Dense 层的输入维度
        
        当上游 SparseLifeLinear 的神经元被删除时，
        需要切片 Dense 层的权重矩阵的列。
        """
        device = layer.weight.device
        keep_indices = keep_indices.to(device)
        
        old_weight = layer.weight
        old_in_features = layer.in_features
        
        # 切片权重矩阵的列（输入维度）
        # weight: [out_features, in_features] -> [out_features, new_in_features]
        new_weight_data = old_weight.data[:, keep_indices].clone()
        
        # 更新层
        layer.in_features = keep_indices.numel()
        layer.weight = nn.Parameter(new_weight_data)
        
        # 迁移优化器状态
        self._migrate_dense_optimizer_state(
            self.optimizer, old_weight, layer.weight, keep_indices, dim=1
        )
        
        print(f"  [级联] Dense 层输入维度同步: {old_in_features} -> {layer.in_features}")
    
    def _migrate_dense_optimizer_state(self, optimizer: Optimizer,
                                        old_param: nn.Parameter,
                                        new_param: nn.Parameter,
                                        keep_indices: torch.Tensor,
                                        dim: int):
        """迁移 Dense 层的优化器状态"""
        # 替换参数引用
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_param:
                    group['params'][i] = new_param
                    break
        
        if old_param not in optimizer.state:
            return
        
        old_state = optimizer.state[old_param]
        new_state = {}
        
        for key, val in old_state.items():
            if isinstance(val, torch.Tensor):
                if val.dim() == 0:
                    new_state[key] = val.clone()
                elif val.shape == old_param.shape:
                    # 切片对应维度
                    new_state[key] = val.index_select(dim, keep_indices).clone()
                else:
                    new_state[key] = val.clone()
            else:
                new_state[key] = val
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    def get_summary(self) -> Dict:
        """获取进化总结"""
        total_connections = sum(l.num_connections for l in self.sparse_layers)
        total_params = sum(l.num_connections + (l.out_features if l.bias is not None else 0) 
                          for l in self.sparse_layers)
        
        return {
            'num_sparse_layers': len(self.sparse_layers),
            'total_connections': total_connections,
            'total_params': total_params,
            'total_pruned_connections': self.total_pruned_connections,
            'total_grown_connections': self.total_grown_connections,
            'total_pruned_neurons': self.total_pruned_neurons,
            'net_connection_change': self.total_grown_connections - self.total_pruned_connections,
            'evolution_steps': len(self.evolution_history),
            'layer_details': [
                {
                    'in_features': l.in_features,
                    'out_features': l.out_features,
                    'connections': l.num_connections,
                    'sparsity': l.sparsity,
                }
                for l in self.sparse_layers
            ],
        }
    
    def print_status(self):
        """打印当前状态"""
        print("\n" + "="*50)
        print("SparseEvolutionaryWrapper 状态")
        print("="*50)
        
        for i, layer in enumerate(self.sparse_layers):
            print(f"Layer {i}: in={layer.in_features}, out={layer.out_features}, "
                  f"conn={layer.num_connections}, sparsity={layer.sparsity:.1%}")
        
        print(f"\n总剪枝连接: {self.total_pruned_connections}")
        print(f"总生长连接: {self.total_grown_connections}")
        print(f"总删除神经元: {self.total_pruned_neurons}")
        print("="*50)


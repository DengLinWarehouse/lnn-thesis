import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import List, Dict, Union, Tuple, Optional
import numpy as np

# 导入我们定义好的组件
from src.core.life_linear import LifeLinear
from src.core.life_conv import LifeConv2d
from src.core.life_batchnorm import LifeBatchNorm2d
from src.utils.fisher import FisherImportanceEvaluator

# 导入稀疏组件（连接级剪枝）
try:
    from src.core.sparse_life_linear import SparseLifeLinear
    from src.core.sparse_life_conv import SparseLifeConv2d, ConvConnectionImportanceEvaluator
    from src.core.connection_importance import ConnectionImportanceEvaluator
    from src.core.sparse_life_batchnorm import SparseLifeBatchNorm2d
    from src.core.sparse_life_adapter import SparseLifeAdapter
    SPARSE_AVAILABLE = True
except ImportError:
    SPARSE_AVAILABLE = False
    SparseLifeLinear = None
    SparseLifeConv2d = None
    ConnectionImportanceEvaluator = None
    ConvConnectionImportanceEvaluator = None
    SparseLifeBatchNorm2d = None
    SparseLifeAdapter = None


class EvolutionaryOptimizerWrapper:
    """
    进化优化器包装器 (The Evolutionary Brain).
    
    v2.3 Update:
    - 引入参数上限 (Hard Cap) 防止无限生长
    - 引入最小剪枝率 (Min Prune Rate) 强制新陈代谢
    """
    
    def __init__(self, optimizer: Optimizer, model: nn.Module, fisher_beta: float = 0.99):
        self.optimizer = optimizer
        self.model = model
        
        # 自动发现所有的 Life Layer (Master layers)
        # 支持神经元级剪枝 (LifeLinear, LifeConv2d) 和连接级剪枝 (SparseLifeLinear)
        self.life_layers: List[Union[LifeLinear, LifeConv2d]] = []
        self.sparse_layers: List = []  # SparseLifeLinear 层
        self.evaluators: Dict[nn.Module, FisherImportanceEvaluator] = {}
        self.connection_evaluators: Dict = {}  # 连接级重要性评估器
        
        # Dependency Maps
        self.chain_map: Dict[nn.Module, List[nn.Module]] = {}   
        self.bn_map: Dict[nn.Module, nn.Module] = {}  # LifeBatchNorm2d or SparseLifeBatchNorm2d
        self.adapter_map: Dict[nn.Module, nn.Module] = {}  # LifeAdapter or SparseLifeAdapter
        self.sparse_bn_map: Dict[nn.Module, nn.Module] = {}  # SparseLifeConv2d -> SparseLifeBatchNorm2d
        self.sparse_adapter_map: Dict[nn.Module, nn.Module] = {}  # SparseLifeConv2d -> SparseLifeAdapter 
        
        self.mitosis_tracker = None
        
        # 连接级剪枝统计
        self.total_pruned_connections = 0
        self.total_grown_connections = 0
        self.total_pruned_neurons = 0
        
        self._register_layers(model, fisher_beta)

    def set_mitosis_tracker(self, tracker):
        """设置有丝分裂追踪器"""
        self.mitosis_tracker = tracker
        
    def _register_layers(self, model: nn.Module, beta: float):
        """递归查找并注册所有 Life Master 层（包括稀疏层）"""
        for name, module in model.named_modules():
            # 神经元级剪枝层
            if isinstance(module, (LifeLinear, LifeConv2d)):
                self.life_layers.append(module)
                self.evaluators[module] = FisherImportanceEvaluator(module, beta=beta)
            # 连接级剪枝层 - SparseLifeLinear
            elif SPARSE_AVAILABLE and isinstance(module, SparseLifeLinear):
                self.sparse_layers.append(module)
                self.connection_evaluators[module] = ConnectionImportanceEvaluator(module, beta=beta)
            # 连接级剪枝层 - SparseLifeConv2d
            elif SPARSE_AVAILABLE and SparseLifeConv2d is not None and isinstance(module, SparseLifeConv2d):
                self.sparse_layers.append(module)
                self.connection_evaluators[module] = ConvConnectionImportanceEvaluator(module, beta=beta)
    
    def chain_layers(self, prev_layer: nn.Module, next_layer: nn.Module):
        """Master -> Successor (Input Sync) - Supports One-to-Many"""
        if prev_layer not in self.chain_map:
            self.chain_map[prev_layer] = []
        if next_layer not in self.chain_map[prev_layer]:
            self.chain_map[prev_layer].append(next_layer)
        
    def register_bn(self, layer: nn.Module, bn: LifeBatchNorm2d):
        """Master -> BN (BN Sync)"""
        self.bn_map[layer] = bn
        
    def register_adapter(self, layer: nn.Module, adapter: nn.Module):
        """Master -> Adapter (Output Sync)"""
        self.adapter_map[layer] = adapter
        # Critical: If adapter has internal Life layers, remove them from independent evolution list
        if hasattr(adapter, 'projection') and isinstance(adapter.projection, LifeConv2d):
            if adapter.projection in self.life_layers:
                self.life_layers.remove(adapter.projection)
                if adapter.projection in self.evaluators:
                    del self.evaluators[adapter.projection]
    
    def register_sparse_bn(self, layer: nn.Module, bn: nn.Module):
        """
        SparseLifeConv2d -> SparseLifeBatchNorm2d (BN Sync for Connection-level)
        
        当 SparseLifeConv2d 的死亡滤波器被删除时，同步 BN 通道。
        """
        if not SPARSE_AVAILABLE:
            print("[Warning] Sparse components not available, skipping sparse BN registration")
            return
        self.sparse_bn_map[layer] = bn
    
    def register_sparse_adapter(self, layer: nn.Module, adapter: nn.Module):
        """
        SparseLifeConv2d -> SparseLifeAdapter (Adapter Sync for Connection-level)
        
        当 SparseLifeConv2d 的输出通道变化时，同步 Adapter。
        """
        if not SPARSE_AVAILABLE:
            print("[Warning] Sparse components not available, skipping sparse adapter registration")
            return
        self.sparse_adapter_map[layer] = adapter
        # Remove adapter's internal projection from independent sparse layers list
        if hasattr(adapter, 'projection') and isinstance(adapter.projection, SparseLifeConv2d):
            if adapter.projection in self.sparse_layers:
                self.sparse_layers.remove(adapter.projection)
                if adapter.projection in self.connection_evaluators:
                    del self.connection_evaluators[adapter.projection]
                
    def zero_grad(self):
        self.optimizer.zero_grad()
        
    def step(self):
        self.optimizer.step()
        
    def attach_hooks(self):
        """挂载所有评估器的梯度钩子"""
        for evaluator in self.evaluators.values():
            evaluator.attach()
        # 连接级评估器
        for evaluator in self.connection_evaluators.values():
            evaluator.attach()
            
    def detach_hooks(self):
        """移除所有评估器的梯度钩子"""
        for evaluator in self.evaluators.values():
            evaluator.detach()
        # 连接级评估器
        for evaluator in self.connection_evaluators.values():
            evaluator.detach()
            
    def reset_fisher_stats(self):
        """重置所有评估器的统计信息"""
        for evaluator in self.evaluators.values():
            evaluator.reset()
        # 连接级评估器
        for evaluator in self.connection_evaluators.values():
            evaluator.reset()

        
    def _offload_to_cpu(self):
        """
        [Memory Optimization] Move model and optimizer to CPU to prevent VRAM fragmentation.
        This forces a complete reallocation when moving back to GPU.
        """
        # Check current device
        try:
            param = next(self.model.parameters())
            self._original_device = param.device
        except StopIteration:
            self._original_device = torch.device('cpu')
            
        if self._original_device.type == 'cpu':
            return # No need to offload
            
        print(f"[OptimizerWrapper] Offloading to CPU for surgery (Defragmentation)...")
        
        # 1. Move Model
        self.model.cpu()
        
        # 2. Move Optimizer States
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.cpu()
        
        torch.cuda.empty_cache()

    def _restore_to_device(self):
        """Restore model and optimizer to original device"""
        if not hasattr(self, '_original_device') or self._original_device.type == 'cpu':
            return

        print(f"[OptimizerWrapper] Restoring to {self._original_device}...")
        
        # 1. Move Model
        self.model.to(self._original_device)
        
        # 2. Move Optimizer States
        for state in self.optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(self._original_device)

    def prune_global(self, prune_ratio: float = 0.1) -> Dict[str, int]:
        if prune_ratio <= 0:
            return {'total_pruned': 0}
            
        # [Memory Optimization] Offload to CPU
        # [Disable for Stability] Windows 上频繁迁移可能导致崩溃
        # self._offload_to_cpu()
        
        total_pruned = 0
        layer_stats = {}
        
        try:
            # 1. Collect Scores
            all_scores = []
            layer_score_map = {}
            
            for layer in self.life_layers:
                if hasattr(layer, 'out_features') and layer.out_features <= 1: continue
                if hasattr(layer, 'out_channels') and layer.out_channels <= 1: continue
                
                raw_score = self.evaluators[layer].get_score()
                norm = torch.norm(raw_score) + 1e-8
                normalized_score = raw_score / norm
                
                # [Fix] Add tiny noise to break ties (0.031250 deadlock)
                noise = torch.rand_like(normalized_score) * 1e-7
                normalized_score += noise
                
                layer_score_map[layer] = normalized_score
                all_scores.append(normalized_score)
            
            if not all_scores: 
                # self._restore_to_device()
                return {'total_pruned': 0}
        
            flat_scores = torch.cat(all_scores)
            k = int(flat_scores.numel() * prune_ratio)
            
            if k == 0: 
                # self._restore_to_device()
                return {'total_pruned': 0}
            
            threshold_value = torch.topk(flat_scores, k, largest=False).values.max()
            
            for i, layer in enumerate(self.life_layers):
                if layer not in layer_score_map: continue
                
                scores = layer_score_map[layer]
                # [Fix] 使用 <= 而不是 < 来确保正确剪枝
                to_remove_mask = scores <= threshold_value
                indices_to_remove = torch.nonzero(to_remove_mask).squeeze(1)
                
                current_size = layer.out_features if isinstance(layer, LifeLinear) else layer.out_channels
                
                # 转换为保留索引（keep_indices）
                all_indices = torch.arange(current_size, device=scores.device)
                keep_mask = ~to_remove_mask
                keep_indices = all_indices[keep_mask]
                
                # Hard Constraint: Always keep at least 1 neuron
                if keep_indices.numel() == 0:
                    best_idx = torch.argmax(scores)
                    keep_indices = best_idx.unsqueeze(0)
    
                # 只有当实际需要剪枝时才执行（保留数量 < 当前数量）
                if keep_indices.numel() < current_size:
                    # 1. Prune Master (Self)
                    if isinstance(layer, LifeConv2d):
                        layer.prune_out_channels(self.optimizer, keep_indices)
                    else:
                        layer.prune_out_dim(self.optimizer, keep_indices)
                    self.evaluators[layer].reset()
                    
                    # 2. Sync BN
                    if layer in self.bn_map:
                        bn = self.bn_map[layer]
                        bn.prune_channels(keep_indices, self.optimizer)

                    # 3. Sync Adapter (Output Dim)
                    if layer in self.adapter_map:
                        adapter = self.adapter_map[layer]
                        if hasattr(adapter, 'sync_prune_output'):
                            adapter.sync_prune_output(self.optimizer, keep_indices)
                    
                    # 4. Sync Successors (Input Dim)
                    if layer in self.chain_map:
                        successors = self.chain_map[layer]
                        for next_layer in successors:
                            if isinstance(next_layer, LifeConv2d):
                                next_layer.prune_in_channels(self.optimizer, keep_indices)
                            elif isinstance(next_layer, LifeLinear):
                                next_layer.prune_in_dim(self.optimizer, keep_indices)
                            elif SPARSE_AVAILABLE and isinstance(next_layer, SparseLifeLinear):
                                # 稀疏层的输入维度同步
                                next_layer.prune_in_dim(self.optimizer, keep_indices)
                                if next_layer in self.connection_evaluators:
                                    self.connection_evaluators[next_layer].reset()
                            elif SPARSE_AVAILABLE and SparseLifeConv2d is not None and isinstance(next_layer, SparseLifeConv2d):
                                next_layer.prune_in_channels(self.optimizer, keep_indices)
                                if next_layer in self.connection_evaluators:
                                    self.connection_evaluators[next_layer].reset()
                    
                    # [Bug Fix] 统计剪枝数量 - 移到 chain_map 块外
                    pruned_count = current_size - keep_indices.numel()
                    total_pruned += pruned_count
                    
                    if pruned_count > 0:
                        layer_stats[f'layer_{i}'] = pruned_count
                    
        except Exception as e:
            print(f"[OptimizerWrapper] Error during pruning: {e}")
            raise e
        finally:
            # Always restore
            # self._restore_to_device()
            torch.cuda.empty_cache()
            
        return {'total_pruned': total_pruned, 'layer_details': layer_stats}

    def grow_global(self, grow_ratio: float = 0.1, max_neurons: int = 1000) -> Dict[str, int]:
        """
        Global Growth with Hard Cap
        """
        if grow_ratio <= 0: return {'total_grown': 0}
        
        # [Memory Optimization] Offload to CPU
        # [Disable for Stability]
        # self._offload_to_cpu()
            
        total_grown = 0
        layer_stats = {}
        
        try:
            for i, layer in enumerate(self.life_layers):
                n_current = layer.out_features if isinstance(layer, LifeLinear) else layer.out_channels
                
                # Hard Cap Check
                if n_current >= max_neurons:
                    continue
                    
                n_new = int(n_current * grow_ratio)
                if n_new < 1: n_new = 1
                
                # Double Check Cap
                if n_current + n_new > max_neurons:
                    n_new = max_neurons - n_current
                    
                if n_new <= 0: continue
                    
                # === Select Parents (Mitosis) ===
                parent_indices = None
                try:
                    raw_score = self.evaluators[layer].get_score()
                    # 只有当分数张量大小足够时才进行 Top-K
                    if raw_score.numel() >= n_new:
                        # 选择 Fisher 分数最高的神经元进行分裂 (Mitosis)
                        parent_indices = torch.topk(raw_score, n_new).indices
                        
                        # [Fix] Ensure indices are on the same device as the model (CPU during surgery)
                        if hasattr(layer, 'weight'):
                            parent_indices = parent_indices.to(layer.weight.device)
                    else:
                        # 如果神经元不足，退化为随机生长
                        print(f"[Grow] Layer {i}: Not enough neurons for mitosis ({raw_score.numel()} < {n_new})")
                            
                except Exception as e:
                    print(f"Warning: Failed to select parents for layer {i}: {e}")
                    parent_indices = None
                
                # 1. Grow Master
                if isinstance(layer, LifeConv2d):
                    layer.grow_out_channels(self.optimizer, n_new, strategy='noise', parent_indices=parent_indices)
                else:
                    layer.grow_out_dim(self.optimizer, n_new, strategy='noise', parent_indices=parent_indices)
                
                # Register in Tracker
                if self.mitosis_tracker is not None and parent_indices is not None:
                    start_child_idx = n_current
                    for k, p_idx in enumerate(parent_indices):
                        child_idx = start_child_idx + k
                        self.mitosis_tracker.register_pair(i, p_idx.item(), child_idx)

                self.evaluators[layer].reset()
                
                # 2. Sync BN
                if layer in self.bn_map:
                    bn = self.bn_map[layer]
                    bn.grow_channels(n_new, self.optimizer)
                    
                # 3. Sync Adapter
                if layer in self.adapter_map:
                    adapter = self.adapter_map[layer]
                    if hasattr(adapter, 'sync_grow_output'):
                        adapter.sync_grow_output(self.optimizer, n_new)
                
                # 4. Sync Successors
                if layer in self.chain_map:
                    successors = self.chain_map[layer]
                    for next_layer in successors:
                        if isinstance(next_layer, LifeConv2d):
                            next_layer.grow_in_channels(self.optimizer, n_new, strategy='noise', parent_indices=parent_indices)
                        elif isinstance(next_layer, LifeLinear):
                            next_layer.grow_in_dim(self.optimizer, n_new, strategy='noise', parent_indices=parent_indices)
                        elif SPARSE_AVAILABLE and isinstance(next_layer, SparseLifeLinear):
                            # 稀疏线性层的输入维度生长
                            next_layer.grow_in_dim(self.optimizer, n_new, strategy='noise', parent_indices=parent_indices)
                            if next_layer in self.connection_evaluators:
                                self.connection_evaluators[next_layer].reset()
                        elif SPARSE_AVAILABLE and SparseLifeConv2d is not None and isinstance(next_layer, SparseLifeConv2d):
                            next_layer.grow_in_channels(self.optimizer, n_new, strategy='noise', parent_indices=parent_indices)
                            if next_layer in self.connection_evaluators:
                                self.connection_evaluators[next_layer].reset()
                
                total_grown += n_new
                layer_stats[f'layer_{i}'] = n_new
                
        except Exception as e:
             print(f"[OptimizerWrapper] Error during growth: {e}")
             raise e
        finally:
             # self._restore_to_device()
             torch.cuda.empty_cache()
             
        return {'total_grown': total_grown, 'layer_details': layer_stats}

    # ============================================================
    # 连接级剪枝/生长方法 (SparseLifeLinear 支持)
    # ============================================================
    
    def prune_connections_global(self, prune_ratio: float = 0.1) -> Dict[str, int]:
        """
        全局连接级剪枝 (用于 SparseLifeLinear 层)
        
        Args:
            prune_ratio: 剪枝比例 (0.0-1.0)
            
        Returns:
            统计信息字典
        """
        if not SPARSE_AVAILABLE or not self.sparse_layers:
            return {'total_pruned_connections': 0, 'total_pruned_neurons': 0}
        
        if prune_ratio <= 0:
            return {'total_pruned_connections': 0, 'total_pruned_neurons': 0}
        
        total_pruned_conn = 0
        total_pruned_neurons = 0
        layer_stats = {}
        
        for i, layer in enumerate(self.sparse_layers):
            # 1. 获取连接重要性
            if layer in self.connection_evaluators:
                importance = self.connection_evaluators[layer].get_importance()
            else:
                importance = layer.weight_values.abs()
            
            # 2. 计算剪枝阈值
            k = int(layer.num_connections * prune_ratio)
            if k == 0:
                continue
            
            threshold = torch.topk(importance, k, largest=False).values.max()
            keep_mask = importance > threshold
            
            # 确保至少保留一些连接
            min_connections = max(1, int(layer.max_connections * 0.01))
            if keep_mask.sum() < min_connections:
                top_indices = torch.topk(importance, min_connections).indices
                keep_mask = torch.zeros_like(keep_mask)
                keep_mask[top_indices] = True
            
            # 3. 执行连接剪枝
            num_pruned = layer.prune_connections(self.optimizer, keep_mask)
            total_pruned_conn += num_pruned
            
            # 4. 检测并删除死亡神经元/滤波器
            if isinstance(layer, SparseLifeLinear):
                dead_count, alive_indices = layer.prune_dead_neurons_with_callback(self.optimizer)
            elif SparseLifeConv2d is not None and isinstance(layer, SparseLifeConv2d):
                dead_count, alive_indices = layer.prune_dead_filters_with_callback(self.optimizer)
            else:
                dead_count, alive_indices = 0, None
            total_pruned_neurons += dead_count
            
            # 5. 级联同步
            if dead_count > 0 and alive_indices is not None:
                self._cascade_sync_sparse(layer, alive_indices)
            
            # 6. 重置评估器
            if layer in self.connection_evaluators:
                self.connection_evaluators[layer].reset()
            
            layer_stats[f'sparse_layer_{i}'] = {
                'pruned_connections': num_pruned,
                'pruned_neurons': dead_count,
            }
        
        self.total_pruned_connections += total_pruned_conn
        self.total_pruned_neurons += total_pruned_neurons
        
        return {
            'total_pruned_connections': total_pruned_conn,
            'total_pruned_neurons': total_pruned_neurons,
            'layer_details': layer_stats,
        }
    
    def grow_connections_global(self, grow_ratio: float = 0.1) -> Dict[str, int]:
        """
        全局连接级生长 (用于 SparseLifeLinear 层)
        
        Args:
            grow_ratio: 生长比例（相对于当前连接数）
            
        Returns:
            统计信息字典
        """
        if not SPARSE_AVAILABLE or not self.sparse_layers:
            return {'total_grown_connections': 0}
        
        if grow_ratio <= 0:
            return {'total_grown_connections': 0}
        
        total_grown = 0
        layer_stats = {}
        
        for i, layer in enumerate(self.sparse_layers):
            # 计算生长数量
            num_grow = int(layer.num_connections * grow_ratio)
            if num_grow == 0:
                num_grow = 1
            
            # 获取生长候选
            new_edges = layer.get_growth_candidates(num_grow)
            
            # 执行生长
            num_grown = layer.grow_connections(self.optimizer, new_edges)
            total_grown += num_grown
            
            # 重置评估器
            if layer in self.connection_evaluators:
                self.connection_evaluators[layer].reset()
            
            layer_stats[f'sparse_layer_{i}'] = num_grown
        
        self.total_grown_connections += total_grown
        
        return {
            'total_grown_connections': total_grown,
            'layer_details': layer_stats,
        }
    
    def _cascade_grow_sparse(self, layer, n_new: int):
        """
        稀疏层的级联生长同步
        
        当 SparseLifeConv2d 层添加新滤波器时，同步 BN、Adapter 和下游层。
        """
        # 1. 同步 Sparse BN
        if layer in self.sparse_bn_map:
            sparse_bn = self.sparse_bn_map[layer]
            if hasattr(sparse_bn, 'sync_grow_channels'):
                sparse_bn.sync_grow_channels(n_new, self.optimizer)
                print(f"  [级联] SparseLifeBatchNorm2d 通道生长")
        
        # 2. 同步 Sparse Adapter
        if layer in self.sparse_adapter_map:
            sparse_adapter = self.sparse_adapter_map[layer]
            if hasattr(sparse_adapter, 'sync_grow_output'):
                sparse_adapter.sync_grow_output(self.optimizer, n_new)
                print(f"  [级联] SparseLifeAdapter 输出生长")
        
        # 3. 同步下游层
        if layer not in self.chain_map:
            return
        
        successors = self.chain_map[layer]
        
        for next_layer in successors:
            if SPARSE_AVAILABLE and isinstance(next_layer, SparseLifeLinear):
                added = next_layer.grow_in_dim(self.optimizer, n_new)
                print(f"  [级联] SparseLifeLinear 输入生长: +{added} 连接")
                if next_layer in self.connection_evaluators:
                    self.connection_evaluators[next_layer].reset()
            
            elif SPARSE_AVAILABLE and SparseLifeConv2d is not None and isinstance(next_layer, SparseLifeConv2d):
                added = next_layer.grow_in_channels(self.optimizer, n_new)
                print(f"  [级联] SparseLifeConv2d 输入生长: +{added} 连接")
                if next_layer in self.connection_evaluators:
                    self.connection_evaluators[next_layer].reset()
            
            elif isinstance(next_layer, LifeLinear):
                next_layer.grow_in_dim(self.optimizer, n_new)
                print(f"  [级联] LifeLinear 输入生长")
            
            elif isinstance(next_layer, LifeConv2d):
                next_layer.grow_in_channels(self.optimizer, n_new)
                print(f"  [级联] LifeConv2d 输入生长")
    
    def _cascade_sync_sparse(self, layer, alive_indices: torch.Tensor):
        """
        稀疏层的级联同步
        
        当 SparseLifeLinear/SparseLifeConv2d 层的神经元/滤波器死亡时，
        同步下游层的输入维度，以及 BN 和 Adapter。
        """
        # 1. 同步 Sparse BN
        if layer in self.sparse_bn_map:
            sparse_bn = self.sparse_bn_map[layer]
            if hasattr(sparse_bn, 'sync_prune_channels'):
                sparse_bn.sync_prune_channels(alive_indices, self.optimizer)
                print(f"  [级联] SparseLifeBatchNorm2d 通道同步")
        
        # 2. 同步 Sparse Adapter
        if layer in self.sparse_adapter_map:
            sparse_adapter = self.sparse_adapter_map[layer]
            if hasattr(sparse_adapter, 'sync_prune_output'):
                sparse_adapter.sync_prune_output(self.optimizer, alive_indices)
                print(f"  [级联] SparseLifeAdapter 输出同步")
        
        # 3. 同步下游层
        if layer not in self.chain_map:
            return
        
        successors = self.chain_map[layer]
        
        for next_layer in successors:
            if SPARSE_AVAILABLE and isinstance(next_layer, SparseLifeLinear):
                # Sparse -> SparseLifeLinear
                removed = next_layer.prune_in_dim(self.optimizer, alive_indices)
                print(f"  [级联] SparseLifeLinear 输入同步: 删除 {removed} 个连接")
                if next_layer in self.connection_evaluators:
                    self.connection_evaluators[next_layer].reset()
            
            elif SPARSE_AVAILABLE and SparseLifeConv2d is not None and isinstance(next_layer, SparseLifeConv2d):
                # Sparse -> SparseLifeConv2d
                removed = next_layer.prune_in_channels(self.optimizer, alive_indices)
                print(f"  [级联] SparseLifeConv2d 输入同步: 删除 {removed} 个连接")
                if next_layer in self.connection_evaluators:
                    self.connection_evaluators[next_layer].reset()
                    
            elif isinstance(next_layer, LifeLinear):
                # Sparse -> LifeLinear
                next_layer.prune_in_dim(self.optimizer, alive_indices)
                print(f"  [级联] LifeLinear 输入同步")
                
            elif isinstance(next_layer, LifeConv2d):
                # Sparse -> LifeConv2d
                next_layer.prune_in_channels(self.optimizer, alive_indices)
                print(f"  [级联] LifeConv2d 输入同步")
                
            elif isinstance(next_layer, nn.Linear):
                # Sparse -> nn.Linear (Dense)
                self._sync_dense_linear(next_layer, alive_indices)
                
            elif isinstance(next_layer, nn.Conv2d):
                # Sparse -> nn.Conv2d (Dense)
                self._sync_dense_conv2d(next_layer, alive_indices)
    
    def _sync_dense_linear(self, layer: nn.Linear, keep_indices: torch.Tensor):
        """同步普通 Dense Linear 层的输入维度"""
        device = layer.weight.device
        keep_indices = keep_indices.to(device)
        
        old_weight = layer.weight
        old_in_features = layer.in_features
        
        # 切片权重矩阵的列
        new_weight_data = old_weight.data[:, keep_indices].clone()
        
        # 更新层
        layer.in_features = keep_indices.numel()
        layer.weight = nn.Parameter(new_weight_data)
        
        # 迁移优化器状态
        self._migrate_dense_state(old_weight, layer.weight, keep_indices, dim=1)
        
        print(f"  [级联] Dense 层输入同步: {old_in_features} -> {layer.in_features}")
    
    def _migrate_dense_state(self, old_param, new_param, keep_indices, dim):
        """迁移 Dense 层的优化器状态"""
        for group in self.optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_param:
                    group['params'][i] = new_param
                    break
        
        if old_param not in self.optimizer.state:
            return
        
        old_state = self.optimizer.state[old_param]
        new_state = {}
        
        for key, val in old_state.items():
            if isinstance(val, torch.Tensor):
                if val.dim() == 0:
                    new_state[key] = val.clone()
                elif val.shape == old_param.shape:
                    new_state[key] = val.index_select(dim, keep_indices).clone()
                else:
                    new_state[key] = val.clone()
            else:
                new_state[key] = val
        
        del self.optimizer.state[old_param]
        self.optimizer.state[new_param] = new_state
    
    def _sync_dense_conv2d(self, layer: nn.Conv2d, keep_indices: torch.Tensor):
        """同步普通 Dense Conv2d 层的输入通道"""
        device = layer.weight.device
        keep_indices = keep_indices.to(device)
        
        old_weight = layer.weight
        old_in_channels = layer.in_channels
        
        # 切片权重矩阵的 dim=1 (输入通道)
        new_weight_data = old_weight.data.index_select(1, keep_indices).clone()
        
        # 更新层
        layer.in_channels = keep_indices.numel()
        layer.weight = nn.Parameter(new_weight_data)
        
        # 迁移优化器状态
        self._migrate_dense_state(old_weight, layer.weight, keep_indices, dim=1)
        
        print(f"  [级联] Dense Conv2d 输入同步: {old_in_channels} -> {layer.in_channels}")
    
    def evolve_all(self, neuron_prune_ratio: float = 0.1, neuron_grow_ratio: float = 0.1,
                   connection_prune_ratio: float = 0.1, connection_grow_ratio: float = 0.05,
                   max_neurons: int = 1000) -> Dict:
        """
        统一进化接口：同时处理神经元级和连接级的剪枝/生长
        
        Args:
            neuron_prune_ratio: 神经元级剪枝比例 (LifeLinear/LifeConv2d)
            neuron_grow_ratio: 神经元级生长比例
            connection_prune_ratio: 连接级剪枝比例 (SparseLifeLinear)
            connection_grow_ratio: 连接级生长比例
            max_neurons: 神经元数量上限
            
        Returns:
            统一的统计信息
        """
        stats = {
            'neuron_pruned': 0,
            'neuron_grown': 0,
            'connection_pruned': 0,
            'connection_grown': 0,
            'neurons_dead': 0,
        }
        
        # 1. 神经元级剪枝 (LifeLinear, LifeConv2d)
        if self.life_layers and neuron_prune_ratio > 0:
            prune_result = self.prune_global(neuron_prune_ratio)
            stats['neuron_pruned'] = prune_result.get('total_pruned', 0)
        
        # 2. 神经元级生长
        if self.life_layers and neuron_grow_ratio > 0:
            grow_result = self.grow_global(neuron_grow_ratio, max_neurons)
            stats['neuron_grown'] = grow_result.get('total_grown', 0)
        
        # 3. 连接级剪枝 (SparseLifeLinear)
        if self.sparse_layers and connection_prune_ratio > 0:
            conn_prune_result = self.prune_connections_global(connection_prune_ratio)
            stats['connection_pruned'] = conn_prune_result.get('total_pruned_connections', 0)
            stats['neurons_dead'] = conn_prune_result.get('total_pruned_neurons', 0)
        
        # 4. 连接级生长
        if self.sparse_layers and connection_grow_ratio > 0:
            conn_grow_result = self.grow_connections_global(connection_grow_ratio)
            stats['connection_grown'] = conn_grow_result.get('total_grown_connections', 0)
        
        return stats
    
    def get_sparse_summary(self) -> Dict:
        """获取稀疏层的统计摘要"""
        if not SPARSE_AVAILABLE or not self.sparse_layers:
            return {'num_sparse_layers': 0}
        
        return {
            'num_sparse_layers': len(self.sparse_layers),
            'total_connections': sum(l.num_connections for l in self.sparse_layers),
            'average_sparsity': np.mean([l.sparsity for l in self.sparse_layers]),
            'total_pruned_connections': self.total_pruned_connections,
            'total_grown_connections': self.total_grown_connections,
            'total_pruned_neurons': self.total_pruned_neurons,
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

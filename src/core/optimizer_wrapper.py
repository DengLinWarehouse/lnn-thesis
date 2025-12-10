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
        self.life_layers: List[Union[LifeLinear, LifeConv2d]] = []
        self.evaluators: Dict[nn.Module, FisherImportanceEvaluator] = {}
        
        # Dependency Maps
        self.chain_map: Dict[nn.Module, List[nn.Module]] = {}   
        self.bn_map: Dict[nn.Module, LifeBatchNorm2d] = {} 
        self.adapter_map: Dict[nn.Module, nn.Module] = {} 
        
        self.mitosis_tracker = None
        
        self._register_layers(model, fisher_beta)

    def set_mitosis_tracker(self, tracker):
        """设置有丝分裂追踪器"""
        self.mitosis_tracker = tracker
        
    def _register_layers(self, model: nn.Module, beta: float):
        """递归查找并注册所有 Life Master 层"""
        for name, module in model.named_modules():
            if isinstance(module, (LifeLinear, LifeConv2d)):
                self.life_layers.append(module)
                self.evaluators[module] = FisherImportanceEvaluator(module, beta=beta)
    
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
                
    def zero_grad(self):
        self.optimizer.zero_grad()
        
    def step(self):
        self.optimizer.step()
        
    def attach_hooks(self):
        for evaluator in self.evaluators.values():
            evaluator.attach()
            
    def detach_hooks(self):
        for evaluator in self.evaluators.values():
            evaluator.detach()
            
    def reset_fisher_stats(self):
        for evaluator in self.evaluators.values():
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
                
                # Note: evaluators use hooks. Ensure we don't need forward pass here.
                # Fisher score is accummulated during training. It's stored in layer.fisher_score parameter.
                # Since we moved model to CPU, layer.fisher_score should be on CPU.
            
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
                to_remove_mask = scores < threshold_value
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
                        else:
                            next_layer.grow_in_dim(self.optimizer, n_new, strategy='noise', parent_indices=parent_indices)
                
                total_grown += n_new
                layer_stats[f'layer_{i}'] = n_new
                
        except Exception as e:
             print(f"[OptimizerWrapper] Error during growth: {e}")
             raise e
        finally:
             # self._restore_to_device()
             torch.cuda.empty_cache()
             
        return {'total_grown': total_grown, 'layer_details': layer_stats}

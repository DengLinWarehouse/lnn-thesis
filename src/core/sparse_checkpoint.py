"""
稀疏模型 Checkpoint 保存/加载
==============================

处理动态结构的稀疏模型的序列化和反序列化。

挑战：
- SparseLifeLinear/SparseLifeConv2d 的维度在训练过程中会变化
- 标准的 state_dict 加载会因为形状不匹配而失败
- 需要同时保存结构元数据和权重数据

解决方案：
1. 保存结构元数据（各层的 in/out 维度、连接数等）
2. 保存 COO 格式的稀疏权重
3. 加载时先重建模型结构，再加载权重

创建日期: 2025-12-20
版本: v1.0
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Callable, Union
import json
import os
from dataclasses import dataclass, asdict
from copy import deepcopy


@dataclass
class SparseLayerConfig:
    """稀疏层配置"""
    name: str
    layer_type: str  # 'SparseLifeLinear' or 'SparseLifeConv2d'
    
    # 维度信息
    in_features: Optional[int] = None
    out_features: Optional[int] = None
    in_channels: Optional[int] = None
    out_channels: Optional[int] = None
    
    # 卷积特定
    kernel_size: Optional[tuple] = None
    stride: Optional[tuple] = None
    padding: Optional[tuple] = None
    
    # 连接信息
    num_connections: int = 0
    has_bias: bool = True


@dataclass
class CheckpointMetadata:
    """Checkpoint 元数据"""
    version: str = "1.0"
    step: int = 0
    epoch: int = 0
    
    # 模型信息
    num_sparse_layers: int = 0
    total_connections: int = 0
    overall_sparsity: float = 0.0
    
    # 层配置
    layer_configs: List[Dict] = None
    
    # 训练统计
    best_accuracy: float = 0.0
    total_pruned_connections: int = 0
    total_grown_connections: int = 0
    
    def __post_init__(self):
        if self.layer_configs is None:
            self.layer_configs = []


class SparseCheckpointManager:
    """
    稀疏模型 Checkpoint 管理器
    
    功能：
    1. 保存完整的模型状态（结构 + 权重 + 优化器状态）
    2. 加载并重建模型结构
    3. 支持增量保存（只保存变化的部分）
    """
    
    def __init__(self, save_dir: str, model: nn.Module, optimizer: Optional[torch.optim.Optimizer] = None):
        """
        Args:
            save_dir: 保存目录
            model: 模型
            optimizer: 优化器（可选）
        """
        self.save_dir = save_dir
        self.model = model
        self.optimizer = optimizer
        
        os.makedirs(save_dir, exist_ok=True)
        
        # 发现稀疏层
        self.sparse_layers: Dict[str, nn.Module] = {}
        self._discover_sparse_layers()
    
    def _discover_sparse_layers(self):
        """发现所有稀疏层"""
        from src.core.sparse_life_linear import SparseLifeLinear
        from src.core.sparse_life_conv import SparseLifeConv2d
        
        for name, module in self.model.named_modules():
            if isinstance(module, (SparseLifeLinear, SparseLifeConv2d)):
                self.sparse_layers[name] = module
    
    def _get_layer_config(self, name: str, layer: nn.Module) -> SparseLayerConfig:
        """获取层配置"""
        from src.core.sparse_life_linear import SparseLifeLinear
        from src.core.sparse_life_conv import SparseLifeConv2d
        
        if isinstance(layer, SparseLifeLinear):
            return SparseLayerConfig(
                name=name,
                layer_type='SparseLifeLinear',
                in_features=layer.in_features,
                out_features=layer.out_features,
                num_connections=layer.num_connections,
                has_bias=layer.bias is not None,
            )
        elif isinstance(layer, SparseLifeConv2d):
            return SparseLayerConfig(
                name=name,
                layer_type='SparseLifeConv2d',
                in_channels=layer.in_channels,
                out_channels=layer.out_channels,
                kernel_size=layer.kernel_size,
                stride=layer.stride,
                padding=layer.padding,
                num_connections=layer.num_connections,
                has_bias=layer.bias is not None,
            )
        else:
            raise TypeError(f"Unsupported layer type: {type(layer)}")
    
    def save(
        self, 
        step: int = 0, 
        epoch: int = 0,
        extra_data: Optional[Dict] = None,
        filename: Optional[str] = None
    ) -> str:
        """
        保存 Checkpoint
        
        Args:
            step: 当前步数
            epoch: 当前 epoch
            extra_data: 额外数据（如训练历史、最佳精度等）
            filename: 文件名（默认为 checkpoint_epoch{epoch}.pt）
        
        Returns:
            保存的文件路径
        """
        if filename is None:
            filename = f"checkpoint_epoch{epoch:04d}.pt"
        
        filepath = os.path.join(self.save_dir, filename)
        
        # 1. 收集层配置
        layer_configs = []
        total_connections = 0
        max_connections = 0
        
        for name, layer in self.sparse_layers.items():
            config = self._get_layer_config(name, layer)
            layer_configs.append(asdict(config))
            total_connections += config.num_connections
            max_connections += layer.max_connections
        
        # 2. 构建元数据
        metadata = CheckpointMetadata(
            step=step,
            epoch=epoch,
            num_sparse_layers=len(self.sparse_layers),
            total_connections=total_connections,
            overall_sparsity=1 - (total_connections / max(max_connections, 1)),
            layer_configs=layer_configs,
        )
        
        if extra_data:
            if 'best_accuracy' in extra_data:
                metadata.best_accuracy = extra_data['best_accuracy']
            if 'total_pruned_connections' in extra_data:
                metadata.total_pruned_connections = extra_data['total_pruned_connections']
            if 'total_grown_connections' in extra_data:
                metadata.total_grown_connections = extra_data['total_grown_connections']
        
        # 3. 收集稀疏层权重
        sparse_weights = {}
        for name, layer in self.sparse_layers.items():
            sparse_weights[name] = self._get_sparse_state(layer)
        
        # 4. 收集其他层的标准 state_dict
        other_state = {}
        for name, module in self.model.named_modules():
            if name not in self.sparse_layers and hasattr(module, 'weight'):
                if module.weight is not None:
                    other_state[f'{name}.weight'] = module.weight.data.cpu()
                if hasattr(module, 'bias') and module.bias is not None:
                    other_state[f'{name}.bias'] = module.bias.data.cpu()
                # BN 的 running stats
                if hasattr(module, 'running_mean') and module.running_mean is not None:
                    other_state[f'{name}.running_mean'] = module.running_mean.cpu()
                    other_state[f'{name}.running_var'] = module.running_var.cpu()
                    other_state[f'{name}.num_batches_tracked'] = module.num_batches_tracked.cpu()
        
        # 5. 收集优化器状态
        optimizer_state = None
        if self.optimizer is not None:
            optimizer_state = self._serialize_optimizer_state()
        
        # 6. 打包并保存
        checkpoint = {
            'metadata': asdict(metadata),
            'sparse_weights': sparse_weights,
            'other_state': other_state,
            'optimizer_state': optimizer_state,
            'extra_data': extra_data,
        }
        
        torch.save(checkpoint, filepath)
        print(f"[SparseCheckpoint] Saved to {filepath}")
        print(f"  - Epoch: {epoch}, Step: {step}")
        print(f"  - Sparse layers: {len(self.sparse_layers)}")
        print(f"  - Total connections: {total_connections}")
        print(f"  - Sparsity: {metadata.overall_sparsity:.1%}")
        
        return filepath
    
    def _get_sparse_state(self, layer: nn.Module) -> Dict:
        """获取稀疏层状态"""
        from src.core.sparse_life_linear import SparseLifeLinear
        from src.core.sparse_life_conv import SparseLifeConv2d
        
        if isinstance(layer, SparseLifeLinear):
            return {
                'edge_indices': layer.edge_indices.cpu(),
                'weight_values': layer.weight_values.data.cpu(),
                'bias': layer.bias.data.cpu() if layer.bias is not None else None,
                'connection_importance': layer.connection_importance.cpu() if layer.connection_importance is not None else None,
                'in_features': layer.in_features,
                'out_features': layer.out_features,
            }
        elif isinstance(layer, SparseLifeConv2d):
            return {
                'connection_indices': layer.connection_indices.cpu(),
                'connection_weights': layer.connection_weights.data.cpu(),
                'bias': layer.bias.data.cpu() if layer.bias is not None else None,
                'connection_importance': layer.connection_importance.cpu() if layer.connection_importance is not None else None,
                'in_channels': layer.in_channels,
                'out_channels': layer.out_channels,
                'kernel_size': layer.kernel_size,
                'stride': layer.stride,
                'padding': layer.padding,
            }
    
    def _serialize_optimizer_state(self) -> Dict:
        """序列化优化器状态"""
        if self.optimizer is None:
            return None
        
        state = {
            'param_groups': [],
            'state': {},
        }
        
        # 保存 param_groups（不包括实际参数）
        for group in self.optimizer.param_groups:
            group_copy = {k: v for k, v in group.items() if k != 'params'}
            group_copy['params_indices'] = []  # 用索引替代实际参数
            state['param_groups'].append(group_copy)
        
        # 保存状态
        for param, param_state in self.optimizer.state.items():
            # 用参数的 id 或位置作为键
            param_key = str(id(param))
            state['state'][param_key] = {
                k: v.cpu() if isinstance(v, torch.Tensor) else v
                for k, v in param_state.items()
            }
        
        return state
    
    def load(
        self, 
        filepath: str,
        strict: bool = False,
        rebuild_structure: bool = True
    ) -> Dict:
        """
        加载 Checkpoint
        
        Args:
            filepath: Checkpoint 文件路径
            strict: 是否严格匹配结构
            rebuild_structure: 是否根据 checkpoint 重建模型结构
        
        Returns:
            加载的额外数据
        """
        checkpoint = torch.load(filepath, map_location='cpu')
        
        metadata = checkpoint['metadata']
        sparse_weights = checkpoint['sparse_weights']
        other_state = checkpoint['other_state']
        
        print(f"[SparseCheckpoint] Loading from {filepath}")
        print(f"  - Epoch: {metadata['epoch']}, Step: {metadata['step']}")
        print(f"  - Saved sparsity: {metadata['overall_sparsity']:.1%}")
        
        # 1. 加载稀疏层权重
        for name, layer in self.sparse_layers.items():
            if name not in sparse_weights:
                if strict:
                    raise KeyError(f"Layer {name} not found in checkpoint")
                else:
                    print(f"  [Warning] Layer {name} not in checkpoint, skipping")
                    continue
            
            saved_state = sparse_weights[name]
            self._load_sparse_state(layer, saved_state, rebuild_structure)
        
        # 2. 加载其他层
        for key, value in other_state.items():
            parts = key.rsplit('.', 1)
            if len(parts) == 2:
                module_name, param_name = parts
                try:
                    module = dict(self.model.named_modules())[module_name]
                    if hasattr(module, param_name):
                        getattr(module, param_name).data.copy_(value)
                except Exception as e:
                    if strict:
                        raise
                    print(f"  [Warning] Failed to load {key}: {e}")
        
        # 3. 加载优化器状态（如果提供）
        if self.optimizer is not None and checkpoint.get('optimizer_state') is not None:
            self._load_optimizer_state(checkpoint['optimizer_state'])
        
        return checkpoint.get('extra_data', {})
    
    def _load_sparse_state(self, layer: nn.Module, saved_state: Dict, rebuild: bool):
        """加载稀疏层状态"""
        from src.core.sparse_life_linear import SparseLifeLinear
        from src.core.sparse_life_conv import SparseLifeConv2d
        
        device = layer.weight_values.device if hasattr(layer, 'weight_values') else \
                 layer.connection_weights.device
        
        if isinstance(layer, SparseLifeLinear):
            if rebuild:
                # 重建结构
                layer.in_features = saved_state['in_features']
                layer.out_features = saved_state['out_features']
            
            layer.edge_indices = saved_state['edge_indices'].to(device)
            layer.weight_values = nn.Parameter(saved_state['weight_values'].to(device))
            
            if saved_state['bias'] is not None:
                layer.bias = nn.Parameter(saved_state['bias'].to(device))
            
            if saved_state['connection_importance'] is not None:
                layer.connection_importance = saved_state['connection_importance'].to(device)
            else:
                layer.connection_importance = torch.zeros(layer.num_connections, device=device)
                
        elif isinstance(layer, SparseLifeConv2d):
            if rebuild:
                layer.in_channels = saved_state['in_channels']
                layer.out_channels = saved_state['out_channels']
            
            layer.connection_indices = saved_state['connection_indices'].to(device)
            layer.connection_weights = nn.Parameter(saved_state['connection_weights'].to(device))
            
            if saved_state['bias'] is not None:
                layer.bias = nn.Parameter(saved_state['bias'].to(device))
            
            if saved_state['connection_importance'] is not None:
                layer.connection_importance = saved_state['connection_importance'].to(device)
            else:
                layer.connection_importance = torch.zeros(layer.num_connections, device=device)
    
    def _load_optimizer_state(self, saved_state: Dict):
        """加载优化器状态"""
        # 加载 param_groups 的超参数
        for i, group in enumerate(self.optimizer.param_groups):
            if i < len(saved_state['param_groups']):
                saved_group = saved_state['param_groups'][i]
                for k, v in saved_group.items():
                    if k != 'params_indices' and k in group:
                        group[k] = v
        
        # 优化器状态需要更复杂的映射，暂时跳过
        print("  [Note] Optimizer state loading is simplified, momentum may be reset")
    
    def get_latest_checkpoint(self) -> Optional[str]:
        """获取最新的 checkpoint 文件"""
        checkpoints = [
            f for f in os.listdir(self.save_dir)
            if f.startswith('checkpoint_') and f.endswith('.pt')
        ]
        
        if not checkpoints:
            return None
        
        # 按 epoch 排序
        checkpoints.sort(key=lambda x: int(x.split('epoch')[1].split('.')[0]))
        return os.path.join(self.save_dir, checkpoints[-1])
    
    def cleanup_old_checkpoints(self, keep_last: int = 3):
        """清理旧的 checkpoints，只保留最近几个"""
        checkpoints = [
            f for f in os.listdir(self.save_dir)
            if f.startswith('checkpoint_') and f.endswith('.pt')
        ]
        
        if len(checkpoints) <= keep_last:
            return
        
        checkpoints.sort(key=lambda x: int(x.split('epoch')[1].split('.')[0]))
        
        for old_ckpt in checkpoints[:-keep_last]:
            filepath = os.path.join(self.save_dir, old_ckpt)
            os.remove(filepath)
            print(f"[SparseCheckpoint] Removed old checkpoint: {old_ckpt}")


def save_sparse_checkpoint(
    model: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    filepath: str,
    epoch: int = 0,
    step: int = 0,
    extra_data: Optional[Dict] = None
) -> str:
    """
    便捷函数：保存稀疏模型 checkpoint
    
    Args:
        model: 模型
        optimizer: 优化器
        filepath: 保存路径
        epoch: 当前 epoch
        step: 当前步数
        extra_data: 额外数据
    
    Returns:
        保存的文件路径
    """
    save_dir = os.path.dirname(filepath)
    filename = os.path.basename(filepath)
    
    manager = SparseCheckpointManager(save_dir, model, optimizer)
    return manager.save(step=step, epoch=epoch, extra_data=extra_data, filename=filename)


def load_sparse_checkpoint(
    model: nn.Module,
    filepath: str,
    optimizer: Optional[torch.optim.Optimizer] = None,
    strict: bool = False
) -> Dict:
    """
    便捷函数：加载稀疏模型 checkpoint
    
    Args:
        model: 模型
        filepath: checkpoint 路径
        optimizer: 优化器（可选）
        strict: 是否严格匹配
    
    Returns:
        额外数据
    """
    save_dir = os.path.dirname(filepath)
    manager = SparseCheckpointManager(save_dir, model, optimizer)
    return manager.load(filepath, strict=strict)


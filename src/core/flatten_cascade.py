"""
Conv → Flatten → FC 级联处理器
==============================

自动推断 Flatten 操作前后的索引映射关系，用于正确处理
Conv 层通道剪枝到 FC 层输入维度剪枝的级联同步。

问题背景：
当 Conv 层删除一个滤波器（通道）时，Flatten 后的 FC 层输入不是简单地删除一个索引，
而是删除一个连续的索引块。

例如：
- Conv 输出 shape: [batch, 64, 8, 8]
- Flatten 后: [batch, 4096] (64 * 8 * 8)
- 如果删除 Conv 的通道 #5:
  - 不是删除 FC 输入的索引 #5
  - 而是删除索引 [5*64 : 6*64] = [320:384] 这 64 个连续索引

创建日期: 2025-12-20
版本: v1.0
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union, Any
from dataclasses import dataclass


@dataclass
class FlattenInfo:
    """Flatten 信息"""
    conv_layer_name: str
    fc_layer_name: str
    spatial_size: Tuple[int, int]  # (H, W)
    total_channels: int
    flatten_dim: int  # channels * H * W


class ConvFCCascadeManager:
    """
    Conv → Flatten → FC 级联管理器
    
    功能：
    1. 自动推断 Flatten 前的空间尺寸
    2. 计算正确的索引映射
    3. 处理剪枝和生长的级联同步
    """
    
    def __init__(self, model: nn.Module):
        """
        Args:
            model: 包含 Conv 和 FC 层的模型
        """
        self.model = model
        self.flatten_registry: Dict[str, FlattenInfo] = {}
        
        # 缓存的空间尺寸（通过前向传播推断）
        self._spatial_cache: Dict[str, Tuple[int, int]] = {}
        
        # 钩子句柄
        self._hooks: List[Any] = []
    
    def register_conv_fc_pair(
        self, 
        conv_name: str, 
        fc_name: str,
        spatial_size: Optional[Tuple[int, int]] = None
    ):
        """
        注册 Conv-FC 对
        
        Args:
            conv_name: Conv 层名称
            fc_name: FC 层名称（Flatten 后直接连接的）
            spatial_size: 空间尺寸 (H, W)，如果为 None 则自动推断
        """
        from src.core.sparse_life_conv import SparseLifeConv2d
        from src.core.sparse_life_linear import SparseLifeLinear
        
        # 获取层
        conv_layer = dict(self.model.named_modules()).get(conv_name)
        fc_layer = dict(self.model.named_modules()).get(fc_name)
        
        if conv_layer is None:
            raise ValueError(f"Conv layer '{conv_name}' not found")
        if fc_layer is None:
            raise ValueError(f"FC layer '{fc_name}' not found")
        
        # 确定空间尺寸
        if spatial_size is None:
            # 尝试从 FC 输入维度推断
            if isinstance(fc_layer, SparseLifeLinear):
                total_in = fc_layer.in_features
            elif hasattr(fc_layer, 'in_features'):
                total_in = fc_layer.in_features
            else:
                raise ValueError("Cannot determine FC input features")
            
            if isinstance(conv_layer, SparseLifeConv2d):
                out_channels = conv_layer.out_channels
            elif hasattr(conv_layer, 'out_channels'):
                out_channels = conv_layer.out_channels
            else:
                raise ValueError("Cannot determine Conv output channels")
            
            # total_in = out_channels * H * W
            spatial_total = total_in // out_channels
            
            # 假设 H = W（正方形）
            import math
            h = int(math.sqrt(spatial_total))
            if h * h != spatial_total:
                # 尝试常见的非正方形情况
                for h_try in range(1, spatial_total + 1):
                    if spatial_total % h_try == 0:
                        w_try = spatial_total // h_try
                        if abs(h_try - w_try) <= 2:  # 接近正方形
                            h = h_try
                            break
                
            w = spatial_total // h
            spatial_size = (h, w)
            
            print(f"[ConvFCCascade] Auto-inferred spatial size for {conv_name}: {spatial_size}")
        
        # 注册
        total_channels = conv_layer.out_channels if hasattr(conv_layer, 'out_channels') else conv_layer.out_features
        
        self.flatten_registry[conv_name] = FlattenInfo(
            conv_layer_name=conv_name,
            fc_layer_name=fc_name,
            spatial_size=spatial_size,
            total_channels=total_channels,
            flatten_dim=total_channels * spatial_size[0] * spatial_size[1],
        )
        
        print(f"[ConvFCCascade] Registered: {conv_name} -> flatten -> {fc_name}")
        print(f"  Spatial: {spatial_size}, Channels: {total_channels}, Flatten dim: {self.flatten_registry[conv_name].flatten_dim}")
    
    def infer_spatial_sizes(self, sample_input: torch.Tensor):
        """
        通过前向传播推断空间尺寸
        
        Args:
            sample_input: 示例输入张量
        """
        from src.core.sparse_life_conv import SparseLifeConv2d
        
        spatial_sizes = {}
        
        def hook_fn(name):
            def fn(module, input, output):
                if isinstance(output, torch.Tensor) and output.dim() == 4:
                    _, c, h, w = output.shape
                    spatial_sizes[name] = (h, w)
            return fn
        
        # 注册钩子
        handles = []
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, SparseLifeConv2d)):
                handles.append(module.register_forward_hook(hook_fn(name)))
        
        # 前向传播
        with torch.no_grad():
            self.model.eval()
            try:
                _ = self.model(sample_input)
            except Exception as e:
                print(f"[Warning] Forward pass failed: {e}")
        
        # 移除钩子
        for h in handles:
            h.remove()
        
        self._spatial_cache = spatial_sizes
        print(f"[ConvFCCascade] Inferred spatial sizes: {spatial_sizes}")
        
        return spatial_sizes
    
    def compute_keep_indices_for_fc(
        self, 
        conv_name: str, 
        alive_channel_indices: torch.Tensor
    ) -> torch.Tensor:
        """
        计算 FC 层需要保留的输入索引
        
        当 Conv 层删除某些通道后，计算 FC 层应该保留哪些输入索引。
        
        Args:
            conv_name: Conv 层名称
            alive_channel_indices: Conv 层存活的通道索引
        
        Returns:
            FC 层应该保留的输入索引
        """
        if conv_name not in self.flatten_registry:
            raise KeyError(f"Conv layer '{conv_name}' not registered")
        
        info = self.flatten_registry[conv_name]
        h, w = info.spatial_size
        spatial_size = h * w
        
        keep_indices = []
        
        for old_channel in alive_channel_indices.tolist():
            # 计算这个通道在 flatten 后的起始和结束索引
            start = old_channel * spatial_size
            end = start + spatial_size
            keep_indices.extend(range(start, end))
        
        return torch.tensor(keep_indices, dtype=torch.long, device=alive_channel_indices.device)
    
    def compute_grow_indices_for_fc(
        self, 
        conv_name: str, 
        num_new_channels: int,
        current_channels: int
    ) -> torch.Tensor:
        """
        计算 FC 层需要新增的输入索引
        
        当 Conv 层添加新通道后，计算 FC 层应该添加哪些输入连接。
        
        Args:
            conv_name: Conv 层名称
            num_new_channels: 新增的通道数
            current_channels: 当前通道数（新增前）
        
        Returns:
            FC 层应该添加的输入索引范围
        """
        if conv_name not in self.flatten_registry:
            raise KeyError(f"Conv layer '{conv_name}' not registered")
        
        info = self.flatten_registry[conv_name]
        h, w = info.spatial_size
        spatial_size = h * w
        
        new_indices = []
        
        for i in range(num_new_channels):
            new_channel_idx = current_channels + i
            start = new_channel_idx * spatial_size
            end = start + spatial_size
            new_indices.extend(range(start, end))
        
        # 注意：这里返回的是相对于原始 flatten 维度的索引
        # FC 层的 grow_in_dim 需要特殊处理
        return new_indices
    
    def cascade_prune(
        self, 
        conv_name: str, 
        alive_channel_indices: torch.Tensor,
        optimizer: torch.optim.Optimizer
    ):
        """
        执行剪枝级联
        
        Args:
            conv_name: Conv 层名称
            alive_channel_indices: Conv 层存活的通道索引
            optimizer: 优化器
        """
        from src.core.sparse_life_linear import SparseLifeLinear
        
        if conv_name not in self.flatten_registry:
            return
        
        info = self.flatten_registry[conv_name]
        fc_layer = dict(self.model.named_modules()).get(info.fc_layer_name)
        
        if fc_layer is None:
            print(f"[Warning] FC layer {info.fc_layer_name} not found")
            return
        
        # 计算保留索引
        keep_indices = self.compute_keep_indices_for_fc(conv_name, alive_channel_indices)
        
        # 执行 FC 层的输入维度剪枝
        if isinstance(fc_layer, SparseLifeLinear):
            removed = fc_layer.prune_in_dim(optimizer, keep_indices)
            print(f"[ConvFCCascade] FC layer {info.fc_layer_name}: removed {removed} input connections")
        elif hasattr(fc_layer, 'prune_in_dim'):
            fc_layer.prune_in_dim(optimizer, keep_indices)
        elif isinstance(fc_layer, nn.Linear):
            # 标准 Linear 层
            self._prune_dense_linear_input(fc_layer, keep_indices, optimizer)
        
        # 更新注册信息
        info.total_channels = alive_channel_indices.numel()
        info.flatten_dim = info.total_channels * info.spatial_size[0] * info.spatial_size[1]
    
    def _prune_dense_linear_input(
        self, 
        layer: nn.Linear, 
        keep_indices: torch.Tensor,
        optimizer: torch.optim.Optimizer
    ):
        """剪枝标准 Linear 层的输入"""
        device = layer.weight.device
        keep_indices = keep_indices.to(device)
        
        old_weight = layer.weight
        old_in_features = layer.in_features
        
        # 切片权重
        new_weight_data = old_weight.data[:, keep_indices].clone()
        
        # 更新层
        layer.in_features = keep_indices.numel()
        layer.weight = nn.Parameter(new_weight_data)
        
        # 迁移优化器状态
        self._migrate_optimizer_state(optimizer, old_weight, layer.weight, keep_indices, dim=1)
        
        print(f"[ConvFCCascade] Dense Linear: {old_in_features} -> {layer.in_features}")
    
    def _migrate_optimizer_state(
        self, 
        optimizer, 
        old_param, 
        new_param, 
        keep_indices, 
        dim
    ):
        """迁移优化器状态"""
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
                    new_state[key] = val.index_select(dim, keep_indices).clone()
                else:
                    new_state[key] = val.clone()
            else:
                new_state[key] = val
        
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
    
    def update_spatial_size(self, conv_name: str, new_spatial_size: Tuple[int, int]):
        """
        更新空间尺寸（当输入分辨率变化时）
        
        Args:
            conv_name: Conv 层名称
            new_spatial_size: 新的空间尺寸 (H, W)
        """
        if conv_name in self.flatten_registry:
            info = self.flatten_registry[conv_name]
            info.spatial_size = new_spatial_size
            info.flatten_dim = info.total_channels * new_spatial_size[0] * new_spatial_size[1]
            print(f"[ConvFCCascade] Updated {conv_name} spatial size to {new_spatial_size}")
    
    def get_flatten_info(self, conv_name: str) -> Optional[FlattenInfo]:
        """获取 Flatten 信息"""
        return self.flatten_registry.get(conv_name)


class AutoCascadeWrapper:
    """
    自动级联包装器
    
    自动检测 Conv → Flatten → FC 模式并设置正确的级联。
    """
    
    def __init__(self, model: nn.Module, sample_input_shape: Tuple):
        """
        Args:
            model: 模型
            sample_input_shape: 示例输入形状 (batch, channels, height, width)
        """
        self.model = model
        self.sample_input_shape = sample_input_shape
        self.cascade_manager = ConvFCCascadeManager(model)
        
        # 自动检测并注册
        self._auto_detect()
    
    def _auto_detect(self):
        """自动检测 Conv-FC 对"""
        from src.core.sparse_life_conv import SparseLifeConv2d
        from src.core.sparse_life_linear import SparseLifeLinear
        
        # 获取所有层的名称和类型
        layers = []
        for name, module in self.model.named_modules():
            if isinstance(module, (nn.Conv2d, SparseLifeConv2d)):
                layers.append((name, 'conv', module))
            elif isinstance(module, (nn.Linear, SparseLifeLinear)):
                layers.append((name, 'fc', module))
        
        # 查找 Conv 后直接跟 FC 的情况
        for i, (name, ltype, module) in enumerate(layers):
            if ltype == 'conv':
                # 检查下一层是否是 FC
                if i + 1 < len(layers):
                    next_name, next_type, next_module = layers[i + 1]
                    if next_type == 'fc':
                        # 找到 Conv-FC 对
                        print(f"[AutoCascade] Found Conv-FC pair: {name} -> {next_name}")
                        
                        try:
                            self.cascade_manager.register_conv_fc_pair(name, next_name)
                        except Exception as e:
                            print(f"[AutoCascade] Failed to register {name} -> {next_name}: {e}")
    
    def get_manager(self) -> ConvFCCascadeManager:
        """获取级联管理器"""
        return self.cascade_manager


# ============================================================
# 便捷函数
# ============================================================

def setup_conv_fc_cascade(
    model: nn.Module,
    conv_fc_pairs: List[Tuple[str, str, Optional[Tuple[int, int]]]] = None,
    auto_detect: bool = True,
    sample_input_shape: Optional[Tuple] = None
) -> ConvFCCascadeManager:
    """
    设置 Conv-FC 级联
    
    Args:
        model: 模型
        conv_fc_pairs: 手动指定的 (conv_name, fc_name, spatial_size) 列表
        auto_detect: 是否自动检测
        sample_input_shape: 示例输入形状（用于自动推断空间尺寸）
    
    Returns:
        级联管理器
    """
    manager = ConvFCCascadeManager(model)
    
    # 手动注册
    if conv_fc_pairs:
        for pair in conv_fc_pairs:
            if len(pair) == 2:
                conv_name, fc_name = pair
                spatial_size = None
            else:
                conv_name, fc_name, spatial_size = pair
            
            manager.register_conv_fc_pair(conv_name, fc_name, spatial_size)
    
    # 自动检测
    if auto_detect and sample_input_shape:
        sample_input = torch.randn(sample_input_shape)
        manager.infer_spatial_sizes(sample_input)
    
    return manager


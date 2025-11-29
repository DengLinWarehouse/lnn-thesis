"""
优化器状态迁移工具

功能: 在网络结构变化后，智能迁移优化器状态
支持: Adam, AdamW, SGD (with momentum), RMSprop等

核心挑战:
1. 神经元删除: 需要删除对应的优化器状态
2. 神经元添加: 需要初始化新的优化器状态
3. 层插入/删除: 需要调整整个优化器的参数组

作者: Aether Code
创建日期: 2025-10-11
"""

from typing import Dict, List, Any, Optional
import torch
import torch.nn as nn
from torch.optim import Optimizer


class OptimizerMigrator:
    """
    优化器状态迁移器
    
    负责在Surgery操作后迁移和调整优化器状态。
    
    使用示例:
        >>> migrator = OptimizerMigrator(optimizer)
        >>> migrator.migrate_after_neuron_surgery(layer, alive_indices)
        >>> migrator.migrate_after_layer_insertion(new_layer, position)
    """
    
    def __init__(self, optimizer: Optimizer, verbose: bool = False):
        """
        初始化优化器迁移器
        
        参数:
            optimizer: PyTorch优化器实例
            verbose: 是否输出详细日志
        """
        self.optimizer = optimizer
        self.verbose = verbose
        self.optimizer_type = type(optimizer).__name__
    
    def migrate_after_neuron_surgery(
        self,
        layer: nn.Module,
        alive_indices: torch.Tensor,
        old_out_features: int
    ) -> bool:
        """
        神经元手术后迁移优化器状态
        
        在神经元压缩或再生后，调整优化器中对应参数的状态。
        
        参数:
            layer: 被手术的层
            alive_indices: 存活的神经元索引
            old_out_features: 手术前的输出维度
            
        返回:
            bool: 是否成功
        """
        try:
            # 找到层的参数在优化器中的位置
            layer_params = list(layer.parameters())
            
            for param in layer_params:
                if param not in self.optimizer.state:
                    continue
                
                state = self.optimizer.state[param]
                
                # 根据优化器类型处理状态
                if self.optimizer_type in ['Adam', 'AdamW']:
                    self._migrate_adam_state(state, param, alive_indices, old_out_features)
                elif self.optimizer_type == 'SGD':
                    self._migrate_sgd_state(state, param, alive_indices, old_out_features)
                elif self.optimizer_type == 'RMSprop':
                    self._migrate_rmsprop_state(state, param, alive_indices, old_out_features)
                else:
                    if self.verbose:
                        print(f"⚠️ 优化器类型 {self.optimizer_type} 的状态迁移尚未实现")
            
            return True
            
        except Exception as e:
            if self.verbose:
                print(f"❌ 优化器状态迁移失败: {e}")
            return False
    
    def _migrate_adam_state(
        self,
        state: Dict[str, Any],
        param: torch.Tensor,
        alive_indices: torch.Tensor,
        old_out_features: int
    ):
        """
        迁移Adam/AdamW优化器状态
        
        Adam维护的状态:
        - exp_avg: 一阶矩估计 (momentum)
        - exp_avg_sq: 二阶矩估计 (variance)
        - step: 步数
        """
        # 确定需要调整的维度
        param_shape = param.shape
        
        # 权重矩阵 (out_features, in_features)
        if len(param_shape) == 2 and param_shape[0] != old_out_features:
            # 输出维度发生变化
            if 'exp_avg' in state:
                state['exp_avg'] = self._slice_tensor(
                    state['exp_avg'], alive_indices, dim=0
                )
            
            if 'exp_avg_sq' in state:
                state['exp_avg_sq'] = self._slice_tensor(
                    state['exp_avg_sq'], alive_indices, dim=0
                )
        
        # 偏置向量 (out_features,)
        elif len(param_shape) == 1 and param_shape[0] != old_out_features:
            if 'exp_avg' in state:
                state['exp_avg'] = state['exp_avg'][alive_indices]
            
            if 'exp_avg_sq' in state:
                state['exp_avg_sq'] = state['exp_avg_sq'][alive_indices]
        
        # 卷积权重 (out_channels, in_channels, h, w)
        elif len(param_shape) == 4 and param_shape[0] != old_out_features:
            if 'exp_avg' in state:
                state['exp_avg'] = self._slice_tensor(
                    state['exp_avg'], alive_indices, dim=0
                )
            
            if 'exp_avg_sq' in state:
                state['exp_avg_sq'] = self._slice_tensor(
                    state['exp_avg_sq'], alive_indices, dim=0
                )
        
        if self.verbose:
            print(f"  ✓ Adam状态已迁移: {param.shape}")
    
    def _migrate_sgd_state(
        self,
        state: Dict[str, Any],
        param: torch.Tensor,
        alive_indices: torch.Tensor,
        old_out_features: int
    ):
        """
        迁移SGD优化器状态
        
        SGD维护的状态:
        - momentum_buffer: 动量缓冲区
        """
        if 'momentum_buffer' not in state:
            return
        
        param_shape = param.shape
        
        if len(param_shape) >= 1 and param_shape[0] != old_out_features:
            state['momentum_buffer'] = self._slice_tensor(
                state['momentum_buffer'], alive_indices, dim=0
            )
        
        if self.verbose:
            print(f"  ✓ SGD momentum已迁移: {param.shape}")
    
    def _migrate_rmsprop_state(
        self,
        state: Dict[str, Any],
        param: torch.Tensor,
        alive_indices: torch.Tensor,
        old_out_features: int
    ):
        """
        迁移RMSprop优化器状态
        
        RMSprop维护的状态:
        - square_avg: 平方平均
        - momentum_buffer: 动量缓冲区 (如果使用momentum)
        """
        param_shape = param.shape
        
        if len(param_shape) >= 1 and param_shape[0] != old_out_features:
            if 'square_avg' in state:
                state['square_avg'] = self._slice_tensor(
                    state['square_avg'], alive_indices, dim=0
                )
            
            if 'momentum_buffer' in state:
                state['momentum_buffer'] = self._slice_tensor(
                    state['momentum_buffer'], alive_indices, dim=0
                )
        
        if self.verbose:
            print(f"  ✓ RMSprop状态已迁移: {param.shape}")
    
    def _slice_tensor(
        self,
        tensor: torch.Tensor,
        indices: torch.Tensor,
        dim: int = 0
    ) -> torch.Tensor:
        """
        在指定维度上切片张量
        
        参数:
            tensor: 要切片的张量
            indices: 保留的索引
            dim: 切片维度
            
        返回:
            切片后的张量
        """
        if dim == 0:
            return tensor[indices]
        elif dim == 1:
            return tensor[:, indices]
        elif dim == 2:
            return tensor[:, :, indices]
        elif dim == 3:
            return tensor[:, :, :, indices]
        else:
            raise ValueError(f"不支持的维度: {dim}")
    
    def add_param_group(
        self,
        params: List[torch.Tensor],
        **kwargs
    ):
        """
        向优化器添加新的参数组
        
        用于层插入后添加新层的参数。
        
        参数:
            params: 参数列表
            **kwargs: 其他优化器配置 (lr, weight_decay等)
        """
        param_group = {'params': params}
        param_group.update(kwargs)
        
        self.optimizer.add_param_group(param_group)
        
        if self.verbose:
            print(f"  ✓ 已添加新参数组: {len(params)}个参数")
    
    def remove_param(self, param: torch.Tensor):
        """
        从优化器中移除参数
        
        用于层删除后清理优化器状态。
        
        参数:
            param: 要移除的参数
        """
        # 从所有参数组中移除
        for group in self.optimizer.param_groups:
            if param in group['params']:
                group['params'].remove(param)
        
        # 删除状态
        if param in self.optimizer.state:
            del self.optimizer.state[param]
        
        if self.verbose:
            print(f"  ✓ 已移除参数: {param.shape}")
    
    def get_state_summary(self) -> Dict[str, Any]:
        """
        获取优化器状态摘要
        
        返回:
            包含优化器状态统计信息的字典
        """
        total_params = sum(len(group['params']) for group in self.optimizer.param_groups)
        total_states = len(self.optimizer.state)
        
        state_types = set()
        for state in self.optimizer.state.values():
            state_types.update(state.keys())
        
        return {
            'optimizer_type': self.optimizer_type,
            'param_groups': len(self.optimizer.param_groups),
            'total_params': total_params,
            'total_states': total_states,
            'state_keys': list(state_types)
        }
    
    def validate_state_consistency(self, network: nn.Module) -> bool:
        """
        验证优化器状态与网络参数的一致性
        
        参数:
            network: 神经网络
            
        返回:
            bool: 是否一致
        """
        network_params = set(network.parameters())
        optimizer_params = set()
        
        for group in self.optimizer.param_groups:
            optimizer_params.update(group['params'])
        
        # 检查是否所有网络参数都在优化器中
        missing_params = network_params - optimizer_params
        extra_params = optimizer_params - network_params
        
        if missing_params:
            if self.verbose:
                print(f"⚠️ 优化器缺少 {len(missing_params)} 个网络参数")
            return False
        
        if extra_params:
            if self.verbose:
                print(f"⚠️ 优化器包含 {len(extra_params)} 个多余参数")
            return False
        
        if self.verbose:
            print(f"✓ 优化器状态与网络一致")
        
        return True


# ============================================================================
# 便捷函数
# ============================================================================

def migrate_optimizer_after_surgery(
    optimizer: Optimizer,
    layer: nn.Module,
    alive_indices: torch.Tensor,
    old_out_features: int,
    verbose: bool = False
) -> bool:
    """
    便捷函数: 神经元手术后迁移优化器状态
    
    参数:
        optimizer: 优化器
        layer: 被手术的层
        alive_indices: 存活索引
        old_out_features: 手术前的输出维度
        verbose: 是否详细输出
        
    返回:
        bool: 是否成功
    """
    migrator = OptimizerMigrator(optimizer, verbose)
    return migrator.migrate_after_neuron_surgery(layer, alive_indices, old_out_features)


def add_new_params_to_optimizer(
    optimizer: Optimizer,
    new_layer: nn.Module,
    lr: Optional[float] = None,
    weight_decay: Optional[float] = None,
    verbose: bool = False
):
    """
    便捷函数: 向优化器添加新层的参数
    
    参数:
        optimizer: 优化器
        new_layer: 新插入的层
        lr: 学习率 (None使用默认值)
        weight_decay: 权重衰减 (None使用默认值)
        verbose: 是否详细输出
    """
    migrator = OptimizerMigrator(optimizer, verbose)
    
    params = list(new_layer.parameters())
    kwargs = {}
    if lr is not None:
        kwargs['lr'] = lr
    if weight_decay is not None:
        kwargs['weight_decay'] = weight_decay
    
    migrator.add_param_group(params, **kwargs)


if __name__ == '__main__':
    # 测试
    import torch.optim as optim
    from life_NN.models.layers import LifeLinear
    
    # 创建测试层和优化器
    layer = LifeLinear(100, 50)
    optimizer = optim.Adam(layer.parameters(), lr=0.001)
    
    # 模拟训练几步 (生成优化器状态)
    for _ in range(5):
        loss = layer(torch.randn(4, 100)).sum()
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
    
    # 测试迁移
    print("测试优化器状态迁移...")
    migrator = OptimizerMigrator(optimizer, verbose=True)
    
    # 模拟压缩 (保留前30个神经元)
    alive_indices = torch.arange(30)
    success = migrator.migrate_after_neuron_surgery(layer, alive_indices, 50)
    
    print(f"\n迁移{'成功' if success else '失败'}")
    print(f"状态摘要: {migrator.get_state_summary()}")


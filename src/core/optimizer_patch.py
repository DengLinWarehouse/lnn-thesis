import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import List, Dict, Any

class OptimizerPatcher:
    """
    优化器状态热修补工具 (Optimizer State Hot-Patcher)
    
    职责:
        当 Layer 的 Parameter 发生物理形状变化 (Pruning/Regrowth) 时，
        同步修改 Optimizer 内部缓存的状态 (Momentum, Variance)，
        防止 "RuntimeError: size mismatch" 并保持训练动量。
    """
    
    @staticmethod
    def patch_optimizer(
        optimizer: Optimizer, 
        old_param: nn.Parameter, 
        new_param: nn.Parameter, 
        keep_indices: torch.Tensor,
        dim: int = 0
    ):
        """
        执行优化器状态迁移 (针对 Pruning/Slicing 操作)
        
        Args:
            optimizer: 目标优化器
            old_param: 旧的 Parameter 对象 (必须是对象引用)
            new_param: 新的 Parameter 对象
            keep_indices: 保留的索引 (LongTensor)
            dim: 切片维度 (0 for output/row, 1 for input/col)
        """
        # 1. 检查优化器中是否有旧参数的状态
        if old_param not in optimizer.state:
            # 如果没有状态 (例如刚开始训练，或者 SGD without momentum)，
            # 只需要更新 param_groups 中的引用即可
            OptimizerPatcher._replace_param_in_groups(optimizer, old_param, new_param)
            return

        # 2. 提取并切片状态
        old_state = optimizer.state[old_param]
        new_state = {}
        
        # 复制非 Tensor 属性 (如 step)
        if 'step' in old_state:
            new_state['step'] = old_state['step']
            
            # 切片 Tensor 属性 (exp_avg, exp_avg_sq, momentum_buffer 等)
        for key, value in old_state.items():
            if isinstance(value, torch.Tensor):
                # 关键修复: 跳过标量 Tensor (如 step 计数器可能被存为 Tensor)
                if value.dim() == 0:
                    new_state[key] = value.clone()
                    continue

                # 确保 Tensor 在同一设备
                if value.device != keep_indices.device:
                    keep_indices = keep_indices.to(value.device)
                
                # 执行切片: value[indices, ...] 或 value[:, indices, ...]
                if dim == 0:
                    new_state[key] = value.index_select(0, keep_indices).clone()
                elif dim == 1:
                    if value.dim() > 1:
                        new_state[key] = value.index_select(1, keep_indices).clone()
                    else:
                        # 对于 1D Tensor (如 Bias 的某些状态)，dim=1 无效，通常不应发生
                        new_state[key] = value.clone()
            else:
                new_state[key] = value

        # 3. 注入新状态到优化器
        # 关键：必须删除旧 Key，添加新 Key
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
        
        # 4. 更新 param_groups
        OptimizerPatcher._replace_param_in_groups(optimizer, old_param, new_param)

    @staticmethod
    def patch_optimizer_growth(
        optimizer: Optimizer,
        old_param: nn.Parameter,
        new_param: nn.Parameter,
        n_new: int,
        dim: int = 0
    ):
        """
        执行优化器状态迁移 (针对 Regrowth/Concatenation 操作)
        
        策略:
            旧部分: 保留原状态
            新部分: 零初始化 (Zero Init) - 动量为 0，意味着从头开始积累
        """
        if old_param not in optimizer.state:
            OptimizerPatcher._replace_param_in_groups(optimizer, old_param, new_param)
            return

        old_state = optimizer.state[old_param]
        new_state = {}
        
        if 'step' in old_state:
            new_state['step'] = old_state['step']
            
        for key, value in old_state.items():
            if isinstance(value, torch.Tensor):
                # 关键修复: 跳过标量 Tensor
                if value.dim() == 0:
                    new_state[key] = value.clone()
                    continue

                # 构造新部分的形状
                pad_shape = list(value.shape)
                try:
                    # 如果 dim 超出范围 (例如对 1D Bias 做 dim=1 的生长)
                    if dim >= len(pad_shape):
                        new_state[key] = value.clone()
                        continue
                        
                    pad_shape[dim] = n_new
                except IndexError:
                    new_state[key] = value.clone()
                    continue
                
                # 修复方差陷阱：使用层平均方差初始化 exp_avg_sq
                if 'exp_avg_sq' in key:
                    # Calculate mean along the growing dimension to get "average variance"
                    # value shape: [N_old, ...]
                    current_mean = value.mean(dim=dim, keepdim=True) # [1, ...]
                    
                    # Repeat to match n_new size
                    repeat_shape = [1] * len(pad_shape)
                    repeat_shape[dim] = n_new
                    padding = current_mean.repeat(repeat_shape)
                else:
                    # exp_avg (动量) 依然保持为 0，因为新神经元还没有梯度方向
                    padding = torch.zeros(pad_shape, device=value.device, dtype=value.dtype)
                
                # 拼接
                new_state[key] = torch.cat([value, padding], dim=dim)
            else:
                new_state[key] = value
                
        # 注入新状态
        del optimizer.state[old_param]
        optimizer.state[new_param] = new_state
        OptimizerPatcher._replace_param_in_groups(optimizer, old_param, new_param)

    @staticmethod
    def _replace_param_in_groups(optimizer: Optimizer, old_param: nn.Parameter, new_param: nn.Parameter):
        """在优化器的 param_groups 列表中替换参数引用"""
        found = False
        for group in optimizer.param_groups:
            params = group['params']
            for i, p in enumerate(params):
                # 注意：必须用 is 判断对象身份
                if p is old_param:
                    params[i] = new_param
                    found = True
                    # 一个参数通常只在一个 group 中，但为了安全继续检查
        
        if not found:
            # 这种情况不应发生，除非 old_param 本身就不在优化器里
            pass


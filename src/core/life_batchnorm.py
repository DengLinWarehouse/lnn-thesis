import torch
import torch.nn as nn
from torch.optim import Optimizer

# 改为绝对导入 (依赖 sys.path)
from src.core.optimizer_patch import OptimizerPatcher

class LifeBatchNorm2d(nn.BatchNorm2d):
    """
    LifeBatchNorm2d (v2.0 Academic)
    
    具备 "结构可变" 能力的 BatchNorm2d。
    用于配合 LifeConv2d 使用，解决通道数动态变化导致 BN 统计量不匹配的问题。
    """
    
    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1, 
                 affine: bool = True, track_running_stats: bool = True):
        super().__init__(num_features, eps, momentum, affine, track_running_stats)
        
    @torch.no_grad()
    def prune_channels(self, keep_indices: torch.Tensor, optimizer: Optimizer):
        """
        剪除通道。通常由上一层 Conv 的 prune_out_channels 触发。
        """
        if keep_indices.numel() == self.num_features:
            return
            
        device = self.weight.device if self.affine else self.running_mean.device
        keep_indices = keep_indices.to(device)
        
        # 1. Prune Parameters (Affine)
        if self.affine:
            old_weight = self.weight
            old_bias = self.bias
            
            new_weight_data = old_weight.data.index_select(0, keep_indices).clone()
            new_bias_data = old_bias.data.index_select(0, keep_indices).clone()
            
            self.num_features = keep_indices.numel()
            self.weight = nn.Parameter(new_weight_data)
            self.bias = nn.Parameter(new_bias_data)
            
            # Patch Optimizer
            OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=0)
            OptimizerPatcher.patch_optimizer(optimizer, old_bias, self.bias, keep_indices, dim=0)
            
            del old_weight, old_bias
        
        # 2. Prune Running Stats
        if self.track_running_stats:
            self.running_mean = self.running_mean.index_select(0, keep_indices).clone()
            self.running_var = self.running_var.index_select(0, keep_indices).clone()
            
        torch.cuda.empty_cache()

    @torch.no_grad()
    def grow_channels(self, n_new: int, optimizer: Optimizer):
        """
        增加通道。通常由上一层 Conv 的 grow_out_channels 触发。
        """
        if n_new <= 0: return
        
        device = self.weight.device if self.affine else self.running_mean.device
        
        # 1. Grow Parameters (Affine)
        if self.affine:
            old_weight = self.weight
            old_bias = self.bias
            
            # Weight Init: 1.0 (Scale) -> 保持方差不变
            # Bias Init: 0.0 (Shift)
            ext_weight = torch.ones(n_new, device=device)
            ext_bias = torch.zeros(n_new, device=device)
            
            new_weight_data = torch.cat([old_weight.data, ext_weight], dim=0)
            new_bias_data = torch.cat([old_bias.data, ext_bias], dim=0)
            
            self.num_features += n_new
            self.weight = nn.Parameter(new_weight_data)
            self.bias = nn.Parameter(new_bias_data)
            
            # Patch Optimizer (Growth)
            OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=0)
            OptimizerPatcher.patch_optimizer_growth(optimizer, old_bias, self.bias, n_new, dim=0)
            
            del old_weight, old_bias
            
        # 2. Grow Running Stats
        if self.track_running_stats:
            # Mean Init: 0.0 (假设数据已归一化)
            # Var Init: 1.0
            ext_mean = torch.zeros(n_new, device=device)
            ext_var = torch.ones(n_new, device=device)
            
            self.running_mean = torch.cat([self.running_mean, ext_mean], dim=0)
            self.running_var = torch.cat([self.running_var, ext_var], dim=0)
            
        torch.cuda.empty_cache()

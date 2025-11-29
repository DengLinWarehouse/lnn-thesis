import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Union, Tuple, Optional

# 改为绝对导入 (依赖 sys.path)
from src.utils.fisher import FisherImportanceEvaluator
from src.core.optimizer_patch import OptimizerPatcher

class LifeConv2d(nn.Module):
    """
    LifeConv2d (v2.0 Academic)
    
    具备 "结构可变 (Structure Mutable)" 能力的 2D 卷积层。
    支持 Filter Pruning (输出通道剪枝) 和 Channel Pruning (输入通道剪枝)。
    """
    
    def __init__(
        self, 
        in_channels: int, 
        out_channels: int, 
        kernel_size: Union[int, Tuple[int, int]], 
        stride: Union[int, Tuple[int, int]] = 1,
        padding: Union[int, Tuple[int, int]] = 0,
        dilation: Union[int, Tuple[int, int]] = 1,
        groups: int = 1,
        bias: bool = True
    ):
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        
        # 目前仅支持 groups=1 (标准卷积)，暂不支持 Depthwise Conv
        assert groups == 1, "LifeConv2d currently only supports groups=1"
        
        # Parameter: [Out, In, K, K]
        self.weight = nn.Parameter(torch.Tensor(
            out_channels, in_channels, *self.kernel_size
        ))
        
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
            
        # Init
        nn.init.kaiming_normal_(self.weight, mode='fan_out', nonlinearity='relu')
        if self.bias is not None:
            nn.init.zeros_(self.bias)
            
        # Fisher Evaluator
        self.evaluator = FisherImportanceEvaluator(self, beta=0.99)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        if self.training and self.evaluator.hook_handle is None:
            self.evaluator.attach()
        elif not self.training and self.evaluator.hook_handle is not None:
            self.evaluator.detach()
            
        return F.conv2d(
            input, self.weight, self.bias, 
            self.stride, self.padding, self.dilation, self.groups
        )

    @torch.no_grad()
    def prune_out_channels(self, optimizer: Optimizer, keep_indices: Union[torch.Tensor, list]) -> int:
        """
        剪除输出通道 (Filter Pruning)。
        Weight: [Out, In, K, K] -> [k, In, K, K]
        """
        if isinstance(keep_indices, list):
             keep_indices = torch.tensor(keep_indices, dtype=torch.long)

        if keep_indices.numel() == self.out_channels:
            return self.out_channels
            
        device = self.weight.device
        keep_indices = keep_indices.to(device)
        
        old_weight = self.weight
        old_bias = self.bias
        
        # Slicing (dim=0)
        new_weight_data = old_weight.data.index_select(0, keep_indices).clone()
        new_bias_data = None
        if old_bias is not None:
            new_bias_data = old_bias.data.index_select(0, keep_indices).clone()
            
        # Fisher Score sync
        if hasattr(self, 'fisher_score'):
            self.fisher_score = self.fisher_score.index_select(0, keep_indices).clone()
            
        # Reset Parameters
        self.out_channels = keep_indices.numel()
        self.weight = nn.Parameter(new_weight_data)
        if old_bias is not None:
            self.bias = nn.Parameter(new_bias_data)
            
        # Optimizer Patch (dim=0 is safe for 4D tensor)
        OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=0)
        if old_bias is not None:
            OptimizerPatcher.patch_optimizer(optimizer, old_bias, self.bias, keep_indices, dim=0)
            
        del old_weight, old_bias
        torch.cuda.empty_cache()
        return self.out_channels

    @torch.no_grad()
    def prune_in_channels(self, optimizer: Optimizer, keep_indices: Union[torch.Tensor, list]):
        """
        剪除输入通道。通常由上一层的 prune_out_channels 触发。
        Weight: [Out, In, K, K] -> [Out, k, K, K]
        """
        if isinstance(keep_indices, list):
             keep_indices = torch.tensor(keep_indices, dtype=torch.long)

        device = self.weight.device
        keep_indices = keep_indices.to(device)
        
        old_weight = self.weight
        
        # Slicing (dim=1)
        # index_select 支持高维 tensor，只要指定 dim
        new_weight_data = old_weight.data.index_select(1, keep_indices).clone()
        
        # Reset Parameters
        self.in_channels = keep_indices.numel()
        self.weight = nn.Parameter(new_weight_data)
        
        # Optimizer Patch
        OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=1)
        
        # Bias 不受 Input Channel 影响
        
        del old_weight
        torch.cuda.empty_cache()

    @torch.no_grad()
    def grow_out_channels(self, optimizer: Optimizer, n_new: int, strategy='noise') -> int:
        """增加输出通道 (增加 Filter)"""
        if n_new <= 0: return self.out_channels
        
        device = self.weight.device
        old_weight = self.weight
        old_bias = self.bias
        
        # Zero/Small Init
        # Shape: [n_new, In, K, K]
        ext_shape = (n_new, self.in_channels, *self.kernel_size)
        extension_weight = torch.randn(ext_shape, device=device) * 1e-6
        
        new_weight_data = torch.cat([old_weight.data, extension_weight], dim=0)
        
        new_bias_data = None
        if old_bias is not None:
            extension_bias = torch.zeros(n_new, device=device)
            new_bias_data = torch.cat([old_bias.data, extension_bias], dim=0)
            
        # Fisher Sync
        if hasattr(self, 'fisher_score'):
            ext_score = torch.zeros(n_new, device=device)
            self.fisher_score = torch.cat([self.fisher_score, ext_score], dim=0)
            
        # Reset
        self.out_channels += n_new
        self.weight = nn.Parameter(new_weight_data)
        if old_bias is not None:
            self.bias = nn.Parameter(new_bias_data)
            
        # Patch
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=0)
        if old_bias is not None:
            OptimizerPatcher.patch_optimizer_growth(optimizer, old_bias, self.bias, n_new, dim=0)
            
        del old_weight, old_bias
        torch.cuda.empty_cache()
        return self.out_channels

    @torch.no_grad()
    def grow_in_channels(self, optimizer: Optimizer, n_new: int, strategy='noise'):
        """增加输入通道"""
        if n_new <= 0: return
        
        device = self.weight.device
        old_weight = self.weight
        
        # Extension: [Out, n_new, K, K]
        ext_shape = (self.out_channels, n_new, *self.kernel_size)
        extension_weight = torch.randn(ext_shape, device=device) * 1e-6
        
        new_weight_data = torch.cat([old_weight.data, extension_weight], dim=1)
        
        self.in_channels += n_new
        self.weight = nn.Parameter(new_weight_data)
        
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=1)
        
        del old_weight
        torch.cuda.empty_cache()

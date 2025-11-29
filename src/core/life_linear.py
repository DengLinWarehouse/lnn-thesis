import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Optimizer
from typing import Optional, Tuple, Union

# 改为绝对导入 (依赖 sys.path)
from src.utils.fisher import FisherImportanceEvaluator
from src.core.optimizer_patch import OptimizerPatcher

class LifeLinear(nn.Module):
    """
    LifeLinear (v2.0 Academic)
    
    一个具备 "自我重构 (Self-Resizing)" 能力的线性层。
    
    核心功能:
    1. 动态物理剪枝 (Dynamic Physical Pruning)
    2. 动态物理再生 (Dynamic Physical Regrowth)
    3. 自动优化器状态迁移 (Automatic Optimizer State Migration)
    4. Fisher 信息重要性评估
    
    注意: 本层不再使用 Mask，所有操作都是真实的物理显存变动。
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # 标准参数定义
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
            
        # 初始化权重 (Kaiming Normal)
        nn.init.kaiming_normal_(self.weight, nonlinearity='relu')
        if self.bias is not None:
            nn.init.zeros_(self.bias)
            
        # 重要性评估器
        # beta=0.99 意味着我们看重长期的梯度积累
        self.evaluator = FisherImportanceEvaluator(self, beta=0.99)
        
        # 状态标记
        self._is_pruning = False

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        # 必须先确保 Hook 已挂载
        if self.training and self.evaluator.hook_handle is None:
            self.evaluator.attach()
        elif not self.training and self.evaluator.hook_handle is not None:
            self.evaluator.detach()
            
        return F.linear(input, self.weight, self.bias)

    @torch.no_grad()
    def prune_out_dim(self, optimizer: Optimizer, keep_indices: Union[torch.Tensor, list]) -> int:
        """
        物理剪枝：删除 Output 维度上未被 keep_indices 选中的神经元。
        
        Args:
            keep_indices: 要保留的神经元索引 (1D LongTensor)
            optimizer: 必须传入优化器，以便进行状态迁移
            
        Returns:
            int: 剪枝后的神经元数量
        """
        if isinstance(keep_indices, list):
             keep_indices = torch.tensor(keep_indices, dtype=torch.long)

        if keep_indices.numel() == self.out_features:
            return self.out_features # 无变化
            
        device = self.weight.device
        keep_indices = keep_indices.to(device)
        
        # 1. 保存旧参数引用 (用于优化器查找)
        old_weight = self.weight
        old_bias = self.bias
        
        # 2. 物理切片 (Slicing)
        # Weight: [N_out, N_in] -> [k, N_in]
        new_weight_data = old_weight.data.index_select(0, keep_indices).clone()
        new_bias_data = None
        if old_bias is not None:
            new_bias_data = old_bias.data.index_select(0, keep_indices).clone()
            
        # Fisher Score 也需要切片同步
        if hasattr(self, 'fisher_score'):
            self.fisher_score = self.fisher_score.index_select(0, keep_indices).clone()
            
        # 3. 创建新 Parameter 对象
        self.out_features = keep_indices.numel()
        self.weight = nn.Parameter(new_weight_data)
        if old_bias is not None:
            self.bias = nn.Parameter(new_bias_data)
            
        # 4. 执行优化器状态迁移 (Patching)
        # 这一步至关重要，否则 optimizer.step() 会崩溃
        OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=0)
        if old_bias is not None:
            OptimizerPatcher.patch_optimizer(optimizer, old_bias, self.bias, keep_indices, dim=0)
            
        # 5. 显式清理
        del old_weight
        del old_bias
        torch.cuda.empty_cache()
        
        return self.out_features

    @torch.no_grad()
    def grow_out_dim(self, optimizer: Optimizer, n_new: int, strategy='noise') -> int:
        """
        物理再生：在 Output 维度上追加 n_new 个新神经元。
        
        策略:
            Zero Initialization: 权重初始化为极小值/零，动量初始化为零。
            这样新神经元在第一步不会干扰现有的 Loss。
        """
        if n_new <= 0:
            return self.out_features
            
        device = self.weight.device
        
        # 1. 保存旧参数引用
        old_weight = self.weight
        old_bias = self.bias
        
        # 2. 创建新神经元参数 (Zero Init / Near-Zero Init)
        # 使用极小噪声打破对称性
        extension_weight = torch.randn(n_new, self.in_features, device=device) * 1e-6
        
        # 3. 物理拼接
        new_weight_data = torch.cat([old_weight.data, extension_weight], dim=0)
        
        new_bias_data = None
        if old_bias is not None:
            extension_bias = torch.zeros(n_new, device=device)
            new_bias_data = torch.cat([old_bias.data, extension_bias], dim=0)
            
        # Fisher Score 扩展 (新神经元分数为 0)
        if hasattr(self, 'fisher_score'):
            extension_score = torch.zeros(n_new, device=device)
            self.fisher_score = torch.cat([self.fisher_score, extension_score], dim=0)
            
        # 4. 创建新 Parameter
        self.out_features += n_new
        self.weight = nn.Parameter(new_weight_data)
        if old_bias is not None:
            self.bias = nn.Parameter(new_bias_data)
            
        # 5. 优化器状态迁移
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=0)
        if old_bias is not None:
            OptimizerPatcher.patch_optimizer_growth(optimizer, old_bias, self.bias, n_new, dim=0)
            
        # 6. 清理
        del old_weight
        del old_bias
        torch.cuda.empty_cache()
        
        return self.out_features

    @torch.no_grad()
    def prune_in_dim(self, optimizer: Optimizer, keep_indices: Union[torch.Tensor, list]):
        """
        输入维度剪枝 (级联模式下使用)
        当上一层删除了神经元，本层需要删除对应的输入列。
        """
        if isinstance(keep_indices, list):
             keep_indices = torch.tensor(keep_indices, dtype=torch.long)
             
        device = self.weight.device
        keep_indices = keep_indices.to(device)
        
        # 1. 保存旧参数
        old_weight = self.weight
        
        # 2. 物理切片 (Column Slicing)
        # [N_out, N_in] -> [N_out, k]
        new_weight_data = old_weight.data.index_select(1, keep_indices).clone()
        
        # 3. 更新参数
        self.in_features = keep_indices.numel()
        self.weight = nn.Parameter(new_weight_data)
        
        # 4. 优化器迁移 (注意 dim=1)
        OptimizerPatcher.patch_optimizer(optimizer, old_weight, self.weight, keep_indices, dim=1)
        
        # Bias 不需要变，因为它只跟 Output 维度有关
        
        del old_weight
        torch.cuda.empty_cache()

    @torch.no_grad()
    def grow_in_dim(self, optimizer: Optimizer, n_new: int, strategy='noise'):
        """
        输入维度生长 (级联模式下使用)
        当上一层长出了新神经元，本层需要增加对应的输入列。
        """
        if n_new <= 0:
            return
            
        device = self.weight.device
        
        # 1. 保存旧参数
        old_weight = self.weight
        
        # 2. 创建新列 (Column Extension)
        # Weight: [N_out, N_in] -> [N_out, N_in + n_new]
        # 使用 Kaiming Init (虽然上一层输出可能是0，但权重本身需要随机化以便打破对称性)
        extension_weight = torch.randn(self.out_features, n_new, device=device) * 1e-6
        
        # 3. 物理拼接
        new_weight_data = torch.cat([old_weight.data, extension_weight], dim=1)
        
        # 4. 更新参数
        self.in_features += n_new
        self.weight = nn.Parameter(new_weight_data)
        
        # 5. 优化器迁移 (dim=1)
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=1)
        
        # Bias 不需要变
        
        del old_weight
        torch.cuda.empty_cache()

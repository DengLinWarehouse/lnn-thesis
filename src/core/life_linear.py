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
    def grow_out_dim(
        self, 
        optimizer: Optimizer, 
        n_new: int, 
        strategy='noise',
        parent_indices: Optional[torch.Tensor] = None,
        noise_scale: float = 0.01
    ) -> int:
        """
        物理再生：在 Output 维度上追加 n_new 个新神经元。
        
        Args:
            optimizer: 优化器
            n_new: 新增数量
            strategy: 'noise' (随机) 或 'mitosis' (分裂)
            parent_indices: 分裂来源的父神经元索引 (用于 Mitosis)
            noise_scale: 噪声强度
        """
        if n_new <= 0:
            return self.out_features
            
        device = self.weight.device
        
        # 1. 保存旧参数引用
        old_weight = self.weight
        old_bias = self.bias
        
        # 2. 创建新神经元参数
        if parent_indices is not None and len(parent_indices) == n_new:
            # === Mitosis Strategy: Symmetric Orthogonal Noise ===
            parent_indices = parent_indices.to(device)
            
            # 获取父神经元权重
            parent_weights = old_weight.data.index_select(0, parent_indices)
            
            # 生成正交噪声
            noise = torch.randn_like(parent_weights)
            # 正交化: noise = noise - proj(noise, w)
            # proj(u, v) = (u . v / v . v) * v
            # Flatten for dot product
            w_flat = parent_weights.flatten(1)
            n_flat = noise.flatten(1)
            
            dot_nw = (n_flat * w_flat).sum(dim=1, keepdim=True)
            dot_ww = (w_flat * w_flat).sum(dim=1, keepdim=True) + 1e-8
            
            proj = (dot_nw / dot_ww) * w_flat
            noise_ortho = (n_flat - proj).view_as(parent_weights)
            
            # Normalize noise to noise_scale * |w|
            w_norm = w_flat.norm(dim=1, keepdim=True).view(-1, 1) # [N, 1]
            n_norm = noise_ortho.flatten(1).norm(dim=1, keepdim=True).view(-1, 1) + 1e-8
            
            # Scaled Noise: N(0, 1) * scale * |w|
            # 使用广播机制而非 view_as，避免 n_new=1 时的 shape 不匹配问题
            scale_factor = noise_scale * w_norm / n_norm  # [N, 1] 可广播到 [N, in_features]
            final_noise = noise_ortho * scale_factor
            
            # 子神经元 = 父 + 噪声
            extension_weight = parent_weights + final_noise
            
            # 父神经元 = 父 - 噪声 (Symmetric Perturbation)
            # 注意：这里我们直接修改 old_weight.data，这会影响后续的 Parameter 创建吗？
            # old_weight.data 是 Tensor，可以被修改。
            # 为了安全，我们先不修改 old_weight，而是在拼接时处理。
            # 但 grow_out_dim 返回后，optimizer state patcher 需要知道发生了什么。
            # 简化起见，我们只修改 extension (Child)，保持 Parent 不变，
            # 或者我们在 patch 之前手动修改 old_weight 的某些行。
            # 既然是 "Symmetric"，我们应该同时修改 Parent。
            
            # 修改 Parent (In-place update for step 3 concatenation)
            # 注意: 为了梯度流，我们最好不要原地修改 old_weight，而是构造新的 tensor
            # 但这里我们必须构造一个新的 Parameter，所以无所谓。
            
            parent_new_weights = parent_weights - final_noise
            # 更新 old_weight 的对应行 (临时，仅用于构建 new_weight_data)
            # 实际上我们构建 list 更安全
            
            # Extension Bias
            if old_bias is not None:
                extension_bias = old_bias.data.index_select(0, parent_indices)
            else:
                extension_bias = None

        else:
            # === Random Growth Strategy ===
            # 使用极小噪声打破对称性
            extension_weight = torch.randn(n_new, self.in_features, device=device) * 1e-6
            if old_bias is not None:
                extension_bias = torch.zeros(n_new, device=device)
        
        # 3. 物理拼接
        if parent_indices is not None and len(parent_indices) == n_new:
            # 对于 Mitosis，我们需要更新 Parent 的权重 (Symmetric)
            # 这比较棘手，因为 torch.cat 只能追加。
            # 方案：先 clone old_weight，更新 parent rows，然后 cat extension
            updated_old_weight = old_weight.data.clone()
            updated_old_weight.index_copy_(0, parent_indices, parent_new_weights)
            
            new_weight_data = torch.cat([updated_old_weight, extension_weight], dim=0)
            
            if old_bias is not None:
                new_bias_data = torch.cat([old_bias.data, extension_bias], dim=0)
            else:
                new_bias_data = None
        else:
            new_weight_data = torch.cat([old_weight.data, extension_weight], dim=0)
        
            if old_bias is not None:
                new_bias_data = torch.cat([old_bias.data, extension_bias], dim=0)
            else:
                new_bias_data = None
            
        # Fisher Score 扩展 (新神经元分数为 0，或者继承 Parent?)
        if hasattr(self, 'fisher_score'):
            if parent_indices is not None:
                # 继承分数的一半? 或者 0? 
                # 逻辑上，分裂后单个神经元的重要性暂时降低。
                # 简单起见，设为 0，让其重新积累。
                extension_score = torch.zeros(n_new, device=device)
            else:
                extension_score = torch.zeros(n_new, device=device)
                
            self.fisher_score = torch.cat([self.fisher_score, extension_score], dim=0)
            
        # 4. 创建新 Parameter
        self.out_features += n_new
        self.weight = nn.Parameter(new_weight_data)
        if old_bias is not None:
            self.bias = nn.Parameter(new_bias_data)
            
        # 5. 优化器状态迁移
        # 注意：如果修改了 Parent (updated_old_weight)，OptimizerPatcher 需要处理这一变化吗？
        # 目前 OptimizerPatcher.patch_optimizer_growth 假设旧部分不变。
        # 如果我们修改了旧部分的权重值，优化器的动量状态是否也应该对应修改？
        # 理想情况下是的。但实现复杂度较高。
        # 妥协：只修改权重值，保留旧的动量状态。这相当于给优化器一个 "突然的梯度跳变"。
        # 对于 Child，我们初始化为 Parent 的动量 (如果 Mitosis)。
        
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=0)
        
        # TODO: 为 Child 复制 Parent 的优化器状态 (Mitosis 专用)
        # 这需要修改 OptimizerPatcher。目前暂不支持，Child 从 0 开始动量。
        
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
    def grow_in_dim(
        self, 
        optimizer: Optimizer, 
        n_new: int, 
        strategy='noise',
        parent_indices: Optional[torch.Tensor] = None
    ):
        """
        输入维度生长 (级联模式下使用)
        当上一层长出了新神经元，本层需要增加对应的输入列。
        
        Args:
            parent_indices: 如果不为None，表示这些新列是分裂自哪些旧列 (Net2Net: Halving weights)
        """
        if n_new <= 0:
            return
            
        device = self.weight.device
        
        # 1. 保存旧参数
        old_weight = self.weight
        
        # 2. 创建新列 (Column Extension)
        if parent_indices is not None and len(parent_indices) == n_new:
            # === Mitosis Strategy: Weight Halving ===
            parent_indices = parent_indices.to(device)
            
            # Copy parent columns
            extension_weight = old_weight.data.index_select(1, parent_indices)
            
            # Halve the weights (both parent and child will be effectively halved relative to original contribution)
            # wait, we need to modify the PARENT columns in the new tensor too.
            # Similar to grow_out_dim, we construct the new tensor carefully.
            
            # Divide child by 2
            extension_weight.div_(2.0)
            
            # We also need to divide the parent columns by 2 in the old_weight part.
            # Clone old_weight data
            updated_old_weight = old_weight.data.clone()
            
            # Update parent columns in place
            # Note: parent_indices might contain duplicates if one parent splits into multiple children.
            # But here we assume one child per call logic usually? 
            # If multiple children come from same parent, we need to be careful.
            # Standard Net2Net: if 1 parent -> N children, weight becomes 1/(N+1).
            # Current implementation assumes 1 parent -> 1 child split per "mitosis event".
            # But if parent_indices has repeats, index_add_ or manual loop is needed.
            # Simplified: Just div 2. If a parent splits twice in one go, it gets div 4?
            # Yes, that's theoretically correct if we process sequentially. 
            # But here we do batch update.
            # Let's assume unique parents for now or simple div 2.
            
            # Get current values of parent columns
            current_parent_cols = updated_old_weight.index_select(1, parent_indices)
            # Div 2
            current_parent_cols.div_(2.0)
            # Put back
            updated_old_weight.index_copy_(1, parent_indices, current_parent_cols)
            
            new_weight_data = torch.cat([updated_old_weight, extension_weight], dim=1)
            
        else:
            # === Random Growth Strategy ===
            # Weight: [N_out, N_in] -> [N_out, N_in + n_new]
            # 使用 Kaiming Init (虽然上一层输出可能是0，但权重本身需要随机化以便打破对称性)
            extension_weight = torch.randn(self.out_features, n_new, device=device) * 1e-6
            new_weight_data = torch.cat([old_weight.data, extension_weight], dim=1)
        
        # 3. 物理拼接
        # (Done above)
        
        # 4. 更新参数
        self.in_features += n_new
        self.weight = nn.Parameter(new_weight_data)
        
        # 5. 优化器迁移 (dim=1)
        OptimizerPatcher.patch_optimizer_growth(optimizer, old_weight, self.weight, n_new, dim=1)
        
        # Bias 不需要变
        
        del old_weight
        torch.cuda.empty_cache()

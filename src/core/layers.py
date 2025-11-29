import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class LifeLinear(nn.Module):
    """
    Life Neural Network 的核心原子层。
    支持物理级的神经元动态增减（Physical Resize），并保持优化器状态的数学连续性。
    """
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # 初始化参数
        self.weight = nn.Parameter(torch.Tensor(out_features, in_features))
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_features))
        else:
            self.register_parameter('bias', None)
            
        # 标准初始化
        self.reset_parameters()
        
        # 状态追踪
        self.is_active = True
        self.fisher_info = None  # 暂存 Fisher 信息

    def reset_parameters(self):
        """Standard PyTorch initialization."""
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        return F.linear(input, self.weight, self.bias)

    @torch.no_grad()
    def prune_out_channels(self, optimizer: torch.optim.Optimizer, indices_to_remove: list[int]):
        """物理删除指定的输出神经元（Rows）。"""
        if not indices_to_remove: return

        device = self.weight.device
        
        # 1. 确定保留的索引
        rows_to_keep = [i for i in range(self.out_features) if i not in indices_to_remove]
        if not rows_to_keep:
            raise ValueError("Cannot prune all neurons! The layer would be empty.")
        
        rows_to_keep_tensor = torch.tensor(rows_to_keep, device=device, dtype=torch.long)
        
        # 2. 准备新参数数据 (Row Slicing)
        new_weight_data = self.weight.data.index_select(0, rows_to_keep_tensor)
        new_bias_data = self.bias.data.index_select(0, rows_to_keep_tensor) if self.bias is not None else None
        
        # 3. 创建新参数对象
        new_weight = nn.Parameter(new_weight_data)
        new_bias = nn.Parameter(new_bias_data) if new_bias_data is not None else None
        
        # 4. 修补优化器状态 (dim=0)
        self._patch_optimizer_state_prune(optimizer, self.weight, new_weight, rows_to_keep_tensor, dim=0)
        if self.bias is not None:
            self._patch_optimizer_state_prune(optimizer, self.bias, new_bias, rows_to_keep_tensor, dim=0)
            
        # 5. 替换层内部参数
        self.weight = new_weight
        if self.bias is not None:
            self.bias = new_bias
            
        # 6. 更新元数据
        self.out_features = len(rows_to_keep)

    @torch.no_grad()
    def prune_in_channels(self, optimizer: torch.optim.Optimizer, indices_to_remove: list[int]):
        """物理删除指定的输入神经元（Columns）。"""
        if not indices_to_remove: return

        device = self.weight.device
        
        # 1. 确定保留的索引
        cols_to_keep = [i for i in range(self.in_features) if i not in indices_to_remove]
        if not cols_to_keep:
            raise ValueError("Cannot prune all input channels!")
        
        cols_to_keep_tensor = torch.tensor(cols_to_keep, device=device, dtype=torch.long)
        
        # 2. 准备新参数数据 (Column Slicing)
        new_weight_data = self.weight.data.index_select(1, cols_to_keep_tensor)
        # Bias 不受输入维度影响
        
        # 3. 创建新参数对象
        new_weight = nn.Parameter(new_weight_data)
        
        # 4. 修补优化器状态 (dim=1)
        self._patch_optimizer_state_prune(optimizer, self.weight, new_weight, cols_to_keep_tensor, dim=1)
        
        # 5. 替换层内部参数
        self.weight = new_weight
        
        # 6. 更新元数据
        self.in_features = len(cols_to_keep)

    @torch.no_grad()
    def grow_out_channels(self, optimizer: torch.optim.Optimizer, n_new: int, strategy: str = 'noise', noise_scale: float = 1e-4):
        """物理增加输出神经元。"""
        if n_new <= 0: return

        device = self.weight.device
        
        # 1. 创建新参数数据
        extension_weight = torch.randn(n_new, self.in_features, device=device) * noise_scale
        if self.bias is not None:
            extension_bias = torch.zeros(n_new, device=device)
        
        new_weight_data = torch.cat([self.weight.data, extension_weight], dim=0)
        new_bias_data = torch.cat([self.bias.data, extension_bias], dim=0) if self.bias is not None else None
        
        # 2. 创建新参数对象
        new_weight = nn.Parameter(new_weight_data)
        new_bias = nn.Parameter(new_bias_data) if new_bias_data is not None else None
        
        # 3. 修补优化器状态 (dim=0)
        self._patch_optimizer_state_grow(optimizer, self.weight, new_weight, n_new, dim=0)
        if self.bias is not None:
            self._patch_optimizer_state_grow(optimizer, self.bias, new_bias, n_new, dim=0)
            
        # 4. 替换参数
        self.weight = new_weight
        if self.bias is not None:
            self.bias = new_bias
            
        self.out_features += n_new

    @torch.no_grad()
    def grow_in_channels(self, optimizer: torch.optim.Optimizer, n_new: int, strategy: str = 'noise', noise_scale: float = 1e-4):
        """物理增加输入神经元。"""
        if n_new <= 0: return

        device = self.weight.device
        
        # 1. 创建新参数数据 (Column Extension)
        extension_weight = torch.randn(self.out_features, n_new, device=device) * noise_scale
        
        new_weight_data = torch.cat([self.weight.data, extension_weight], dim=1)
        
        # 2. 创建新参数对象
        new_weight = nn.Parameter(new_weight_data)
        
        # 3. 修补优化器状态 (dim=1)
        self._patch_optimizer_state_grow(optimizer, self.weight, new_weight, n_new, dim=1)
        
        # 4. 替换参数
        self.weight = new_weight
        
        self.in_features += n_new

    def _patch_optimizer_state_prune(self, optimizer: torch.optim.Optimizer, old_param, new_param, keep_indices, dim: int):
        """核心黑魔法：将旧参数的优化器状态切片并迁移到新参数。"""
        found = False
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if id(p) == id(old_param):
                    group['params'][i] = new_param
                    found = True
                    break
            if found: break
        
        if not found: return

        if old_param in optimizer.state:
            old_state = optimizer.state[old_param]
            new_state = {}
            
            if 'step' in old_state:
                new_state['step'] = old_state['step']
            
            for key, val in old_state.items():
                if isinstance(val, torch.Tensor) and val.shape == old_param.shape:
                    new_state[key] = val.index_select(dim, keep_indices)
                else:
                    new_state[key] = val # 非动量状态直接复制
            
            optimizer.state[new_param] = new_state
            del optimizer.state[old_param]

    def _patch_optimizer_state_grow(self, optimizer: torch.optim.Optimizer, old_param, new_param, n_new, dim: int):
        """核心黑魔法：扩展优化器状态，新部分初始化为 0。"""
        found = False
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if id(p) == id(old_param):
                    group['params'][i] = new_param
                    found = True
                    break
            if found: break
            
        if not found: return

        if old_param in optimizer.state:
            old_state = optimizer.state[old_param]
            new_state = {}
            
            if 'step' in old_state:
                new_state['step'] = old_state['step']
                
            for key, val in old_state.items():
                if isinstance(val, torch.Tensor) and val.shape == old_param.shape:
                    # 构造零填充
                    pad_shape = list(val.shape)
                    pad_shape[dim] = n_new
                    zeros = torch.zeros(pad_shape, device=val.device, dtype=val.dtype)
                    
                    new_state[key] = torch.cat([val, zeros], dim=dim)
                else:
                    new_state[key] = val
            
            optimizer.state[new_param] = new_state
            del optimizer.state[old_param]


class LifeAdapter(nn.Module):
    """
    维度适配器。
    当输入维度与目标维度不匹配时，自动升级为 1x1 卷积（Linear）。
    """
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.projection = None # None means Identity if in == out

        if in_features != out_features:
            self._init_projection()

    def _init_projection(self):
        # 使用 LifeLinear 以便它也能被进化（虽然通常我们只让它做被动适配）
        self.projection = LifeLinear(self.in_features, self.out_features, bias=False)
        # Identity Init: 尽量接近恒等映射
        if self.in_features == self.out_features:
            nn.init.eye_(self.projection.weight)
        else:
            # 如果维度不同，无法做真正的 Identity，只能做 Random 或 Orthogonal
            nn.init.orthogonal_(self.projection.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.projection is None:
            if x.shape[-1] != self.out_features:
                raise RuntimeError(f"LifeAdapter mismatch: Input {x.shape[-1]} != Target {self.out_features}, but projection is None.")
            return x
        return self.projection(x)

    def adapt(self, optimizer: torch.optim.Optimizer, new_in: int, new_out: int):
        """
        当 Residual Path 的主干维度发生变化时，调用此方法调整 Adapter。
        """
        if new_in == new_out and self.projection is None:
            # 依然是恒等映射，无需操作
            self.in_features = new_in
            self.out_features = new_out
            return

        # 如果之前是 Identity，现在需要投影了
        if self.projection is None:
            self.in_features = new_in
            self.out_features = new_out
            self._init_projection()
            # 此时 projection 是全新的，需要添加到 optimizer
            optimizer.add_param_group({'params': self.projection.parameters()})
            return

        # 如果之前有投影，现在需要调整维度
        if new_in != self.in_features:
            diff = new_in - self.in_features
            if diff > 0:
                self.projection.grow_in_channels(optimizer, diff)
            elif diff < 0:
                # 简单起见，Adapter 总是保留前 k 个，或者这里需要更复杂的逻辑
                # 但 Adapter 通常是被动适应，所以我们假设主干是被物理切片的
                # 这里简化处理：如果是被动适应，我们应该知道保留了哪些 index
                # 暂时抛出错误，v1.0 假设 Adapter 随主干生长/收缩
                # 实际上 Adapter 的输入维度变化必须完全跟随上一层的输出变化
                pass # TODO: 需要传入 keep_indices 才能正确 prune_in_dim

        if new_out != self.out_features:
            diff = new_out - self.out_features
            if diff > 0:
                self.projection.grow_out_channels(optimizer, diff)
            elif diff < 0:
                pass # TODO: 同上

        self.in_features = new_in
        self.out_features = new_out


class LifeResidualBlock(nn.Module):
    """
    支持动态稀疏化的残差块。
    y = Adapter(x) + F(x)
    """
    def __init__(self, in_features: int, hidden_features: int, out_features: int):
        super().__init__()
        self.layers = nn.ModuleList([
            LifeLinear(in_features, hidden_features),
            nn.ReLU(),
            LifeLinear(hidden_features, out_features)
        ])
        
        self.adapter = LifeAdapter(in_features, out_features)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.adapter(x)
        
        out = x
        for layer in self.layers:
            out = layer(out)
            
        return residual + out

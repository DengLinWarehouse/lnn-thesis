"""
生命线性层实现

实现了具有生命机制的线性层LifeLinear，支持：
- 神经元级别的生命值管理
- 动态神经元剪枝和再生
- 重要性评估和EMA统计
- 结构手术操作
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LifeLinear(nn.Module):
    """
    具有生命机制的线性层
    
    这是LNN的核心组件，在传统线性层基础上增加了生命机制：
    1. 每个输出神经元都有一个LifeScore（生命值）
    2. 根据神经元的重要性动态调整LifeScore
    3. 支持在线掩码：训练时屏蔽生命值低的神经元
    4. 支持结构重建：移除死亡神经元，添加新神经元
    
    这是根据life_neural_network.md文档实现的精简版本。
    """

    def __init__(
        self,
        in_features: int,          # 输入特征数
        out_features: int,         # 输出特征数（神经元数量）
        bias: bool = True,         # 是否使用偏置项
        life_init: float = 1.0,    # 生命值初始值
        life_min: float = 0.0,     # 生命值下限
        life_max: float = 10.0,    # 生命值上限
        life_decay: float = 1e-3,  # 生命值自然衰减率
        ema_alpha: float = 0.9,    # 重要性指数移动平均系数
        ema_input_alpha: float = 0.95,  # 输入幅度EMA系数
        death_threshold: float = 0.1,   # 死亡阈值（低于此值的神经元被认为死亡）
        kill_fraction_max: float = 0.1, # 每次最多杀死的神经元比例
        name: Optional[str] = None,      # 层名称（用于调试）
    ) -> None:
        """
        初始化生命线性层
        
        参数说明：
        - in_features: 输入特征维度
        - out_features: 输出特征维度（即神经元数量）
        - life_init: 每个神经元的初始生命值
        - life_decay: 生命值每步的自然衰减量
        - ema_alpha: 用于计算神经元重要性的指数移动平均系数
        - death_threshold: 神经元被认为死亡的生命值阈值
        """
        super().__init__()
        # 保存层的基本信息
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.name = name or f"LifeLinear({in_features}->{out_features})"

        # 初始化权重和偏置参数（与普通线性层相同）
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.empty(out_features)) if bias else None
        # 使用Kaiming初始化，适合线性层
        nn.init.kaiming_normal_(self.weight, nonlinearity="linear")
        if self.bias is not None:
            nn.init.zeros_(self.bias)  # 偏置初始化为0

        # 初始化生命机制相关的缓冲区（buffer）
        # 这些不是可训练参数，但会随模型保存/加载
        self.register_buffer("life", torch.full((out_features,), float(life_init)))  # 每个神经元的生命值
        self.register_buffer("alive_mask", torch.ones(out_features, dtype=torch.bool))  # 每个神经元是否活着的掩码
        self.register_buffer("ema_importance", torch.zeros(out_features))  # 每个神经元的重要性EMA
        self.register_buffer("ema_input_magnitude", torch.zeros(in_features))  # 输入特征幅度的EMA

        # 保存生命机制的超参数
        self.life_min = float(life_min)                    # 生命值下限
        self.life_max = float(life_max)                    # 生命值上限
        self.life_decay = float(life_decay)                # 生命值每步衰减量
        self.ema_alpha = float(ema_alpha)                  # 重要性EMA系数
        self.ema_input_alpha = float(ema_input_alpha)      # 输入幅度EMA系数
        self.death_threshold = float(death_threshold)      # 死亡阈值
        self.kill_fraction_max = float(kill_fraction_max)  # 每次最多杀死的比例
        self.life_init_default = float(life_init)  # 保存初始生命值，用于新神经元的初始化

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播函数
        
        在训练模式下，这个函数会：
        1. 更新输入特征的幅度EMA（指数移动平均）
        2. 执行线性变换
        3. 注册重要性计算的反向传播hook
        4. 应用活着掩码（屏蔽死亡神经元）
        
        参数:
            x: 输入张量，形状为[batch_size, in_features]或其他兼容形状
        
        返回:
            输出张量，形状为[batch_size, out_features]
        """
        # 在训练模式下更新输入特征的幅度EMA
        if self.training:
            with torch.no_grad():  # 不计算梯度，提高效率
                # 处理不同形状的输入，计算每个特征的平均幅度
                if x.dim() == 2 and x.size(1) == self.in_features:
                    stat = x.detach().abs().mean(dim=0)  # 标准情况：[batch, features]
                else:
                    # 处理其他形状，如CNN的输出等
                    stat = x.detach().abs().reshape(-1, self.in_features).mean(dim=0)
                # 更新输入幅度的指数移动平均
                self.ema_input_magnitude.mul_(self.ema_input_alpha).add_(stat * (1.0 - self.ema_input_alpha))
        
        # 执行线性变换：z = x @ W^T + b
        z = F.linear(x, self.weight, self.bias)
        
        # 在训练模式下注册重要性计算的hook
        if self.training and z.requires_grad:
            self._attach_importance_hook(z)
        
        # 应用活着掩码，屏蔽死亡神经元的输出
        if self.alive_mask is not None:
            z = z * self.alive_mask.to(z.dtype).view(1, -1)
        return z

    def _attach_importance_hook(self, z: torch.Tensor) -> None:
        """
        注册重要性计算的反向传播hook
        
        这个hook会在反向传播时被调用，计算每个神经元的重要性。
        重要性 = |激活值| * |梯度|，表示该神经元对损失的影响程度。
        
        参数:
            z: 输出张量，需要注册hook
        """
        z_detached = z.detach()  # 分离计算图，避免影响梯度计算

        def hook_fn(grad: torch.Tensor) -> None:
            """反向传播hook函数"""
            with torch.no_grad():  # 不计算梯度
                # 计算重要性：激活值绝对值 * 梯度绝对值
                # 处理不同形状的张量，确保正确的维度对齐
                z_abs = z_detached.abs()
                grad_abs = grad.abs()
                
                # 将张量reshape为2D进行计算: [batch*seq, features]
                if z_abs.dim() > 2:
                    z_abs = z_abs.reshape(-1, z_abs.size(-1))
                if grad_abs.dim() > 2:
                    grad_abs = grad_abs.reshape(-1, grad_abs.size(-1))
                
                # 确保两个张量的形状匹配
                if z_abs.shape != grad_abs.shape:
                    # 如果还是不匹配，可能是因为输出维度不同，只取最后一个维度
                    min_dim = min(z_abs.size(-1), grad_abs.size(-1))
                    z_abs = z_abs[..., :min_dim]
                    grad_abs = grad_abs[..., :min_dim]
                
                # 计算重要性，对batch维度求平均
                imp = (z_abs * grad_abs).mean(dim=0)
                
                # 确保重要性张量的形状与ema_importance匹配
                if imp.numel() != self.ema_importance.numel():
                    # 如果元素数量不匹配，截取或填充
                    if imp.numel() > self.ema_importance.numel():
                        imp = imp[:self.ema_importance.numel()]
                    else:
                        # 如果imp太小，用0填充
                        padded_imp = torch.zeros_like(self.ema_importance)
                        padded_imp[:imp.numel()] = imp
                        imp = padded_imp
                
                # 确保形状完全匹配
                imp = imp.reshape(self.ema_importance.shape)
                
                # 更新重要性的指数移动平均
                self.ema_importance.mul_(self.ema_alpha).add_(imp * (1.0 - self.ema_alpha))

        # 注册hook函数
        z.register_hook(hook_fn)

    @torch.no_grad()
    def step_life(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        更新神经元生命值并识别死亡神经元
        
        这是LNN的核心机制之一。根据神经元的重要性来调整其生命值：
        - 重要的神经元生命值增加
        - 不重要的神经元生命值减少
        - 生命值低于阈值的神经元被标记为死亡
        
        返回:
            Tuple[torch.Tensor, torch.Tensor]: (活着的神经元索引, 死亡的神经元索引)
        """
        # 如果kill_fraction_max为0，说明这一层被明确保护不被剪枝
        # 返回所有活跃的索引和空的死亡索引
        if self.kill_fraction_max == 0.0:
            d = self.life.device
            return torch.where(self.alive_mask)[0].to(d), torch.arange(0, device=d)

        # 获取重要性EMA
        u = self.ema_importance
        if u.numel() == 0:  # 如果没有重要性数据，返回空索引
            d = self.life.device
            return torch.arange(0, device=d), torch.arange(0, device=d)
        
        # 标准化重要性分数（z-score标准化，防止nan传播）
        u_mean, u_std = u.mean(), u.std().clamp_min(1e-6)  # 防止除零
        
        # 修复：检查并处理nan值
        if torch.isnan(u_mean) or torch.isnan(u_std) or torch.any(torch.isnan(u)):
            # 如果存在nan值，使用零重要性作为安全默认值
            u_norm = torch.zeros_like(u)
        else:
            u_norm = (u - u_mean) / u_std
        
        # 更新生命值：自然衰减 + 重要性调整
        life_new = self.life * (1.0 - self.life_decay)  # 自然衰减
        # 重要性高的神经元生命值增加0.10，重要性低的减少0.05
        life_new = life_new + 0.10 * torch.clamp(u_norm, min=0.0) - 0.05 * torch.clamp(-u_norm, min=0.0)
        # 限制生命值在[life_min, life_max]范围内
        life_new = life_new.clamp(self.life_min, self.life_max)
        self.life.copy_(life_new)

        # 识别死亡神经元（生命值低于阈值）
        dead_mask = self.life < self.death_threshold
        num_out = self.out_features
        # 计算本次最多可以杀死的神经元数量
        max_kill = max(1, int(self.kill_fraction_max * num_out))
        dead_indices = torch.where(dead_mask)[0]
        
        # 如果死亡神经元数量超过限制，选择生命值最低的几个
        if dead_indices.numel() > max_kill:
            order_within_dead = torch.argsort(self.life[dead_mask])
            dead_indices = dead_indices[order_within_dead[:max_kill]]
        
        # 更新活着掩码，将死亡神经元标记为False
        if dead_indices.numel() > 0:
            self.alive_mask[dead_indices] = False
            # 安全检查：确保至少有一个神经元存活
            if not torch.any(self.alive_mask):
                best_idx = torch.argmax(self.life)  # 找到生命值最高的神经元
                self.alive_mask[best_idx] = True    # 让它存活
        
        # 获取所有活着的神经元索引
        alive_indices = torch.where(self.alive_mask)[0]
        return alive_indices, dead_indices

    @torch.no_grad()
    def compact_out(self) -> Tuple["LifeLinear", torch.Tensor]:
        """
        压缩输出层：移除死亡神经元，创建新的紧凑层
        
        这是LNN结构重建的核心操作之一。将死亡的神经元从网络中物理移除，
        创建一个只包含活着神经元的新层，从而减少网络参数和计算量。
        
        返回:
            Tuple["LifeLinear", torch.Tensor]: (新的紧凑层, 保留的神经元索引)
        """
        # 获取所有活着的神经元索引
        alive_idx = torch.where(self.alive_mask)[0]
        
        # 安全检查：如果没有活着的神经元，保留生命值最高的一个
        if alive_idx.numel() == 0 and self.out_features > 0:
            _, best_idx = torch.max(self.life, dim=0)
            alive_idx = best_idx.view(1)
        
        # 如果所有神经元都活着，直接返回当前层
        if alive_idx.numel() == self.out_features:
            return self, alive_idx
        
        # 创建新的紧凑层，只包含活着的神经元
        new_layer = LifeLinear(
            in_features=self.in_features,
            out_features=int(alive_idx.numel()),  # 新层的神经元数量
            bias=self.bias is not None,
            life_init=self.life_init_default,
            life_min=self.life_min,
            life_max=self.life_max,
            life_decay=self.life_decay,
            ema_alpha=self.ema_alpha,
            ema_input_alpha=self.ema_input_alpha,
            death_threshold=self.death_threshold,
            kill_fraction_max=self.kill_fraction_max,
            name=self.name + "[compact]",  # 标记为压缩后的层
        )
        
        # 将新层移到相同的设备和数据类型
        new_layer.to(device=self.weight.device, dtype=self.weight.dtype)
        
        # 复制活着神经元的权重和偏置
        new_layer.weight.copy_(self.weight[alive_idx, :])
        if self.bias is not None:
            new_layer.bias.copy_(self.bias[alive_idx])
        
        # 复制活着神经元的生命值和重要性信息
        new_layer.life.copy_(self.life[alive_idx].clamp(self.life_min, self.life_max))
        new_layer.alive_mask.copy_(torch.ones_like(new_layer.alive_mask, dtype=torch.bool))
        new_layer.ema_importance.copy_(self.ema_importance[alive_idx])
        new_layer.ema_input_magnitude.copy_(self.ema_input_magnitude)
        
        return new_layer, alive_idx

    @torch.no_grad()
    def shrink_input_inplace(self, keep_input_indices: torch.Tensor) -> None:
        """
        就地收缩输入维度：移除不需要的输入特征
        
        当前一层的神经元被移除时，需要相应地调整当前层的输入维度。
        这个方法直接修改当前层的权重矩阵，移除对应的输入连接。
        
        参数:
            keep_input_indices: 要保留的输入特征索引
        """
        # 确保索引在正确的设备上
        keep_input_indices = keep_input_indices.to(self.weight.device)
        # 提取要保留的权重列
        new_w = self.weight[:, keep_input_indices].contiguous()
        # 就地替换权重矩阵
        self.weight.set_(new_w)
        # 更新输入特征数量
        self.in_features = int(keep_input_indices.numel())
        # 相应地调整输入幅度EMA
        new_ema = self.ema_input_magnitude[keep_input_indices].contiguous()
        self.ema_input_magnitude.set_(new_ema)

    @torch.no_grad()
    def expand_input_inplace(self, num_new: int, init_scale: float = 0.1) -> None:
        """
        就地扩展输入维度：添加新的输入特征连接
        
        当前一层添加了新神经元时，需要相应地扩展当前层的输入维度。
        这个方法为新的输入特征添加权重连接。
        
        参数:
            num_new: 要添加的新输入特征数量
            init_scale: 新权重的初始化缩放因子
        """
        if num_new <= 0:
            return
        
        # 获取设备和数据类型
        device, dtype = self.weight.device, self.weight.dtype
        # 创建新的权重列
        new_cols = torch.empty(self.out_features, num_new, device=device, dtype=dtype)
        # 使用Kaiming初始化
        nn.init.kaiming_normal_(new_cols, nonlinearity="linear")
        # 应用缩放因子，通常新权重初始化得较小
        new_cols.mul_(float(init_scale))
        # 将新权重列拼接到现有权重矩阵
        self.weight.set_(torch.cat([self.weight, new_cols], dim=1))
        # 更新输入特征数量
        self.in_features = int(self.weight.size(1))
        # 为新输入特征添加EMA统计
        new_ema = torch.zeros(num_new, device=device, dtype=self.ema_input_magnitude.dtype)
        self.ema_input_magnitude.set_(torch.cat([self.ema_input_magnitude, new_ema], dim=0))

    @torch.no_grad()
    def grow_out(
        self,
        num_new: int,
        init_mode: str = "targeted",
        input_bias_gamma: float = 1.0,
        init_scale: float = 1.0,
        birth_life: Optional[float] = None,
    ) -> "LifeLinear":
        """
        输出层增长：添加新的神经元
        
        这是LNN"重生"机制的核心实现。当网络被过度剪枝时，
        通过添加新神经元来恢复网络的表达能力。
        
        参数:
            num_new: 要添加的新神经元数量
            init_mode: 初始化模式，"targeted"表示基于输入重要性的目标初始化
            input_bias_gamma: 输入偏置的幂次参数，用于调整输入重要性的分布
            init_scale: 新权重的缩放因子
            birth_life: 新神经元的初始生命值，如果为None则自动计算
        
        返回:
            LifeLinear: 包含新神经元的扩展层
        """
        if num_new <= 0:
            return self
        
        # 计算新层的输出神经元数量
        new_out = self.out_features + int(num_new)
        
        # 创建扩展后的新层
        new_layer = LifeLinear(
            in_features=self.in_features,
            out_features=new_out,
            bias=self.bias is not None,
            life_init=self.life_init_default,
            life_min=self.life_min,
            life_max=self.life_max,
            life_decay=self.life_decay,
            ema_alpha=self.ema_alpha,
            ema_input_alpha=self.ema_input_alpha,
            death_threshold=self.death_threshold,
            kill_fraction_max=self.kill_fraction_max,
            name=self.name + "[regrow]",  # 标记为重生后的层
        )
        
        # 将新层移到相同的设备和数据类型
        new_layer.to(device=self.weight.device, dtype=self.weight.dtype)
        
        # 复制现有神经元的所有信息到新层的前半部分
        new_layer.weight[:self.out_features, :].copy_(self.weight)
        if self.bias is not None:
            new_layer.bias[:self.out_features].copy_(self.bias)
        # 修复：清理现有生命值中的nan
        cleaned_life = torch.where(torch.isnan(self.life), 
                                 torch.tensor(self.life_init_default, device=self.life.device), 
                                 self.life)
        new_layer.life[:self.out_features].copy_(cleaned_life)
        new_layer.alive_mask[:self.out_features].copy_(self.alive_mask)
        new_layer.ema_importance[:self.out_features].copy_(self.ema_importance)
        new_layer.ema_input_magnitude.copy_(self.ema_input_magnitude)
        # 为新神经元创建权重矩阵
        w_new = torch.empty(num_new, self.in_features, device=self.weight.device, dtype=self.weight.dtype)
        # 使用Kaiming初始化
        nn.init.kaiming_normal_(w_new, nonlinearity="linear")
        
        # 如果使用目标初始化模式，根据输入重要性调整权重
        if init_mode == "targeted":
            inp = self.ema_input_magnitude  # 获取输入特征的重要性
            inp = inp / (inp.mean() + 1e-6)  # 标准化
            # 如果指定了幂次参数，调整重要性分布
            if input_bias_gamma != 1.0:
                inp = torch.pow(inp.clamp_min(1e-3), input_bias_gamma)
                inp = inp / (inp.mean() + 1e-6)
            # 根据输入重要性缩放权重
            w_new = w_new * inp.view(1, -1)
        
        # 标准化新权重的幅度，使其与现有权重的幅度相匹配
        with torch.no_grad():
            # 计算现有权重的行范数
            row_norms = torch.linalg.vector_norm(self.weight, dim=1)
            # 使用中位数作为目标范数，更稳健
            target = torch.median(row_norms).clamp_min(1e-6)
            # 计算新权重的范数
            new_norms = torch.linalg.vector_norm(w_new, dim=1).clamp_min(1e-6)
            # 计算缩放因子，使新权重范数匹配目标范数
            scale = (target / new_norms).view(-1, 1) * float(init_scale)
            w_new = w_new * scale
        
        # 将新权重复制到新层的后半部分
        new_layer.weight[self.out_features:, :].copy_(w_new)
        
        # 新神经元的偏置初始化为0
        if self.bias is not None:
            nn.init.zeros_(new_layer.bias[self.out_features:])
        
        # 设置新神经元的初始生命值
        bl = float(birth_life) if birth_life is not None else max(self.life_init_default, self.death_threshold * 2.0)
        # 为新神经元设置初始生命值（通常高于死亡阈值）
        new_layer.life[self.out_features:].fill_(bl)
        # 新神经元初始状态为活着
        new_layer.alive_mask[self.out_features:].fill_(True)
        # 新神经元的重要性EMA初始化为0
        new_layer.ema_importance[self.out_features:].zero_()
        
        return new_layer

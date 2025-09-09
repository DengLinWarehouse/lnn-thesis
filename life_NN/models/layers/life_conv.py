"""
生命卷积层实现

实现了具有生命机制的2D卷积层LifeConv2d，支持：
- 通道级别的生命值管理
- 动态通道剪枝和再生
- 重要性评估和EMA统计
- 结构手术操作
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LifeConv2d(nn.Module):
    """
    具有生命机制的2D卷积层
    
    这是LNN在卷积神经网络中的核心组件，在传统Conv2d层基础上增加了生命机制：
    1. 每个输出通道都有一个LifeScore（生命值）
    2. 根据通道的重要性动态调整LifeScore
    3. 支持在线掩码：训练时屏蔽生命值低的通道
    4. 支持结构重建：移除死亡通道，添加新通道
    
    这是基于LifeLinear的设计扩展到卷积层的实现。
    """

    def __init__(
        self,
        in_channels: int,          # 输入通道数
        out_channels: int,         # 输出通道数（每个通道视为一个神经元）
        kernel_size: int | tuple,  # 卷积核大小
        stride: int | tuple = 1,   # 步长
        padding: int | tuple = 0,  # 填充
        dilation: int | tuple = 1, # 膨胀系数
        groups: int = 1,           # 分组卷积
        bias: bool = True,         # 是否使用偏置项
        life_init: float = 1.0,    # 生命值初始值
        life_min: float = 0.0,     # 生命值下限
        life_max: float = 10.0,    # 生命值上限
        life_decay: float = 1e-3,  # 生命值自然衰减率
        ema_alpha: float = 0.9,    # 重要性指数移动平均系数
        ema_input_alpha: float = 0.95,  # 输入幅度EMA系数
        death_threshold: float = 0.1,   # 死亡阈值
        kill_fraction_max: float = 0.1, # 每次最多杀死的通道比例
        name: Optional[str] = None,      # 层名称（用于调试）
    ) -> None:
        """
        初始化生命卷积层
        
        参数说明：
        - in_channels: 输入通道数
        - out_channels: 输出通道数（即卷积核数量）
        - kernel_size: 卷积核大小
        - 其他卷积参数与标准Conv2d相同
        - 生命机制参数与LifeLinear相同
        """
        super().__init__()
        # 保存层的基本信息
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = kernel_size if isinstance(kernel_size, tuple) else (kernel_size, kernel_size)
        self.stride = stride if isinstance(stride, tuple) else (stride, stride)
        self.padding = padding if isinstance(padding, tuple) else (padding, padding)
        self.dilation = dilation if isinstance(dilation, tuple) else (dilation, dilation)
        self.groups = int(groups)
        self.name = name or f"LifeConv2d({in_channels}->{out_channels})"

        # 初始化权重和偏置参数（与普通卷积层相同）
        self.weight = nn.Parameter(torch.empty(out_channels, in_channels // groups, *self.kernel_size))
        self.bias = nn.Parameter(torch.empty(out_channels)) if bias else None
        # 使用Kaiming初始化，适合卷积层
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
        if self.bias is not None:
            nn.init.zeros_(self.bias)  # 偏置初始化为0

        # 初始化生命机制相关的缓冲区
        self.register_buffer("life", torch.full((out_channels,), float(life_init)))  # 每个通道的生命值
        self.register_buffer("alive_mask", torch.ones(out_channels, dtype=torch.bool))  # 每个通道是否活着的掩码
        self.register_buffer("ema_importance", torch.zeros(out_channels))  # 每个通道的重要性EMA
        self.register_buffer("ema_input_magnitude", torch.zeros(in_channels))  # 输入通道幅度的EMA

        # 保存生命机制的超参数
        self.life_min = float(life_min)
        self.life_max = float(life_max)
        self.life_decay = float(life_decay)
        self.ema_alpha = float(ema_alpha)
        self.ema_input_alpha = float(ema_input_alpha)
        self.death_threshold = float(death_threshold)
        self.kill_fraction_max = float(kill_fraction_max)
        self.life_init_default = float(life_init)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播函数
        
        在训练模式下，这个函数会：
        1. 更新输入通道的幅度EMA
        2. 执行卷积操作
        3. 注册重要性计算的反向传播hook
        4. 应用活着掩码（屏蔽死亡通道）
        
        参数:
            x: 输入张量，形状为[batch_size, in_channels, height, width]
        
        返回:
            输出张量，形状为[batch_size, out_channels, out_height, out_width]
        """
        # 在训练模式下更新输入通道的幅度EMA
        if self.training:
            with torch.no_grad():
                # 计算每个输入通道的平均幅度：对空间维度求平均
                stat = x.detach().abs().mean(dim=[0, 2, 3])  # [in_channels]
                # 更新输入幅度的指数移动平均
                self.ema_input_magnitude.mul_(self.ema_input_alpha).add_(stat * (1.0 - self.ema_input_alpha))
        
        # 执行卷积操作
        z = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
        
        # 在训练模式下注册重要性计算的hook
        if self.training and z.requires_grad:
            self._attach_importance_hook(z)
        
        # 应用活着掩码，屏蔽死亡通道的输出
        if self.alive_mask is not None:
            # 将掩码扩展到正确的形状：[1, out_channels, 1, 1]
            mask = self.alive_mask.to(z.dtype).view(1, -1, 1, 1)
            z = z * mask
        return z

    def _attach_importance_hook(self, z: torch.Tensor) -> None:
        """
        注册重要性计算的反向传播hook
        
        对于卷积层，重要性 = |激活值| * |梯度|，在空间维度上求平均
        
        参数:
            z: 输出张量，需要注册hook
        """
        z_detached = z.detach()

        def hook_fn(grad: torch.Tensor) -> None:
            """反向传播hook函数"""
            with torch.no_grad():
                # 计算重要性：激活值绝对值 * 梯度绝对值，在batch和空间维度上求平均
                imp = (z_detached.abs() * grad.abs()).mean(dim=[0, 2, 3])  # [out_channels]
                # 更新重要性的指数移动平均
                self.ema_importance.mul_(self.ema_alpha).add_(imp * (1.0 - self.ema_alpha))

        # 注册hook函数
        z.register_hook(hook_fn)

    @torch.no_grad()
    def step_life(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        更新通道生命值并识别死亡通道
        
        与LifeLinear相同的生命机制，但应用到卷积通道上
        
        返回:
            Tuple[torch.Tensor, torch.Tensor]: (活着的通道索引, 死亡的通道索引)
        """
        # 如果kill_fraction_max为0，说明这一层被明确保护不被剪枝
        if self.kill_fraction_max == 0.0:
            d = self.life.device
            return torch.where(self.alive_mask)[0].to(d), torch.arange(0, device=d)

        # 获取重要性EMA
        u = self.ema_importance
        if u.numel() == 0:
            d = self.life.device
            return torch.arange(0, device=d), torch.arange(0, device=d)
        
        # 标准化重要性分数（防止nan传播）
        u_mean, u_std = u.mean(), u.std().clamp_min(1e-6)
        
        # 修复：检查并处理nan值
        if torch.isnan(u_mean) or torch.isnan(u_std) or torch.any(torch.isnan(u)):
            # 如果存在nan值，使用零重要性作为安全默认值
            u_norm = torch.zeros_like(u)
        else:
            u_norm = (u - u_mean) / u_std
        
        # 更新生命值：自然衰减 + 重要性调整
        life_new = self.life * (1.0 - self.life_decay)
        life_new = life_new + 0.10 * torch.clamp(u_norm, min=0.0) - 0.05 * torch.clamp(-u_norm, min=0.0)
        life_new = life_new.clamp(self.life_min, self.life_max)
        self.life.copy_(life_new)

        # 识别死亡通道
        dead_mask = self.life < self.death_threshold
        num_out = self.out_channels
        max_kill = max(1, int(self.kill_fraction_max * num_out))
        dead_indices = torch.where(dead_mask)[0]
        
        # 限制死亡通道数量
        if dead_indices.numel() > max_kill:
            order_within_dead = torch.argsort(self.life[dead_mask])
            dead_indices = dead_indices[order_within_dead[:max_kill]]
        
        # 更新活着掩码
        if dead_indices.numel() > 0:
            self.alive_mask[dead_indices] = False
            # 确保至少有一个通道存活
            if not torch.any(self.alive_mask):
                best_idx = torch.argmax(self.life)
                self.alive_mask[best_idx] = True
        
        alive_indices = torch.where(self.alive_mask)[0]
        return alive_indices, dead_indices

    @torch.no_grad()
    def compact_out(self) -> Tuple["LifeConv2d", torch.Tensor]:
        """
        压缩输出层：移除死亡通道，创建新的紧凑层
        
        返回:
            Tuple["LifeConv2d", torch.Tensor]: (新的紧凑层, 保留的通道索引)
        """
        alive_idx = torch.where(self.alive_mask)[0]
        
        # 安全检查
        if alive_idx.numel() == 0 and self.out_channels > 0:
            _, best_idx = torch.max(self.life, dim=0)
            alive_idx = best_idx.view(1)
        
        # 如果所有通道都活着，直接返回当前层
        if alive_idx.numel() == self.out_channels:
            return self, alive_idx
        
        # 创建新的紧凑层
        new_layer = LifeConv2d(
            in_channels=self.in_channels,
            out_channels=int(alive_idx.numel()),
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=self.bias is not None,
            life_init=self.life_init_default,
            life_min=self.life_min,
            life_max=self.life_max,
            life_decay=self.life_decay,
            ema_alpha=self.ema_alpha,
            ema_input_alpha=self.ema_input_alpha,
            death_threshold=self.death_threshold,
            kill_fraction_max=self.kill_fraction_max,
            name=self.name + "[compact]",
        )
        
        # 将新层移到相同的设备和数据类型
        new_layer.to(device=self.weight.device, dtype=self.weight.dtype)
        
        # 复制活着通道的权重和偏置
        new_layer.weight.copy_(self.weight[alive_idx, :, :, :])
        if self.bias is not None:
            new_layer.bias.copy_(self.bias[alive_idx])
        
        # 复制活着通道的生命值和重要性信息
        new_layer.life.copy_(self.life[alive_idx].clamp(self.life_min, self.life_max))
        new_layer.alive_mask.copy_(torch.ones_like(new_layer.alive_mask, dtype=torch.bool))
        new_layer.ema_importance.copy_(self.ema_importance[alive_idx])
        new_layer.ema_input_magnitude.copy_(self.ema_input_magnitude)
        
        return new_layer, alive_idx

    @torch.no_grad()
    def shrink_input_inplace(self, keep_input_indices: torch.Tensor) -> None:
        """
        就地收缩输入维度：移除不需要的输入通道
        
        参数:
            keep_input_indices: 要保留的输入通道索引
        """
        keep_input_indices = keep_input_indices.to(self.weight.device)
        # 对于分组卷积，需要特殊处理
        if self.groups == 1:
            # 标准卷积：直接选择输入通道
            new_w = self.weight[:, keep_input_indices, :, :].contiguous()
        else:
            # 分组卷积：需要保持分组结构
            # 这里简化处理，假设groups=1的情况
            new_w = self.weight[:, keep_input_indices, :, :].contiguous()
        
        # 就地替换权重矩阵
        self.weight.set_(new_w)
        # 更新输入通道数量
        self.in_channels = int(keep_input_indices.numel())
        # 相应地调整输入幅度EMA
        new_ema = self.ema_input_magnitude[keep_input_indices].contiguous()
        self.ema_input_magnitude.set_(new_ema)

    @torch.no_grad()
    def expand_input_inplace(self, num_new: int, init_scale: float = 0.1) -> None:
        """
        就地扩展输入维度：添加新的输入通道连接
        
        参数:
            num_new: 要添加的新输入通道数量
            init_scale: 新权重的初始化缩放因子
        """
        if num_new <= 0:
            return
        
        device, dtype = self.weight.device, self.weight.dtype
        # 创建新的权重：[out_channels, num_new, kernel_h, kernel_w]
        new_weights = torch.empty(self.out_channels, num_new, *self.kernel_size, device=device, dtype=dtype)
        nn.init.kaiming_normal_(new_weights, nonlinearity="relu")
        new_weights.mul_(float(init_scale))
        
        # 将新权重拼接到现有权重
        self.weight.set_(torch.cat([self.weight, new_weights], dim=1))
        # 更新输入通道数量
        self.in_channels = int(self.weight.size(1))
        # 为新输入通道添加EMA统计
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
    ) -> "LifeConv2d":
        """
        输出层增长：添加新的卷积通道
        
        参数:
            num_new: 要添加的新通道数量
            init_mode: 初始化模式
            input_bias_gamma: 输入偏置的幂次参数
            init_scale: 新权重的缩放因子
            birth_life: 新通道的初始生命值
        
        返回:
            扩展后的新层
        """
        if num_new <= 0:
            return self
        
        # 计算新通道的初始生命值
        if birth_life is None:
            if self.life.numel() > 0:
                # 修复：防止nan值传播到新生神经元
                life_mean = self.life.mean()
                if torch.isnan(life_mean) or torch.isinf(life_mean):
                    # 如果平均值异常，使用默认值
                    birth_life = self.life_init_default
                else:
                    birth_life = float(life_mean.item())
            else:
                birth_life = self.life_init_default
        birth_life = max(self.life_min, min(birth_life, self.life_max))
        
        # 创建扩展后的新层
        new_layer = LifeConv2d(
            in_channels=self.in_channels,
            out_channels=self.out_channels + num_new,
            kernel_size=self.kernel_size,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
            bias=self.bias is not None,
            life_init=self.life_init_default,
            life_min=self.life_min,
            life_max=self.life_max,
            life_decay=self.life_decay,
            ema_alpha=self.ema_alpha,
            ema_input_alpha=self.ema_input_alpha,
            death_threshold=self.death_threshold,
            kill_fraction_max=self.kill_fraction_max,
            name=self.name + "[grown]",
        )
        
        new_layer.to(device=self.weight.device, dtype=self.weight.dtype)
        
        # 复制现有权重和偏置
        new_layer.weight[:self.out_channels].copy_(self.weight)
        if self.bias is not None:
            new_layer.bias[:self.out_channels].copy_(self.bias)
        
        # 初始化新通道的权重
        if init_mode == "targeted" and self.ema_input_magnitude.numel() > 0:
            # 基于输入重要性的目标初始化
            input_probs = torch.pow(self.ema_input_magnitude + 1e-6, input_bias_gamma)
            input_probs = input_probs / input_probs.sum().clamp_min(1e-6)
            
            for i in range(num_new):
                idx = self.out_channels + i
                # 使用输入重要性加权的随机初始化
                source_idx = torch.randint(0, self.out_channels, (1,)).item()
                new_layer.weight[idx].copy_(self.weight[source_idx])
                new_layer.weight[idx].mul_(init_scale)
                if new_layer.bias is not None:
                    new_layer.bias[idx].copy_(self.bias[source_idx] if self.bias is not None else 0.0)
        else:
            # 标准随机初始化
            nn.init.kaiming_normal_(new_layer.weight[self.out_channels:], nonlinearity="relu")
            new_layer.weight[self.out_channels:].mul_(init_scale)
            if new_layer.bias is not None:
                nn.init.zeros_(new_layer.bias[self.out_channels:])
        
        # 复制现有状态并初始化新通道状态
        # 修复：清理现有生命值中的nan
        cleaned_life = torch.where(torch.isnan(self.life), 
                                 torch.tensor(self.life_init_default, device=self.life.device), 
                                 self.life)
        new_layer.life[:self.out_channels].copy_(cleaned_life)
        new_layer.life[self.out_channels:].fill_(birth_life)
        new_layer.alive_mask[:self.out_channels].copy_(self.alive_mask)
        new_layer.alive_mask[self.out_channels:].fill_(True)
        new_layer.ema_importance[:self.out_channels].copy_(self.ema_importance)
        new_layer.ema_importance[self.out_channels:].zero_()
        new_layer.ema_input_magnitude.copy_(self.ema_input_magnitude)
        
        return new_layer

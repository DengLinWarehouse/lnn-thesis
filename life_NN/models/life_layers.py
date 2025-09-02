"""
生命神经网络（LNN）实验使用的生命层

这个文件包含了LNN的核心组件，是从life_neural_network.md文档中提取的精简版本。
主要实现了两个核心类：
- LifeLinear: 具有生命机制的线性层，支持神经元动态死亡和重生
- LifeSequential: 生命层的顺序容器，管理多个LifeLinear层

核心概念：
- LifeScore: 每个神经元的生命值，反映其重要性
- 在线掩码: 训练过程中动态屏蔽不重要的神经元
- 结构重建: 周期性地移除死亡神经元并添加新神经元
- 优化器状态迁移: 确保结构变化后训练的连续性
"""
from __future__ import annotations

from typing import List, Optional, Tuple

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
        
        # 标准化重要性分数
        u_mean, u_std = u.mean(), u.std().clamp_min(1e-6)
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
                birth_life = float(self.life.mean().item())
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
                new_layer.weight[idx].copy_(self.weight[torch.randint(0, self.out_channels, (1,))])
                new_layer.weight[idx].mul_(init_scale)
                if new_layer.bias is not None:
                    new_layer.bias[idx].copy_(self.bias[torch.randint(0, self.out_channels, (1,))] if self.bias is not None else 0.0)
        else:
            # 标准随机初始化
            nn.init.kaiming_normal_(new_layer.weight[self.out_channels:], nonlinearity="relu")
            new_layer.weight[self.out_channels:].mul_(init_scale)
            if new_layer.bias is not None:
                nn.init.zeros_(new_layer.bias[self.out_channels:])
        
        # 复制现有状态并初始化新通道状态
        new_layer.life[:self.out_channels].copy_(self.life)
        new_layer.life[self.out_channels:].fill_(birth_life)
        new_layer.alive_mask[:self.out_channels].copy_(self.alive_mask)
        new_layer.alive_mask[self.out_channels:].fill_(True)
        new_layer.ema_importance[:self.out_channels].copy_(self.ema_importance)
        new_layer.ema_importance[self.out_channels:].zero_()
        new_layer.ema_input_magnitude.copy_(self.ema_input_magnitude)
        
        return new_layer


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
                    stat = x.detach().abs().view(-1, self.in_features).mean(dim=0)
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
                imp = (z_detached.abs() * grad.abs()).mean(dim=0)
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
        
        # 标准化重要性分数（z-score标准化）
        u_mean, u_std = u.mean(), u.std().clamp_min(1e-6)  # 防止除零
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
        new_layer.life[:self.out_features].copy_(self.life)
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


class LifeSequential(nn.Module):
    """
    生命神经网络的顺序容器
    
    这是一个轻量级的顺序容器，专门用于管理LifeLinear层的序列。
    它不仅能执行标准的前向传播，还能协调各层之间的结构变化。
    
    主要功能：
    - 顺序执行各层的前向传播
    - 统一管理所有LifeLinear层的生命周期
    - 支持动态结构重建和形状传播
    """

    def __init__(self, layers: List[nn.Module]):
        """
        初始化生命顺序容器
        
        参数:
            layers: 神经网络层的列表，可以包含LifeLinear和其他标准层
        """
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播：依次通过所有层
        
        参数:
            x: 输入张量
        
        返回:
            输出张量
        """
        for m in self.layers:
            x = m(x)
        return x

    @torch.no_grad()
    def step_life(self) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        """
        更新所有生命层的生命状态
        
        遍历所有层，对每个LifeLinear和LifeConv2d层调用其step_life方法，
        收集所有层的生命状态更新结果。
        
        返回:
            List[Tuple[torch.Tensor, torch.Tensor]]: 每个生命层的(活着索引, 死亡索引)列表
        """
        results = []
        for m in self.layers:
            if isinstance(m, (LifeLinear, LifeConv2d)):
                results.append(m.step_life())
        return results

    @torch.no_grad()
    def compact(self) -> None:
        """
        压缩整个网络：移除所有死亡神经元
        
        这个方法协调所有LifeLinear层的压缩操作，确保层间连接的一致性。
        当一层移除了神经元后，下一层的输入维度也需要相应调整。
        
        执行步骤：
        1. 遍历所有层
        2. 如果前一层有神经元被移除，调整当前层的输入维度
        3. 压缩当前层的输出（移除死亡神经元）
        4. 记录保留的神经元索引，供下一层使用
        """
        prev_alive_idx: Optional[torch.Tensor] = None
        
        for i, m in enumerate(self.layers):
            # 如果前一层有神经元被移除，调整当前层的输入维度
            if prev_alive_idx is not None and isinstance(m, (LifeLinear, LifeConv2d)):
                m.shrink_input_inplace(prev_alive_idx)
                prev_alive_idx = None
            
            # 如果当前层是生命层，进行输出压缩
            if isinstance(m, (LifeLinear, LifeConv2d)):
                new_m, alive_idx = m.compact_out()
                self.layers[i] = new_m  # 替换为压缩后的层
                prev_alive_idx = alive_idx  # 记录保留的神经元索引

    @torch.no_grad()
    def regrow(
        self,
        per_layer_fraction: float = 0.05,
        min_new: int = 0,
        max_new_total: Optional[int] = None,
        strategy: str = "targeted",
        input_bias_gamma: float = 1.2,
        init_scale: float = 1.0,
        birth_life: Optional[float] = None,
    ) -> List[Tuple[int, int]]:
        """
        网络重生：为各层添加新神经元
        
        这是LNN"重生"机制的网络级实现。当网络被过度剪枝后，
        通过添加新神经元来恢复网络的表达能力。
        
        参数:
            per_layer_fraction: 每层新增神经元占现有神经元的比例
            min_new: 每层最少新增的神经元数量
            max_new_total: 全网络最多新增的神经元总数
            strategy: 初始化策略（"targeted"表示基于重要性的初始化）
            input_bias_gamma: 输入偏置的幂次参数
            init_scale: 新权重的缩放因子
            birth_life: 新神经元的初始生命值
        
        返回:
            List[Tuple[int, int]]: 每层的(原神经元数, 新增神经元数)列表
        """
        total_added = 0  # 记录已添加的神经元总数
        results: List[Tuple[int, int]] = []  # 记录每层的添加结果
        
        for i, m in enumerate(self.layers):
            if not isinstance(m, (LifeLinear, LifeConv2d)):
                continue
            
            # 找到下一个生命层，如果没有则跳过（输出层不需要扩展）
            next_life_idx: Optional[int] = None
            for k in range(i + 1, len(self.layers)):
                if isinstance(self.layers[k], (LifeLinear, LifeConv2d)):
                    next_life_idx = k
                    break
            if next_life_idx is None:
                continue  # 这是最后一层，不需要扩展
            
            # 计算要添加的神经元数量
            current_out = m.out_channels if isinstance(m, LifeConv2d) else m.out_features
            k_new = max(int(round(per_layer_fraction * current_out)), int(min_new))
            
            # 检查全局限制
            if max_new_total is not None and total_added + k_new > max_new_total:
                k_new = max(0, max_new_total - total_added)
            
            if k_new <= 0:
                continue
            # 为当前层添加新神经元
            new_m = m.grow_out(
                num_new=k_new,
                init_mode=strategy,
                input_bias_gamma=float(input_bias_gamma),
                init_scale=float(init_scale),
                birth_life=birth_life,
            )
            # 替换为扩展后的层
            self.layers[i] = new_m
            
            # 扩展下一层的输入维度以匹配当前层的新输出
            next_life_layer = self.layers[next_life_idx]  # type: ignore
            next_life_layer.expand_input_inplace(k_new, init_scale=0.1)
            
            # 更新统计信息
            total_added += k_new
            results.append((i, k_new))
            
            # 检查是否达到全局限制
            if max_new_total is not None and total_added >= max_new_total:
                break
        
        return results

    def get_lnn_stats(self) -> dict:
        """
        获取整个网络的LNN统计信息
        
        返回:
            包含网络级LNN统计的字典
        """
        stats = {
            'total_life_layers': 0,
            'total_neurons': 0,
            'alive_neurons': 0,
            'dead_neurons': 0,
            'avg_life_score': 0.0,
            'layer_details': []
        }
        
        total_life_sum = 0.0
        
        for i, m in enumerate(self.layers):
            if isinstance(m, (LifeLinear, LifeConv2d)):
                # 获取层的基本信息
                alive_count = m.alive_mask.sum().item()
                total_count = len(m.alive_mask)
                dead_count = total_count - alive_count
                avg_life = m.life.mean().item()
                
                layer_info = {
                    'layer_index': i,
                    'layer_type': type(m).__name__,
                    'layer_name': getattr(m, 'name', f'{type(m).__name__}_{i}'),
                    'total_neurons': total_count,
                    'alive_neurons': alive_count,
                    'dead_neurons': dead_count,
                    'alive_ratio': alive_count / total_count if total_count > 0 else 0.0,
                    'avg_life_score': avg_life,
                }
                
                if isinstance(m, LifeConv2d):
                    layer_info.update({
                        'in_channels': m.in_channels,
                        'out_channels': m.out_channels,
                        'kernel_size': m.kernel_size,
                    })
                elif isinstance(m, LifeLinear):
                    layer_info.update({
                        'in_features': m.in_features,
                        'out_features': m.out_features,
                    })
                
                stats['layer_details'].append(layer_info)
                stats['total_life_layers'] += 1
                stats['total_neurons'] += total_count
                stats['alive_neurons'] += alive_count
                stats['dead_neurons'] += dead_count
                total_life_sum += avg_life * total_count
        
        # 计算全局平均生命值
        if stats['total_neurons'] > 0:
            stats['avg_life_score'] = total_life_sum / stats['total_neurons']
            stats['global_alive_ratio'] = stats['alive_neurons'] / stats['total_neurons']
        else:
            stats['global_alive_ratio'] = 0.0
            
        return stats



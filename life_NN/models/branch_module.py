"""
分支进化模块 - 生命神经网络的自由拓扑进化核心组件

功能：
- BranchConfig: 分支配置数据类
- BranchModule: 支持动态生长/死亡/接管的分支网络模块

依赖：
- torch.nn: PyTorch神经网络模块
- dataclasses: Python数据类支持
- typing: 类型注解

作者：Aether Code (DengLinWarehouse)
创建日期：2025-10-09
版本：1.0 - 基于生命神经网络技术文档3.0第7.2节
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass, field, asdict
from typing import Optional, Dict, List, Tuple, Any
import yaml
import uuid


@dataclass
class BranchConfig:
    """
    分支配置数据类
    
    包含分支进化所需的所有配置参数，支持参数验证和YAML序列化。
    
    参数说明：
        branch_id (str): 分支唯一标识符，默认自动生成UUID
        
        # 生命机制参数
        birth_life_value (float): 新生分支初始生命值，范围[0, 10]，默认3.0
        death_threshold (float): 死亡阈值，生命值低于此值触发死亡，默认0.5
        life_decay (float): 生命衰减率β，范围[0, 1]，默认0.002
        life_min (float): 最小生命值，默认0.0
        life_max (float): 最大生命值，默认10.0
        
        # 动力学参数（参见技术文档3.0 §7.2.2-B）
        importance_alpha (float): 重要性增益系数α，默认0.15
        metabolism_gamma (float): 基础代谢消耗γ，默认0.01
        competition_lambda (float): 竞争强度λ，默认0.05
        
        # 预热与冷却参数
        warmup_steps (int): 预热步数，分支在此期间逐渐激活，默认500
        cooldown_steps (int): 冷却期步数，生长/死亡后的强制等待时间，默认200
        
        # 融合参数
        fusion_method (str): 融合方式，可选'addition'|'concat'|'gate'，默认'addition'
        initial_fusion_weight (float): 初始融合权重，范围[0, 1]，默认0.5
        adaptive_weights (bool): 是否使用自适应融合权重，默认True
        
        # 重要性评估参数（参见技术文档3.0 §7.2.3-A）
        importance_methods (List[str]): 重要性评估方法列表，默认['gradient', 'fisher', 'activation']
        importance_weights (List[float]): 对应权重，默认[0.3, 0.25, 0.15]
        ema_alpha (float): EMA平滑系数，范围[0, 1]，默认0.9
        
        # 冗余度检测参数
        redundancy_threshold (float): 冗余度阈值，超过此值触发死亡，默认0.9
        redundancy_check_interval (int): 冗余度检查间隔步数，默认50
    
    异常：
        ValueError: 当参数不在有效范围内时抛出
    
    示例：
        >>> config = BranchConfig(
        ...     branch_id="branch_001",
        ...     birth_life_value=3.0,
        ...     warmup_steps=500
        ... )
        >>> config.validate()  # 验证参数合法性
        >>> config.to_yaml("branch_config.yaml")  # 保存到YAML
    """
    
    # 分支标识
    branch_id: str = field(default_factory=lambda: f"branch_{uuid.uuid4().hex[:8]}")
    
    # 生命机制参数
    birth_life_value: float = 3.0
    death_threshold: float = 0.5
    life_decay: float = 0.002
    life_min: float = 0.0
    life_max: float = 10.0
    
    # 动力学参数
    importance_alpha: float = 0.15
    metabolism_gamma: float = 0.01
    competition_lambda: float = 0.05
    
    # 预热与冷却
    warmup_steps: int = 500
    cooldown_steps: int = 200
    
    # 融合参数
    fusion_method: str = 'addition'
    initial_fusion_weight: float = 0.5
    adaptive_weights: bool = True
    
    # 重要性评估
    importance_methods: List[str] = field(default_factory=lambda: ['gradient', 'fisher', 'activation'])
    importance_weights: List[float] = field(default_factory=lambda: [0.3, 0.25, 0.15])
    ema_alpha: float = 0.9
    
    # 冗余度检测
    redundancy_threshold: float = 0.9
    redundancy_check_interval: int = 50
    
    def validate(self) -> None:
        """
        验证配置参数的合法性
        
        检查所有参数是否在有效范围内，如果不合法则抛出ValueError。
        
        验证规则：
        1. 生命值参数：0 ≤ life_min ≤ birth_life_value ≤ life_max ≤ 10
        2. 阈值参数：0 ≤ death_threshold < life_max
        3. 衰减率：0 ≤ life_decay ≤ 1
        4. 动力学参数：所有系数 > 0
        5. 步数参数：所有步数 > 0
        6. 融合方法：必须在允许列表中
        7. 权重参数：0 ≤ weight ≤ 1
        8. 重要性方法和权重：长度必须匹配
        
        异常：
            ValueError: 参数不合法时抛出，包含详细的错误信息
        """
        # 验证生命值参数
        if not (0 <= self.life_min <= self.birth_life_value <= self.life_max <= 10):
            raise ValueError(
                f"生命值参数不合法: life_min={self.life_min}, "
                f"birth_life_value={self.birth_life_value}, life_max={self.life_max}。"
                f"必须满足: 0 ≤ life_min ≤ birth_life_value ≤ life_max ≤ 10"
            )
        
        if not (0 <= self.death_threshold < self.life_max):
            raise ValueError(
                f"死亡阈值不合法: death_threshold={self.death_threshold}。"
                f"必须满足: 0 ≤ death_threshold < life_max({self.life_max})"
            )
        
        # 验证衰减率
        if not (0 <= self.life_decay <= 1):
            raise ValueError(
                f"生命衰减率不合法: life_decay={self.life_decay}。"
                f"必须在[0, 1]范围内"
            )
        
        # 验证动力学参数
        if self.importance_alpha < 0:
            raise ValueError(f"重要性增益系数必须 >= 0，当前值: {self.importance_alpha}")
        
        if self.metabolism_gamma <= 0:
            raise ValueError(f"基础代谢消耗必须 > 0，当前值: {self.metabolism_gamma}")
        
        if self.competition_lambda < 0:
            raise ValueError(f"竞争强度必须 ≥ 0，当前值: {self.competition_lambda}")
        
        # 验证步数参数
        if self.warmup_steps <= 0:
            raise ValueError(f"预热步数必须 > 0，当前值: {self.warmup_steps}")
        
        if self.cooldown_steps <= 0:
            raise ValueError(f"冷却步数必须 > 0，当前值: {self.cooldown_steps}")
        
        # 验证融合方法
        valid_fusion_methods = ['addition', 'concat', 'gate']
        if self.fusion_method not in valid_fusion_methods:
            raise ValueError(
                f"融合方法'{self.fusion_method}'不支持。"
                f"支持的方法: {valid_fusion_methods}"
            )
        
        # 验证权重参数
        if not (0 <= self.initial_fusion_weight <= 1):
            raise ValueError(
                f"初始融合权重必须在[0, 1]范围内，当前值: {self.initial_fusion_weight}"
            )
        
        if not (0 <= self.ema_alpha <= 1):
            raise ValueError(
                f"EMA平滑系数必须在[0, 1]范围内，当前值: {self.ema_alpha}"
            )
        
        if not (0 <= self.redundancy_threshold <= 1):
            raise ValueError(
                f"冗余度阈值必须在[0, 1]范围内，当前值: {self.redundancy_threshold}"
            )
        
        # 验证重要性评估参数
        if len(self.importance_methods) != len(self.importance_weights):
            raise ValueError(
                f"重要性方法数量({len(self.importance_methods)})与"
                f"权重数量({len(self.importance_weights)})不匹配"
            )
        
        # 验证重要性评估方法有效性
        valid_methods = ['gradient', 'fisher', 'activation', 'mutual_info', 'sensitivity']
        for method in self.importance_methods:
            if method not in valid_methods:
                raise ValueError(
                    f"重要性评估方法'{method}'不支持。"
                    f"支持的方法: {valid_methods}"
                )
        
        # 验证权重和为正数
        if sum(self.importance_weights) <= 0:
            raise ValueError(
                f"重要性权重之和必须 > 0，当前和: {sum(self.importance_weights)}"
            )
        
        # 验证冗余度检查间隔
        if self.redundancy_check_interval <= 0:
            raise ValueError(
                f"冗余度检查间隔必须 > 0，当前值: {self.redundancy_check_interval}"
            )
    
    def to_dict(self) -> Dict[str, Any]:
        """
        将配置转换为字典
        
        返回：
            Dict[str, Any]: 配置参数字典
        """
        return asdict(self)
    
    def to_yaml(self, filepath: str) -> None:
        """
        将配置保存为YAML文件
        
        参数：
            filepath (str): YAML文件路径
        
        示例：
            >>> config.to_yaml("branch_config.yaml")
        """
        with open(filepath, 'w', encoding='utf-8') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False, allow_unicode=True)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'BranchConfig':
        """
        从字典创建配置对象
        
        参数：
            config_dict (Dict[str, Any]): 配置参数字典
        
        返回：
            BranchConfig: 配置对象
        """
        return cls(**config_dict)
    
    @classmethod
    def from_yaml(cls, filepath: str) -> 'BranchConfig':
        """
        从YAML文件加载配置
        
        参数：
            filepath (str): YAML文件路径
        
        返回：
            BranchConfig: 配置对象
        
        示例：
            >>> config = BranchConfig.from_yaml("branch_config.yaml")
        """
        with open(filepath, 'r', encoding='utf-8') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)
    
    def __post_init__(self):
        """初始化后自动验证参数"""
        self.validate()


class BranchModule(nn.Module):
    """
    分支网络模块 - 生命神经网络自由拓扑进化的核心组件
    
    核心功能：
    1. 作为独立nn.Module，可包含任意网络结构（卷积、全连接、残差块等）
    2. 支持递归进化：分支内部可以有神经元/层级/子分支进化
    3. 自动维护生命值、重要性统计、连接状态
    4. 支持多种融合方式（加法、拼接、门控等）
    5. 延迟初始化维度适配器，自动处理维度不匹配
    
    连接配置：
    - connection_layer_idx：连接到主网络的层索引
    - connection_position：连接位置('before' | 'after' | 'replace')
    - connection_type：连接类型('conv' | 'linear' | 'mixed')
    
    生命机制（参见技术文档3.0 §7.2.2-B）：
    - 生命值演化遵循动力学方程：dL/dt = α·U(t) - β·L(t) - γ - competition
    - 多维度重要性评估（梯度、Fisher、激活、互信息等）
    - 竞争动力学：分支间通过冗余度竞争生命值
    
    参数：
        structure (nn.Module): 分支的网络结构（可以是任意nn.Module）
        connection_layer_idx (int): 连接到主网络的层索引
        config (BranchConfig): 分支配置对象
    
    属性：
        branch_id (str): 分支唯一标识
        is_alive (torch.Tensor): 存活标志（Buffer）
        life_value (torch.Tensor): 当前生命值（Buffer）
        ema_importance (torch.Tensor): EMA重要性评分（Buffer）
        fusion_weight (nn.Parameter): 可学习的融合权重
        dimension_adapter (nn.Module): 维度适配层（延迟初始化）
    
    示例：
        >>> # 创建一个简单的MLP分支
        >>> branch_structure = nn.Sequential(
        ...     nn.Linear(256, 128),
        ...     nn.ReLU(),
        ...     nn.Linear(128, 256)
        ... )
        >>> config = BranchConfig(branch_id="branch_001")
        >>> branch = BranchModule(
        ...     structure=branch_structure,
        ...     connection_layer_idx=5,
        ...     config=config
        ... )
        >>> # 前向传播（自动融合到主网络）
        >>> x_main = torch.randn(32, 256)
        >>> x_fused = branch(x_main)
    
    作者：Aether Code
    创建日期：2025-10-09
    技术依据：生命神经网络技术文档3.0 §7.2
    """
    
    def __init__(self, 
                 structure: nn.Module,
                 connection_layer_idx: int,
                 config: BranchConfig):
        super().__init__()
        
        # 基础配置
        self.branch_id = config.branch_id
        self.config = config
        self.connection_layer_idx = connection_layer_idx
        
        # 分支网络结构（可以包含生命层，支持递归进化）
        self.structure = structure
        
        # 生命机制状态（使用register_buffer确保状态保存和设备迁移）
        self.register_buffer("life_value", torch.tensor(config.birth_life_value))
        self.register_buffer("is_alive", torch.tensor(True))
        self.register_buffer("birth_step", torch.tensor(0))
        
        # 重要性评估状态（多维度，参见技术文档3.0 §7.2.3-A）
        self.register_buffer("ema_importance", torch.tensor(0.0))
        self.register_buffer("fisher_information", torch.tensor(0.0))
        self.register_buffer("activation_stats", torch.tensor(0.0))
        self.register_buffer("mutual_information_est", torch.tensor(0.0))
        
        # 自适应融合权重（可学习参数）
        if config.adaptive_weights:
            self.fusion_weight = nn.Parameter(torch.tensor(config.initial_fusion_weight))
        else:
            self.register_buffer("fusion_weight", torch.tensor(config.initial_fusion_weight))
        
        # 维度投影层（延迟初始化，首次forward时根据实际维度创建）
        self.dimension_adapter = None
        
        # 影子评估用的输出记录（用于计算分支独立准确率）
        self.shadow_outputs = []
        self.shadow_targets = []
        self.max_shadow_records = 100  # 最多保留100条记录
        
        # 统计信息
        self.total_activations = 0
        self.contribution_history = []
        self.last_importance_update_step = 0
        
        # 冗余度记录（用于分支间竞争）
        self.redundancy_cache = {}
        self.last_redundancy_check_step = 0
    
    def forward(self, x_main: torch.Tensor) -> torch.Tensor:
        """
        前向传播：接收主网络中间特征，输出融合后的特征
        
        处理流程（参见技术文档3.0 §7.2.4-A）：
        1. 检查分支存活状态
        2. 通过分支网络结构
        3. 延迟初始化维度适配器（首次调用时）
        4. 维度适配
        5. 计算自适应融合权重（考虑生命值和预热）
        6. 执行融合（加法/拼接/门控）
        7. 训练时收集重要性信息
        
        参数：
            x_main (torch.Tensor): 主网络在连接点的中间特征
                形状: (B, *) 其中B是batch size，*表示任意特征维度
        
        返回：
            torch.Tensor: 融合后的特征，形状与x_main相同
        
        异常：
            RuntimeError: 当维度适配失败时抛出
        """
        # 死亡分支直接返回主网络输出
        if not self.is_alive:
            return x_main
        
        # 通过分支网络
        x_branch = self.structure(x_main)
        
        # 首次调用时初始化投影层
        if self.dimension_adapter is None:
            self._initialize_dimension_adapter(x_main.shape, x_branch.shape, x_main.device)
        
        # 维度适配
        x_branch_adapted = self.dimension_adapter(x_branch)
        
        # 计算自适应融合权重（参见技术文档3.0 §7.2.2-D）
        # 考虑预热因子和生命值
        age = self.total_activations  # 使用激活次数作为年龄
        warmup_factor = min(1.0, age / self.config.warmup_steps)
        
        if self.config.adaptive_weights:
            # 可学习权重 + 预热 + 生命值调制
            raw_weight = torch.sigmoid(self.fusion_weight)
        else:
            # 固定权重
            raw_weight = self.fusion_weight
        
        adaptive_weight = raw_weight * warmup_factor * (self.life_value / 10.0).clamp(0.0, 1.0)
        
        # 执行融合（根据配置的融合方法）
        if self.config.fusion_method == 'addition':
            x_fused = x_main + adaptive_weight * x_branch_adapted
        elif self.config.fusion_method == 'concat':
            # 拼接融合（需要后续处理维度）
            x_fused = torch.cat([x_main, adaptive_weight * x_branch_adapted], dim=-1)
        elif self.config.fusion_method == 'gate':
            # 门控融合（使用sigmoid作为门控）
            gate = torch.sigmoid(adaptive_weight)
            x_fused = gate * x_main + (1 - gate) * x_branch_adapted
        else:
            # 默认加法融合
            x_fused = x_main + adaptive_weight * x_branch_adapted
        
        # 训练时收集重要性信息
        if self.training:
            self._collect_importance_info(x_main, x_branch_adapted, x_fused)
        
        # 更新统计
        self.total_activations += 1
        
        return x_fused
    
    def _initialize_dimension_adapter(self, 
                                     input_shape: torch.Size, 
                                     output_shape: torch.Size,
                                     device: torch.device) -> None:
        """
        初始化维度适配层（延迟初始化策略）
        
        根据输入输出形状自动选择合适的投影方式：
        - Conv特征 (B, C, H, W)：使用1x1卷积调整通道数
        - Linear特征 (B, D)：使用线性层调整维度
        - 维度相同：使用Identity
        
        参数：
            input_shape (torch.Size): 主网络特征形状
            output_shape (torch.Size): 分支输出形状
            device (torch.device): 目标计算设备
        
        技术细节：
        - 投影层使用Xavier初始化
        - 学习率应设为主网络的10倍（在优化器中配置）
        - 添加BatchNorm提升训练稳定性
        """
        # 4D张量 -> 卷积特征 (B, C, H, W)
        if len(input_shape) == 4:
            input_channels = input_shape[1]
            output_channels = output_shape[1]
            
            if input_channels != output_channels:
                # 使用1x1卷积调整通道数
                self.dimension_adapter = nn.Sequential(
                    nn.Conv2d(output_channels, input_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(input_channels)
                )
                # Xavier初始化
                nn.init.xavier_uniform_(self.dimension_adapter[0].weight)
            else:
                self.dimension_adapter = nn.Identity()
        
        # 2D张量 -> 全连接特征 (B, D)
        elif len(input_shape) == 2:
            input_dim = input_shape[1]
            output_dim = output_shape[1]
            
            if input_dim != output_dim:
                # 使用线性层调整维度
                self.dimension_adapter = nn.Sequential(
                    nn.Linear(output_dim, input_dim, bias=True),
                    nn.LayerNorm(input_dim)
                )
                # Xavier初始化
                nn.init.xavier_uniform_(self.dimension_adapter[0].weight)
                nn.init.zeros_(self.dimension_adapter[0].bias)
            else:
                self.dimension_adapter = nn.Identity()
        
        else:
            # 其他情况，尝试使用flatten + linear
            input_numel = torch.tensor(input_shape[1:]).prod().item()
            output_numel = torch.tensor(output_shape[1:]).prod().item()
            
            if input_numel != output_numel:
                self.dimension_adapter = nn.Sequential(
                    nn.Flatten(start_dim=1),
                    nn.Linear(output_numel, input_numel),
                    # 重塑为输入形状
                    nn.Unflatten(1, input_shape[1:])
                )
            else:
                self.dimension_adapter = nn.Identity()
        
        # 移到正确的设备
        self.dimension_adapter = self.dimension_adapter.to(device)
        
        print(f"[{self.branch_id}] 维度适配器初始化: {output_shape} -> {input_shape}")
    
    def _collect_importance_info(self, 
                                x_main: torch.Tensor,
                                x_branch: torch.Tensor, 
                                x_fused: torch.Tensor) -> None:
        """
        收集重要性统计信息
        
        通过注册hook在反向传播时收集梯度信息，用于计算：
        - 梯度重要性（泰勒近似）
        - Fisher信息（梯度平方期望）
        
        同时直接收集激活统计信息。
        
        参数：
            x_main: 主网络特征
            x_branch: 分支输出（适配后）
            x_fused: 融合后的特征
        """
        # 注册hook收集梯度信息
        if x_fused.requires_grad:
            def backward_hook(grad):
                with torch.no_grad():
                    # 梯度重要性（泰勒一阶近似）
                    # I_grad = E[|activation| * |gradient|]
                    grad_importance = (x_branch.abs() * grad.abs()).mean()
                    alpha = self.config.ema_alpha
                    self.ema_importance = alpha * self.ema_importance + (1 - alpha) * grad_importance
                    
                    # Fisher信息（梯度平方期望）
                    # I_fisher = E[grad^2]
                    fisher_update = grad.pow(2).mean()
                    self.fisher_information = alpha * self.fisher_information + (1 - alpha) * fisher_update
            
            x_fused.register_hook(backward_hook)
        
        # 激活统计（直接计算，无需梯度）
        with torch.no_grad():
            activation_mag = x_branch.abs().mean()
            alpha = self.config.ema_alpha
            self.activation_stats = alpha * self.activation_stats + (1 - alpha) * activation_mag
        
        self.last_importance_update_step = self.total_activations
    
    def compute_importance(self) -> float:
        """
        计算综合重要性评分（参见技术文档3.0 §7.2.3-A）
        
        多维度重要性融合：
        U = Σ w_k · I_k(B)
        
        其中：
        - I_1：梯度重要性（泰勒近似）
        - I_2：Fisher信息（梯度平方期望）
        - I_3：激活重要性（激活值幅度）
        - I_4：互信息估计（可选）
        
        返回：
            float: 综合重要性评分，范围[0, 1]
        
        注意：
            - 如果所有统计量都为0（分支刚创建），返回0.5作为默认值
            - 权重自动归一化
        """
        importance_components = {}
        values = []
        weights = []
        
        # 收集已启用的重要性评估方法
        for i, method in enumerate(self.config.importance_methods):
            if method == 'gradient':
                values.append(self.ema_importance.item())
                weights.append(self.config.importance_weights[i])
            elif method == 'fisher':
                values.append(self.fisher_information.item())
                weights.append(self.config.importance_weights[i])
            elif method == 'activation':
                values.append(self.activation_stats.item())
                weights.append(self.config.importance_weights[i])
            elif method == 'mutual_info':
                values.append(self.mutual_information_est.item())
                weights.append(self.config.importance_weights[i])
        
        # 如果没有任何统计信息（分支刚创建）
        if max(values) < 1e-9:
            return 0.5  # 返回中等重要性
        
        # 归一化每个分量到[0, 1]
        min_val = min(values)
        max_val = max(values)
        if max_val - min_val > 1e-9:
            values_normalized = [(v - min_val) / (max_val - min_val) for v in values]
        else:
            # 如果所有值相同，使用原始值（裁剪到[0,1]）
            values_normalized = [min(1.0, max(0.0, v)) for v in values]
        
        # 权重归一化
        total_weight = sum(weights)
        if total_weight > 0:
            weights_normalized = [w / total_weight for w in weights]
        else:
            weights_normalized = [1.0 / len(weights)] * len(weights)
        
        # 加权融合
        importance = sum(w * v for w, v in zip(weights_normalized, values_normalized))
        
        return float(importance)
    
    def update_life_value(self, 
                         competing_branches: List['BranchModule'],
                         current_step: int) -> float:
        """
        更新生命值（基于动力学方程，参见技术文档3.0 §7.2.2-B）
        
        动力学方程：
        dL/dt = α·U(t) - β·L(t) - γ - Σ κ_ij·L_j
        
        其中：
        - U(t)：分支重要性评分
        - α：重要性增益系数
        - β：生命衰减率
        - γ：基础代谢消耗
        - κ_ij = λ·R(B_i|B_j)：竞争系数
        
        参数：
            competing_branches (List[BranchModule]): 所有其他分支（用于计算竞争项）
            current_step (int): 当前训练步数
        
        返回：
            float: 更新后的生命值
        
        副作用：
            - 更新self.life_value
            - 如果生命值低于阈值，设置is_alive=False
        """
        # 计算当前重要性
        importance = self.compute_importance()
        
        # 动力学方程参数
        alpha = self.config.importance_alpha
        beta = self.config.life_decay
        gamma = self.config.metabolism_gamma
        
        # 计算竞争项（与其他分支竞争）
        competition_term = 0.0
        for other_branch in competing_branches:
            if other_branch.branch_id != self.branch_id and other_branch.is_alive:
                # 估计冗余度
                redundancy = self._estimate_redundancy(other_branch, current_step)
                # 竞争系数 κ_ij = λ·R(B_i|B_j)
                kappa = self.config.competition_lambda * redundancy
                competition_term += kappa * other_branch.life_value.item()
        
        # 演化方程：dL/dt = alpha * U - beta * L - gamma - competition
        delta_life = (
            alpha * importance - 
            beta * self.life_value.item() - 
            gamma - 
            competition_term
        )
        
        # 更新生命值（限制在[life_min, life_max]范围内）
        new_life = self.life_value.item() + delta_life
        new_life = max(self.config.life_min, min(self.config.life_max, new_life))
        
        self.life_value = torch.tensor(new_life, device=self.life_value.device)
        
        # 更新存活状态
        if new_life < self.config.death_threshold:
            self.is_alive = torch.tensor(False, device=self.is_alive.device)
            print(f"[{self.branch_id}] 生命值耗尽({new_life:.3f} < {self.config.death_threshold})，分支死亡")
        
        return new_life
    
    def _estimate_redundancy(self, 
                            other_branch: 'BranchModule',
                            current_step: int) -> float:
        """
        估计与另一分支的冗余度（参见技术文档3.0 §7.2.2-A）
        
        冗余度定义：R(B|M) = 1 - I(Y; B|M) / I(Y; B)
        
        实用估计方法：
        1. 基于影子输出的余弦相似度
        2. 基于重要性评分的相关性
        3. 缓存机制减少重复计算
        
        参数：
            other_branch (BranchModule): 另一个分支
            current_step (int): 当前步数
        
        返回：
            float: 冗余度，范围[0, 1]
        """
        # 检查缓存（避免频繁计算）
        cache_key = other_branch.branch_id
        if (cache_key in self.redundancy_cache and 
            current_step - self.last_redundancy_check_step < self.config.redundancy_check_interval):
            return self.redundancy_cache[cache_key]
        
        # 方法1：基于影子输出的余弦相似度
        if len(self.shadow_outputs) > 0 and len(other_branch.shadow_outputs) > 0:
            try:
                # 取最近10个batch的平均输出
                my_recent = torch.stack(self.shadow_outputs[-10:]).mean(0)
                other_recent = torch.stack(other_branch.shadow_outputs[-10:]).mean(0)
                
                # 计算余弦相似度
                cosine_sim = F.cosine_similarity(
                    my_recent.flatten(),
                    other_recent.flatten(),
                    dim=0
                )
                redundancy = abs(cosine_sim.item())
            except Exception:
                # 如果计算失败，使用方法2
                redundancy = self._estimate_redundancy_by_importance(other_branch)
        else:
            # 没有影子输出，使用重要性相关性
            redundancy = self._estimate_redundancy_by_importance(other_branch)
        
        # 更新缓存
        self.redundancy_cache[cache_key] = redundancy
        self.last_redundancy_check_step = current_step
        
        return redundancy
    
    def _estimate_redundancy_by_importance(self, other_branch: 'BranchModule') -> float:
        """
        基于重要性评分估计冗余度
        
        如果两个分支的重要性分布相似，说明可能冗余。
        
        参数：
            other_branch: 另一个分支
        
        返回：
            float: 估计的冗余度
        """
        # 构建重要性向量
        my_vector = torch.tensor([
            self.ema_importance.item(),
            self.fisher_information.item(),
            self.activation_stats.item()
        ])
        
        other_vector = torch.tensor([
            other_branch.ema_importance.item(),
            other_branch.fisher_information.item(),
            other_branch.activation_stats.item()
        ])
        
        # 如果向量全为0，返回中等冗余度
        if my_vector.norm() < 1e-9 or other_vector.norm() < 1e-9:
            return 0.5
        
        # 计算余弦相似度
        cosine_sim = F.cosine_similarity(my_vector, other_vector, dim=0)
        
        return abs(cosine_sim.item())
    
    def record_shadow_output(self, output: torch.Tensor, target: torch.Tensor) -> None:
        """
        记录影子输出（用于独立准确率评估）
        
        影子评估：定期使用分支输出单独计算准确率，
        用于主干接管时的分支选择（参见技术文档3.0 §7.2.3-C）
        
        参数：
            output: 分支输出
            target: 目标标签
        """
        # 保存最近的输出（限制数量避免内存爆炸）
        self.shadow_outputs.append(output.detach().clone())
        self.shadow_targets.append(target.detach().clone())
        
        # 限制记录数量
        if len(self.shadow_outputs) > self.max_shadow_records:
            self.shadow_outputs = self.shadow_outputs[-self.max_shadow_records:]
            self.shadow_targets = self.shadow_targets[-self.max_shadow_records:]
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        获取分支统计信息
        
        返回：
            Dict包含：
            - branch_id：分支ID
            - is_alive：存活状态
            - life_value：当前生命值
            - age：分支年龄（激活次数）
            - connection_layer：连接层索引
            - importance：综合重要性
            - fusion_weight：融合权重
            - 各维度重要性评分
        """
        return {
            'branch_id': self.branch_id,
            'is_alive': self.is_alive.item(),
            'life_value': self.life_value.item(),
            'age': self.total_activations,
            'connection_layer': self.connection_layer_idx,
            'importance': self.compute_importance(),
            'fusion_weight': torch.sigmoid(self.fusion_weight).item() if self.config.adaptive_weights else self.fusion_weight.item(),
            'ema_importance': self.ema_importance.item(),
            'fisher_information': self.fisher_information.item(),
            'activation_stats': self.activation_stats.item(),
            'mutual_information_est': self.mutual_information_est.item(),
            'shadow_records': len(self.shadow_outputs)
        }
    
    def __repr__(self) -> str:
        """字符串表示"""
        alive_status = "alive" if self.is_alive else "dead"
        return (f"BranchModule(id={self.branch_id}, "
                f"status={alive_status}, "
                f"life={self.life_value.item():.2f}, "
                f"layer={self.connection_layer_idx})")


__all__ = ['BranchConfig', 'BranchModule']

"""
层级生长机制实现

智能地在网络中插入新层以增强表达能力：
- 自适应层类型选择
- 智能维度配置
- 渐进式层成长
- 性能导向的层设计

作者：DengLinWarehouse
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Any, Union
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
import numpy as np
import math


class AdaptiveLayer(nn.Module):
    """自适应层 - 根据数据特征动态调整行为"""
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        layer_type: str = "enhanced_linear",
        activation: str = "adaptive",
        use_residual: bool = True,
        use_attention: bool = False,
        life_config: Optional[Dict[str, Any]] = None
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.layer_type = layer_type
        self.use_residual = use_residual
        self.use_attention = use_attention
        
        # 默认生命配置
        if life_config is None:
            life_config = {
                'life_init': 3.0,  # 新层较高的初始生命值
                'life_min': 0.0,
                'life_max': 10.0,
                'life_decay': 0.0005,  # 较慢的衰减
                'death_threshold': 0.15,  # 较低的死亡阈值
                'kill_fraction_max': 0.05  # 较低的杀死比例
            }
        
        # 核心层
        if layer_type == "enhanced_linear":
            self.core_layer = LifeLinear(
                in_features=input_dim,
                out_features=output_dim,
                bias=True,
                **life_config,
                name="adaptive_enhanced_linear"
            )
        elif layer_type == "residual_linear":
            # 残差连接的线性层
            hidden_dim = max(input_dim, output_dim)
            self.core_layer = LifeLinear(
                in_features=input_dim,
                out_features=hidden_dim,
                bias=True,
                **life_config,
                name="adaptive_residual_linear"
            )
            self.projection = LifeLinear(
                in_features=hidden_dim,
                out_features=output_dim,
                bias=True,
                **life_config,
                name="adaptive_projection"
            ) if hidden_dim != output_dim else nn.Identity()
        else:
            # 默认使用增强线性层
            self.core_layer = LifeLinear(
                in_features=input_dim,
                out_features=output_dim,
                bias=True,
                **life_config,
                name="adaptive_default"
            )
        
        # 激活函数
        self.activation = self._create_adaptive_activation(activation)
        
        # 残差连接（如果启用且维度匹配）
        self.residual_connection = None
        if use_residual and input_dim == output_dim:
            self.residual_connection = nn.Identity()
        elif use_residual and input_dim != output_dim:
            self.residual_connection = nn.Linear(input_dim, output_dim, bias=False)
            nn.init.kaiming_normal_(self.residual_connection.weight, nonlinearity="linear")
            self.residual_connection.weight.data *= 0.1  # 小初始化
        
        # 注意力机制（如果启用）
        self.attention = None
        if use_attention:
            self.attention = SimpleSelfAttention(output_dim)
        
        # 层归一化
        self.layer_norm = nn.LayerNorm(output_dim)
        
        # 自适应门控（控制新层的贡献程度）
        self.gate = nn.Parameter(torch.tensor(0.1))  # 初始贡献度较小
        
    def _create_adaptive_activation(self, activation: str) -> nn.Module:
        """创建自适应激活函数"""
        if activation == "adaptive":
            return AdaptiveActivation()
        elif activation == "gelu":
            return nn.GELU()
        elif activation == "relu":
            return nn.ReLU()
        elif activation == "swish":
            return Swish()
        elif activation == "mish":
            return Mish()
        else:
            return nn.ReLU()  # 默认
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 保存输入用于残差连接
        identity = x
        
        # 核心变换
        if self.layer_type == "residual_linear":
            out = self.core_layer(x)
            out = self.activation(out)
            out = self.projection(out)
        else:
            out = self.core_layer(x)
            out = self.activation(out)
        
        # 注意力机制
        if self.attention is not None:
            out = self.attention(out)
        
        # 层归一化
        out = self.layer_norm(out)
        
        # 残差连接
        if self.residual_connection is not None:
            residual = self.residual_connection(identity)
            out = out + residual
        
        # 自适应门控：控制新层的影响程度
        gate_value = torch.sigmoid(self.gate)
        if self.residual_connection is not None:
            # 如果有残差连接，在新层输出和恒等映射之间加权
            identity_transformed = self.residual_connection(identity) if not isinstance(self.residual_connection, nn.Identity) else identity
            out = gate_value * out + (1 - gate_value) * identity_transformed
        
        return out
    
    def grow_influence(self, amount: float = 0.01):
        """逐步增加新层的影响力"""
        with torch.no_grad():
            self.gate.data = torch.clamp(self.gate.data + amount, 0.0, 1.0)
    
    def get_influence(self) -> float:
        """获取当前影响力"""
        return torch.sigmoid(self.gate).item()


class AdaptiveActivation(nn.Module):
    """自适应激活函数 - 在多种激活函数之间动态选择"""
    
    def __init__(self):
        super().__init__()
        # 激活函数选择权重
        self.weights = nn.Parameter(torch.ones(4) / 4)  # ReLU, GELU, Swish, Tanh
        
        # 预定义激活函数
        self.relu = nn.ReLU()
        self.gelu = nn.GELU()
        self.swish = Swish()
        self.tanh = nn.Tanh()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.weights, dim=0)
        
        # 计算各激活函数的输出
        relu_out = self.relu(x)
        gelu_out = self.gelu(x)
        swish_out = self.swish(x)
        tanh_out = self.tanh(x)
        
        # 加权组合
        out = (weights[0] * relu_out + 
               weights[1] * gelu_out + 
               weights[2] * swish_out + 
               weights[3] * tanh_out)
        
        return out


class Swish(nn.Module):
    """Swish激活函数"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class Mish(nn.Module):
    """Mish激活函数"""
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.tanh(torch.nn.functional.softplus(x))


class SimpleSelfAttention(nn.Module):
    """简化的自注意力机制"""
    
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim
        self.query = nn.Linear(dim, dim, bias=False)
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.scale = 1.0 / math.sqrt(dim)
        
        # 小初始化，减少对现有学习的干扰
        for layer in [self.query, self.key, self.value]:
            nn.init.kaiming_normal_(layer.weight, nonlinearity="linear")
            layer.weight.data *= 0.1
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D = x.shape
        
        q = self.query(x)  # [B, D]
        k = self.key(x)    # [B, D]
        v = self.value(x)  # [B, D]
        
        # 简化的自注意力：每个样本内部的注意力
        attention_weights = torch.softmax(q * k * self.scale, dim=-1)  # [B, D]
        out = attention_weights * v  # [B, D]
        
        return out


class LayerBirthExecutor:
    """层级生长执行器"""
    
    def __init__(self):
        self.inserted_layers_history: List[Dict[str, Any]] = []
        self.layer_performance_tracker: Dict[int, Dict[str, List[float]]] = {}
    
    def intelligent_layer_insertion(
        self,
        network: LifeSequential,
        insertion_position: int,
        insertion_reason: str = "general_enhancement",
        layer_config: Optional[Dict[str, Any]] = None
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        智能层插入
        
        参数:
            network: 目标网络
            insertion_position: 插入位置
            insertion_reason: 插入原因
            layer_config: 层配置参数
        
        返回:
            (是否成功, 操作记录)
        """
        try:
            # 1. 验证插入条件
            if not self._validate_insertion_conditions(network, insertion_position):
                return False, None
            
            # 2. 分析插入环境
            prev_layer, next_layer = self._analyze_insertion_environment(network, insertion_position)
            if prev_layer is None or next_layer is None:
                return False, None
            
            # 3. 设计新层
            new_layer_config = self._design_new_layer(prev_layer, next_layer, insertion_reason, layer_config)
            if new_layer_config is None:
                return False, None
            
            # 4. 创建新层
            new_layer = self._create_new_layer(new_layer_config)
            if new_layer is None:
                return False, None
            
            # 5. 执行插入和连接调整
            success = self._execute_insertion_and_adjustment(
                network, insertion_position, new_layer, prev_layer, next_layer
            )
            
            if not success:
                return False, None
            
            # 6. 记录操作
            operation_record = {
                'timestamp': torch.tensor(0.0),
                'insertion_position': insertion_position,
                'insertion_reason': insertion_reason,
                'layer_type': type(new_layer).__name__,
                'layer_config': new_layer_config,
                'network_depth_before': len(network.layers) - 1,  # 减去刚插入的层
                'network_depth_after': len(network.layers)
            }
            self.inserted_layers_history.append(operation_record)
            
            print(f"成功在位置{insertion_position}插入新层 ({type(new_layer).__name__})，原因: {insertion_reason}")
            return True, operation_record
            
        except Exception as e:
            print(f"层级插入失败: {e}")
            return False, None
    
    def _validate_insertion_conditions(self, network: LifeSequential, position: int) -> bool:
        """验证插入条件"""
        layers = network.layers
        n_layers = len(layers)
        
        # 检查位置合法性
        if position < 1 or position >= n_layers:
            print("插入位置不合法，不能在输入层前或输出层后插入")
            return False
        
        # 检查网络深度限制
        if n_layers >= 20:  # 最大深度限制
            print("网络深度过大，无法继续插入层")
            return False
        
        return True
    
    def _analyze_insertion_environment(
        self, 
        network: LifeSequential, 
        position: int
    ) -> Tuple[Optional[nn.Module], Optional[nn.Module]]:
        """分析插入环境"""
        layers = network.layers
        
        # 获取前一层和后一层
        prev_layer = layers[position - 1]
        next_layer = layers[position]
        
        # 确保至少有一个是生命层，便于连接
        prev_is_life = isinstance(prev_layer, (LifeLinear, LifeConv2d))
        next_is_life = isinstance(next_layer, (LifeLinear, LifeConv2d))
        
        if not (prev_is_life or next_is_life):
            print("插入位置的相邻层都不是生命层，无法建立有效连接")
            return None, None
        
        return prev_layer, next_layer
    
    def _design_new_layer(
        self,
        prev_layer: nn.Module,
        next_layer: nn.Module,
        reason: str,
        config: Optional[Dict[str, Any]]
    ) -> Optional[Dict[str, Any]]:
        """设计新层配置"""
        # 获取维度信息
        input_dim = self._get_layer_output_dim(prev_layer)
        output_dim = self._get_layer_input_dim(next_layer)
        
        if input_dim is None or output_dim is None:
            return None
        
        # 根据插入原因选择层类型
        layer_type = "enhanced_linear"
        use_residual = True
        use_attention = False
        activation = "adaptive"
        
        if reason == "gradient_anomaly":
            # 梯度异常：使用残差连接帮助梯度流
            layer_type = "residual_linear"
            use_residual = True
            activation = "gelu"
        elif reason == "capacity_saturation":
            # 容量饱和：使用注意力机制增强表达能力
            use_attention = True
            activation = "adaptive"
        elif reason == "overfit_signal":
            # 过拟合：使用正则化更强的配置
            layer_type = "enhanced_linear"
            use_residual = False
            activation = "relu"
        
        # 确定新层的维度
        if input_dim == output_dim:
            # 维度匹配，可以使用相同维度
            hidden_dim = input_dim
        else:
            # 维度不匹配，使用中间值
            hidden_dim = int((input_dim + output_dim) / 2)
            hidden_dim = max(hidden_dim, min(input_dim, output_dim))
        
        layer_config = {
            'input_dim': input_dim,
            'output_dim': hidden_dim,  # 新层的输出维度
            'layer_type': layer_type,
            'activation': activation,
            'use_residual': use_residual,
            'use_attention': use_attention,
            'next_layer_adjustment': {
                'required': output_dim != hidden_dim,
                'new_input_dim': hidden_dim,
                'original_input_dim': output_dim
            }
        }
        
        # 应用用户自定义配置
        if config:
            layer_config.update(config)
        
        return layer_config
    
    def _get_layer_output_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输出维度"""
        if isinstance(layer, LifeLinear):
            return layer.out_features
        elif isinstance(layer, LifeConv2d):
            return layer.out_channels
        elif isinstance(layer, nn.Linear):
            return layer.out_features
        elif isinstance(layer, AdaptiveLayer):
            return layer.output_dim
        return None
    
    def _get_layer_input_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输入维度"""
        if isinstance(layer, LifeLinear):
            return layer.in_features
        elif isinstance(layer, LifeConv2d):
            return layer.in_channels
        elif isinstance(layer, nn.Linear):
            return layer.in_features
        elif isinstance(layer, AdaptiveLayer):
            return layer.input_dim
        return None
    
    def _create_new_layer(self, config: Dict[str, Any]) -> Optional[AdaptiveLayer]:
        """创建新层"""
        try:
            new_layer = AdaptiveLayer(
                input_dim=config['input_dim'],
                output_dim=config['output_dim'],
                layer_type=config.get('layer_type', 'enhanced_linear'),
                activation=config.get('activation', 'adaptive'),
                use_residual=config.get('use_residual', True),
                use_attention=config.get('use_attention', False)
            )
            
            return new_layer
            
        except Exception as e:
            print(f"创建新层失败: {e}")
            return None
    
    def _execute_insertion_and_adjustment(
        self,
        network: LifeSequential,
        position: int,
        new_layer: AdaptiveLayer,
        prev_layer: nn.Module,
        next_layer: nn.Module
    ) -> bool:
        """执行插入和连接调整"""
        try:
            # 1. 插入新层
            network.layers.insert(position, new_layer)
            
            # 2. 调整后一层的输入维度（如果需要）
            # 插入后，next_layer的位置变为position+1
            adjusted_next_layer = network.layers[position + 1]
            
            if hasattr(new_layer, 'output_dim'):
                expected_input_dim = new_layer.output_dim
                if isinstance(adjusted_next_layer, LifeLinear):
                    if adjusted_next_layer.in_features != expected_input_dim:
                        self._adjust_layer_input_dimension(adjusted_next_layer, expected_input_dim)
                elif isinstance(adjusted_next_layer, AdaptiveLayer):
                    if adjusted_next_layer.input_dim != expected_input_dim:
                        # AdaptiveLayer需要特殊处理
                        pass  # 这里简化处理
            
            print(f"成功插入新层并调整连接：位置{position}")
            return True
            
        except Exception as e:
            print(f"执行插入和调整失败: {e}")
            return False
    
    def _adjust_layer_input_dimension(self, layer: LifeLinear, new_input_dim: int) -> None:
        """调整层的输入维度"""
        old_weight = layer.weight.data
        old_input_dim = layer.in_features
        
        if old_input_dim == new_input_dim:
            return
        
        # 创建新权重矩阵
        device = old_weight.device
        dtype = old_weight.dtype
        new_weight = torch.empty(layer.out_features, new_input_dim, device=device, dtype=dtype)
        
        # 保留原有权重
        min_dim = min(old_input_dim, new_input_dim)
        if min_dim > 0:
            new_weight[:, :min_dim] = old_weight[:, :min_dim]
        
        # 初始化新维度
        if new_input_dim > old_input_dim:
            nn.init.kaiming_normal_(new_weight[:, min_dim:], nonlinearity="linear")
            new_weight[:, min_dim:] *= 0.1
        
        # 更新参数
        layer.weight = nn.Parameter(new_weight)
        layer.in_features = new_input_dim
        
        # 更新EMA统计
        if hasattr(layer, 'ema_input_magnitude'):
            old_ema = layer.ema_input_magnitude.data
            new_ema = torch.zeros(new_input_dim, device=device, dtype=old_ema.dtype)
            
            if min_dim > 0:
                new_ema[:min_dim] = old_ema[:min_dim]
            
            layer.ema_input_magnitude = new_ema
    
    def gradual_layer_integration(
        self, 
        network: LifeSequential, 
        layer_idx: int, 
        integration_steps: int = 50
    ) -> bool:
        """渐进式层集成 - 逐步增加新层的影响力"""
        try:
            layer = network.layers[layer_idx]
            if not isinstance(layer, AdaptiveLayer):
                print("目标层不是AdaptiveLayer，无法进行渐进式集成")
                return False
            
            # 开始集成过程
            step_size = 1.0 / integration_steps
            
            for step in range(integration_steps):
                layer.grow_influence(step_size)
                
                # 每10步报告一次进度
                if step % 10 == 0:
                    influence = layer.get_influence()
                    print(f"层{layer_idx}集成进度: {step}/{integration_steps} (影响力: {influence:.3f})")
            
            print(f"层{layer_idx}渐进式集成完成")
            return True
            
        except Exception as e:
            print(f"渐进式集成失败: {e}")
            return False
    
    def monitor_new_layer_performance(
        self, 
        network: LifeSequential, 
        layer_idx: int,
        performance_metrics: Dict[str, float]
    ) -> None:
        """监控新层的性能"""
        if layer_idx not in self.layer_performance_tracker:
            self.layer_performance_tracker[layer_idx] = {
                'loss': [],
                'accuracy': [],
                'gradient_norm': [],
                'activation_mean': [],
                'influence': []
            }
        
        tracker = self.layer_performance_tracker[layer_idx]
        
        # 记录性能指标
        for metric, value in performance_metrics.items():
            if metric in tracker:
                tracker[metric].append(value)
        
        # 如果是AdaptiveLayer，记录影响力
        layer = network.layers[layer_idx]
        if isinstance(layer, AdaptiveLayer):
            tracker['influence'].append(layer.get_influence())
        
        # 保持历史记录长度
        max_history = 100
        for metric_history in tracker.values():
            if len(metric_history) > max_history:
                metric_history[:] = metric_history[-max_history:]
    
    def evaluate_layer_effectiveness(self, layer_idx: int) -> Dict[str, Any]:
        """评估新层的效果"""
        if layer_idx not in self.layer_performance_tracker:
            return {'status': 'no_data'}
        
        tracker = self.layer_performance_tracker[layer_idx]
        
        evaluation = {
            'status': 'evaluated',
            'data_points': len(tracker.get('loss', [])),
            'metrics': {}
        }
        
        for metric, history in tracker.items():
            if history:
                evaluation['metrics'][metric] = {
                    'mean': np.mean(history),
                    'std': np.std(history),
                    'trend': 'improving' if len(history) > 1 and history[-1] < history[0] else 'stable',
                    'latest': history[-1]
                }
        
        return evaluation
    
    def get_insertion_statistics(self) -> Dict[str, Any]:
        """获取插入操作统计"""
        if not self.inserted_layers_history:
            return {'total_insertions': 0}
        
        stats = {
            'total_insertions': len(self.inserted_layers_history),
            'insertion_reasons': {},
            'layer_types': {},
            'depth_changes': [],
            'recent_insertions': self.inserted_layers_history[-5:]
        }
        
        for operation in self.inserted_layers_history:
            # 统计插入原因
            reason = operation['insertion_reason']
            stats['insertion_reasons'][reason] = stats['insertion_reasons'].get(reason, 0) + 1
            
            # 统计层类型
            layer_type = operation['layer_type']
            stats['layer_types'][layer_type] = stats['layer_types'].get(layer_type, 0) + 1
            
            # 记录深度变化
            depth_change = operation['network_depth_after'] - operation['network_depth_before']
            stats['depth_changes'].append(depth_change)
        
        return stats

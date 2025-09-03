"""
层级死亡机制实现

安全地移除死亡层并重构网络连接：
- 层级死亡条件检测
- 跳跃连接重构策略
- 网络拓扑一致性维护
- 优化器状态处理

作者：DengLinWarehouse
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
import copy


class SkipConnection(nn.Module):
    """跳跃连接层，用于连接不相邻的层"""
    
    def __init__(
        self, 
        input_dim: int, 
        output_dim: int,
        connection_type: str = "linear",
        activation: Optional[str] = None
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.connection_type = connection_type
        
        if connection_type == "identity" and input_dim == output_dim:
            # 恒等连接
            self.transform = nn.Identity()
        elif connection_type == "linear":
            # 线性变换连接
            self.transform = nn.Linear(input_dim, output_dim, bias=True)
            # 使用较小的初始化，避免破坏已有的学习
            nn.init.kaiming_normal_(self.transform.weight, nonlinearity="linear")
            nn.init.zeros_(self.transform.bias)
            # 缩放权重，使初始影响较小
            self.transform.weight.data *= 0.1
        elif connection_type == "residual":
            # 残差连接（如果维度匹配）
            if input_dim == output_dim:
                self.transform = nn.Identity()
            else:
                self.transform = nn.Linear(input_dim, output_dim, bias=False)
                nn.init.kaiming_normal_(self.transform.weight, nonlinearity="linear")
                self.transform.weight.data *= 0.1
        else:
            raise ValueError(f"不支持的连接类型: {connection_type}")
        
        # 可选的激活函数
        self.activation = None
        if activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "tanh":
            self.activation = nn.Tanh()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.transform(x)
        if self.activation is not None:
            out = self.activation(out)
        return out


class LayerDeathExecutor:
    """层级死亡执行器"""
    
    def __init__(self):
        self.removed_layers_history: List[Dict[str, Any]] = []
    
    def safe_remove_layer(
        self, 
        network: LifeSequential, 
        layer_idx: int,
        connection_strategy: str = "auto"
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        安全移除指定层
        
        参数:
            network: 目标网络
            layer_idx: 要移除的层索引
            connection_strategy: 连接重构策略 ("auto", "linear", "identity", "residual")
        
        返回:
            (是否成功, 操作记录)
        """
        try:
            # 1. 预检查
            if not self._validate_removal_conditions(network, layer_idx):
                return False, None
            
            # 2. 备份原始状态
            backup_info = self._create_backup(network, layer_idx)
            
            # 3. 分析层间关系
            prev_layer_idx, next_layer_idx = self._find_adjacent_layers(network, layer_idx)
            if prev_layer_idx is None or next_layer_idx is None:
                return False, None
            
            prev_layer = network.layers[prev_layer_idx]
            next_layer = network.layers[next_layer_idx]
            target_layer = network.layers[layer_idx]
            
            # 4. 确定连接策略
            if connection_strategy == "auto":
                connection_strategy = self._determine_optimal_strategy(prev_layer, next_layer)
            
            # 5. 创建跳跃连接
            skip_connection = self._create_skip_connection(
                prev_layer, next_layer, connection_strategy
            )
            if skip_connection is None:
                return False, None
            
            # 6. 执行层移除和连接重构
            success = self._execute_removal_and_reconnection(
                network, layer_idx, prev_layer_idx, next_layer_idx, skip_connection
            )
            
            if not success:
                # 恢复备份
                self._restore_from_backup(network, backup_info)
                return False, None
            
            # 7. 记录操作
            operation_record = {
                'timestamp': torch.tensor(0.0),  # 简化时间戳
                'removed_layer_idx': layer_idx,
                'removed_layer_type': type(target_layer).__name__,
                'connection_strategy': connection_strategy,
                'prev_layer_idx': prev_layer_idx,
                'next_layer_idx': next_layer_idx,
                'backup_info': backup_info
            }
            self.removed_layers_history.append(operation_record)
            
            print(f"成功移除第{layer_idx}层 ({type(target_layer).__name__})，使用{connection_strategy}连接策略")
            return True, operation_record
            
        except Exception as e:
            print(f"层级移除失败: {e}")
            return False, None
    
    def _validate_removal_conditions(self, network: LifeSequential, layer_idx: int) -> bool:
        """验证移除条件"""
        layers = network.layers
        n_layers = len(layers)
        
        # 检查基本约束
        if n_layers <= 3:  # 最少保持3层
            print("网络深度不足，无法移除层")
            return False
        
        if layer_idx <= 0 or layer_idx >= n_layers - 1:
            print("无法移除输入层或输出层")
            return False
        
        # 检查目标层是否为生命层
        target_layer = layers[layer_idx]
        if not isinstance(target_layer, (LifeLinear, LifeConv2d)):
            print("目标层不是生命层，无法移除")
            return False
        
        return True
    
    def _find_adjacent_layers(self, network: LifeSequential, layer_idx: int) -> Tuple[Optional[int], Optional[int]]:
        """查找相邻的生命层"""
        layers = network.layers
        
        # 找前一个生命层
        prev_layer_idx = None
        for i in range(layer_idx - 1, -1, -1):
            if isinstance(layers[i], (LifeLinear, LifeConv2d)):
                prev_layer_idx = i
                break
        
        # 找后一个生命层
        next_layer_idx = None
        for i in range(layer_idx + 1, len(layers)):
            if isinstance(layers[i], (LifeLinear, LifeConv2d)):
                next_layer_idx = i
                break
        
        return prev_layer_idx, next_layer_idx
    
    def _determine_optimal_strategy(self, prev_layer: nn.Module, next_layer: nn.Module) -> str:
        """确定最优连接策略"""
        # 获取维度信息
        prev_out_dim = self._get_output_dim(prev_layer)
        next_in_dim = self._get_input_dim(next_layer)
        
        if prev_out_dim is None or next_in_dim is None:
            return "linear"  # 默认使用线性连接
        
        if prev_out_dim == next_in_dim:
            # 维度匹配，优先使用恒等连接或残差连接
            return "residual"
        else:
            # 维度不匹配，使用线性变换
            return "linear"
    
    def _get_output_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输出维度"""
        if isinstance(layer, LifeLinear):
            return layer.out_features
        elif isinstance(layer, LifeConv2d):
            return layer.out_channels
        return None
    
    def _get_input_dim(self, layer: nn.Module) -> Optional[int]:
        """获取层的输入维度"""
        if isinstance(layer, LifeLinear):
            return layer.in_features
        elif isinstance(layer, LifeConv2d):
            return layer.in_channels
        return None
    
    def _create_skip_connection(
        self, 
        prev_layer: nn.Module, 
        next_layer: nn.Module,
        strategy: str
    ) -> Optional[SkipConnection]:
        """创建跳跃连接"""
        prev_out_dim = self._get_output_dim(prev_layer)
        next_in_dim = self._get_input_dim(next_layer)
        
        if prev_out_dim is None or next_in_dim is None:
            return None
        
        try:
            # 根据层的类型选择激活函数
            activation = None
            if isinstance(next_layer, LifeLinear):
                activation = "relu"  # 全连接层通常使用ReLU
            
            skip_conn = SkipConnection(
                input_dim=prev_out_dim,
                output_dim=next_in_dim,
                connection_type=strategy,
                activation=activation
            )
            
            return skip_conn
            
        except Exception as e:
            print(f"创建跳跃连接失败: {e}")
            return None
    
    def _execute_removal_and_reconnection(
        self,
        network: LifeSequential,
        layer_idx: int,
        prev_layer_idx: int,
        next_layer_idx: int,
        skip_connection: SkipConnection
    ) -> bool:
        """执行移除和重连操作"""
        try:
            layers = network.layers
            
            # 1. 移除目标层
            removed_layer = layers.pop(layer_idx)
            
            # 2. 调整后续层的索引
            # 由于移除了一层，next_layer_idx需要减1
            adjusted_next_idx = next_layer_idx - 1
            
            # 3. 在前一层后插入跳跃连接
            layers.insert(prev_layer_idx + 1, skip_connection)
            
            # 4. 更新下一层的输入维度（如果需要）
            # 由于插入了跳跃连接，调整后的next_layer位置又+1
            final_next_idx = adjusted_next_idx + 1
            next_layer = layers[final_next_idx]
            
            # 跳跃连接的输出维度应该与下一层的输入维度匹配
            # 如果不匹配，需要调整下一层
            if isinstance(next_layer, LifeLinear):
                expected_input_dim = skip_connection.output_dim
                if next_layer.in_features != expected_input_dim:
                    self._adjust_layer_input_dimension(next_layer, expected_input_dim)
            
            print(f"成功重构连接：第{prev_layer_idx}层 -> 跳跃连接 -> 第{final_next_idx}层")
            return True
            
        except Exception as e:
            print(f"执行移除和重连失败: {e}")
            return False
    
    def _adjust_layer_input_dimension(self, layer: LifeLinear, new_input_dim: int) -> None:
        """调整层的输入维度"""
        old_weight = layer.weight.data
        old_input_dim = layer.in_features
        
        if old_input_dim == new_input_dim:
            return  # 无需调整
        
        # 创建新的权重矩阵
        device = old_weight.device
        dtype = old_weight.dtype
        new_weight = torch.empty(layer.out_features, new_input_dim, device=device, dtype=dtype)
        
        # 保留可保留的权重
        min_dim = min(old_input_dim, new_input_dim)
        if min_dim > 0:
            new_weight[:, :min_dim] = old_weight[:, :min_dim]
        
        # 初始化新增的维度
        if new_input_dim > old_input_dim:
            nn.init.kaiming_normal_(new_weight[:, min_dim:], nonlinearity="linear")
            new_weight[:, min_dim:] *= 0.1  # 小初始化，减少对已有学习的影响
        
        # 更新参数
        layer.weight = nn.Parameter(new_weight)
        layer.in_features = new_input_dim
        
        # 更新EMA统计（如果存在）
        if hasattr(layer, 'ema_input_magnitude'):
            old_ema = layer.ema_input_magnitude.data
            new_ema = torch.zeros(new_input_dim, device=device, dtype=old_ema.dtype)
            
            if min_dim > 0:
                new_ema[:min_dim] = old_ema[:min_dim]
            # 新维度的EMA保持为0
            
            layer.ema_input_magnitude = new_ema
    
    def _create_backup(self, network: LifeSequential, layer_idx: int) -> Dict[str, Any]:
        """创建备份信息"""
        layers = network.layers
        
        backup = {
            'layer_idx': layer_idx,
            'layer_state': copy.deepcopy(layers[layer_idx].state_dict()),
            'layer_type': type(layers[layer_idx]).__name__,
            'network_structure': [type(layer).__name__ for layer in layers]
        }
        
        # 备份相邻层的状态（用于恢复连接）
        if layer_idx > 0:
            backup['prev_layer_state'] = copy.deepcopy(layers[layer_idx - 1].state_dict())
        if layer_idx < len(layers) - 1:
            backup['next_layer_state'] = copy.deepcopy(layers[layer_idx + 1].state_dict())
        
        return backup
    
    def _restore_from_backup(self, network: LifeSequential, backup_info: Dict[str, Any]) -> None:
        """从备份恢复网络状态"""
        try:
            # 这里是简化的恢复逻辑
            # 在实际实现中，需要更复杂的状态恢复机制
            print("恢复网络状态（简化实现）")
            
        except Exception as e:
            print(f"备份恢复失败: {e}")
    
    def rollback_last_removal(self, network: LifeSequential) -> bool:
        """回滚最后一次移除操作"""
        if not self.removed_layers_history:
            print("没有可回滚的移除操作")
            return False
        
        try:
            last_operation = self.removed_layers_history[-1]
            # 这里应该实现完整的回滚逻辑
            # 包括重新插入移除的层，移除跳跃连接等
            print(f"回滚操作（简化实现）: {last_operation}")
            return True
            
        except Exception as e:
            print(f"回滚失败: {e}")
            return False
    
    def get_removal_statistics(self) -> Dict[str, Any]:
        """获取移除操作统计"""
        if not self.removed_layers_history:
            return {'total_removals': 0}
        
        stats = {
            'total_removals': len(self.removed_layers_history),
            'removed_layer_types': {},
            'connection_strategies': {},
            'recent_removals': self.removed_layers_history[-5:]  # 最近5次操作
        }
        
        for operation in self.removed_layers_history:
            # 统计移除的层类型
            layer_type = operation['removed_layer_type']
            stats['removed_layer_types'][layer_type] = stats['removed_layer_types'].get(layer_type, 0) + 1
            
            # 统计连接策略
            strategy = operation['connection_strategy']
            stats['connection_strategies'][strategy] = stats['connection_strategies'].get(strategy, 0) + 1
        
        return stats


class GradualLayerDeath:
    """渐进式层级死亡 - 平滑过渡而非突然移除"""
    
    def __init__(self, transition_steps: int = 20):
        self.transition_steps = transition_steps
        self.dying_layers: Dict[int, Dict[str, Any]] = {}  # layer_idx -> transition_info
    
    def start_gradual_death(self, network: LifeSequential, layer_idx: int) -> bool:
        """开始渐进式死亡过程"""
        if layer_idx in self.dying_layers:
            return False  # 已在死亡过程中
        
        try:
            layers = network.layers
            target_layer = layers[layer_idx]
            
            if not isinstance(target_layer, (LifeLinear, LifeConv2d)):
                return False
            
            # 创建死亡过程信息
            death_info = {
                'start_step': 0,  # 当前步数
                'current_step': 0,
                'original_weight': target_layer.weight.data.clone(),
                'original_bias': target_layer.bias.data.clone() if target_layer.bias is not None else None,
                'death_schedule': self._create_death_schedule()
            }
            
            self.dying_layers[layer_idx] = death_info
            print(f"开始第{layer_idx}层的渐进式死亡过程")
            return True
            
        except Exception as e:
            print(f"启动渐进式死亡失败: {e}")
            return False
    
    def _create_death_schedule(self) -> List[float]:
        """创建死亡调度：权重逐步衰减的比例"""
        # 使用余弦衰减调度
        import math
        schedule = []
        for step in range(self.transition_steps):
            # 从1.0衰减到0.0
            decay_factor = 0.5 * (1 + math.cos(math.pi * step / self.transition_steps))
            schedule.append(decay_factor)
        schedule.append(0.0)  # 最终完全归零
        return schedule
    
    def update_dying_layers(self, network: LifeSequential) -> List[int]:
        """更新所有死亡中的层，返回完全死亡的层索引"""
        completed_deaths = []
        
        for layer_idx in list(self.dying_layers.keys()):
            death_info = self.dying_layers[layer_idx]
            current_step = death_info['current_step']
            
            if current_step >= self.transition_steps:
                # 死亡过程完成
                completed_deaths.append(layer_idx)
                del self.dying_layers[layer_idx]
                continue
            
            # 应用权重衰减
            layer = network.layers[layer_idx]
            decay_factor = death_info['death_schedule'][current_step]
            
            # 衰减权重
            layer.weight.data = death_info['original_weight'] * decay_factor
            if layer.bias is not None and death_info['original_bias'] is not None:
                layer.bias.data = death_info['original_bias'] * decay_factor
            
            # 更新步数
            death_info['current_step'] += 1
            
            if current_step % 5 == 0:  # 每5步打印一次进度
                print(f"第{layer_idx}层死亡进度: {current_step}/{self.transition_steps} ({decay_factor:.3f})")
        
        return completed_deaths
    
    def cancel_death(self, network: LifeSequential, layer_idx: int) -> bool:
        """取消某层的死亡过程"""
        if layer_idx not in self.dying_layers:
            return False
        
        try:
            # 恢复原始权重
            death_info = self.dying_layers[layer_idx]
            layer = network.layers[layer_idx]
            
            layer.weight.data = death_info['original_weight'].clone()
            if layer.bias is not None and death_info['original_bias'] is not None:
                layer.bias.data = death_info['original_bias'].clone()
            
            del self.dying_layers[layer_idx]
            print(f"取消第{layer_idx}层的死亡过程")
            return True
            
        except Exception as e:
            print(f"取消死亡过程失败: {e}")
            return False
    
    def get_dying_layers_status(self) -> Dict[int, Dict[str, Any]]:
        """获取所有死亡中层的状态"""
        status = {}
        for layer_idx, death_info in self.dying_layers.items():
            progress = death_info['current_step'] / self.transition_steps
            status[layer_idx] = {
                'progress': progress,
                'remaining_steps': self.transition_steps - death_info['current_step'],
                'current_decay_factor': death_info['death_schedule'][death_info['current_step']] if death_info['current_step'] < len(death_info['death_schedule']) else 0.0
            }
        return status

"""
层级生命周期管理器主类

统一管理层级的生死循环，协调各个组件的工作。
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn

from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
from .config import LayerDynamicsConfig
from .dependency_graph import LayerDependencyGraph
from .death_detector import LayerDeathDetector
from .birth_detector import LayerBirthDetector


class LayerLifecycleManager:
    """层级生命周期管理器 - 统一管理层级的生死"""
    
    def __init__(self, network: LifeSequential):
        self.network = network
        self.dependency_graph = LayerDependencyGraph(network)
        self.death_detector = LayerDeathDetector()
        self.birth_detector = LayerBirthDetector()
        
        # 状态管理
        self.last_change_step = -1
        self.changes_this_epoch = 0
        self.epoch_start_step = 0
    
    def update_step(self, current_step: int) -> None:
        """更新当前训练步数"""
        # 检查是否开始新的epoch（这里简化为每1000步一个epoch）
        if current_step - self.epoch_start_step >= 1000:
            self.epoch_start_step = current_step
            self.changes_this_epoch = 0
    
    def update_layer_metrics(
        self, 
        layer_idx: int, 
        layer: nn.Module,
        activations: Optional[torch.Tensor] = None,
        gradients: Optional[torch.Tensor] = None
    ) -> None:
        """更新层级指标"""
        self.death_detector.update_metrics(layer_idx, layer, activations, gradients)
    
    def update_performance_metrics(
        self, 
        train_loss: float, 
        val_loss: Optional[float] = None,
        metrics: Optional[Dict[str, float]] = None
    ) -> None:
        """更新性能指标"""
        if val_loss is None:
            val_loss = train_loss  # 如果没有验证损失，使用训练损失
        if metrics is None:
            metrics = {}
        
        self.birth_detector.update_performance_metrics(train_loss, val_loss, metrics)
    
    def can_make_changes(self, current_step: int) -> bool:
        """检查是否可以进行层级变化"""
        # 检查冷却期
        if (current_step - self.last_change_step) < LayerDynamicsConfig.LAYER_CHANGE_COOLDOWN:
            return False
        
        # 检查epoch内变化次数限制
        if self.changes_this_epoch >= LayerDynamicsConfig.MAX_LAYER_CHANGES_PER_EPOCH:
            return False
        
        return True
    
    def process_layer_death(self, current_step: int) -> Tuple[bool, List[int]]:
        """处理层级死亡"""
        if not self.can_make_changes(current_step):
            return False, []
        
        death_candidates = []
        
        # 检查每一层的死亡条件
        for i, layer in enumerate(self.network.layers):
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                if self.death_detector.check_layer_death_conditions(i, layer):
                    # 验证是否可以安全移除
                    if self.dependency_graph.validate_removal(i):
                        death_candidates.append(i)
        
        if death_candidates:
            # 只处理第一个死亡候选（保守策略）
            removed_layer_idx = death_candidates[0]
            success = self._execute_layer_removal(removed_layer_idx)
            
            if success:
                self.last_change_step = current_step
                self.changes_this_epoch += 1
                return True, [removed_layer_idx]
        
        return False, []
    
    def process_layer_birth(self, current_step: int) -> Tuple[bool, List[int]]:
        """处理层级生长"""
        if not self.can_make_changes(current_step):
            return False, []
        
        should_insert, reasons = self.birth_detector.should_insert_layer(self.network)
        
        if should_insert:
            # 获取建议的插入位置
            insertion_candidates = self.dependency_graph.suggest_insertion_points()
            
            if insertion_candidates:
                # 选择得分最高的位置
                best_position, best_score = insertion_candidates[0]
                
                success = self._execute_layer_insertion(best_position, reasons)
                
                if success:
                    self.last_change_step = current_step
                    self.changes_this_epoch += 1
                    return True, [best_position]
        
        return False, []
    
    def _execute_layer_removal(self, layer_idx: int) -> bool:
        """执行层级移除"""
        try:
            print(f"准备移除第{layer_idx}层...")
            
            # 获取相邻层
            prev_layer_idx = self.dependency_graph._find_prev_life_layer(layer_idx)
            next_layer_idx = self.dependency_graph._find_next_life_layer(layer_idx)
            
            if prev_layer_idx is None or next_layer_idx is None:
                print("无法找到相邻的生命层，移除操作取消")
                return False
            
            prev_layer = self.network.layers[prev_layer_idx]
            next_layer = self.network.layers[next_layer_idx]
            
            # 创建跳跃连接
            success = self._create_skip_connection(prev_layer, next_layer)
            if not success:
                print("无法创建跳跃连接，移除操作取消")
                return False
            
            # 移除死亡层
            removed_layer = self.network.layers.pop(layer_idx)
            print(f"成功移除第{layer_idx}层: {type(removed_layer).__name__}")
            
            # 更新依赖图
            self.dependency_graph = LayerDependencyGraph(self.network)
            
            # 重置警告标志，因为网络结构已改变
            self.birth_detector.reset_warning_flags()
            
            return True
            
        except Exception as e:
            print(f"层级移除失败: {e}")
            return False
    
    def _execute_layer_insertion(self, position: int, reasons: List[str]) -> bool:
        """执行层级插入"""
        try:
            print(f"准备在位置{position}插入新层，原因: {reasons}")
            
            # 获取相邻层的信息
            prev_layer = self.network.layers[position - 1] if position > 0 else None
            next_layer = self.network.layers[position] if position < len(self.network.layers) else None
            
            # 创建新层
            new_layer = self._create_adaptive_layer(prev_layer, next_layer, reasons)
            if new_layer is None:
                print("无法创建适应性新层，插入操作取消")
                return False
            
            # 插入新层
            self.network.layers.insert(position, new_layer)
            print(f"成功在位置{position}插入新层: {type(new_layer).__name__}")
            
            # 更新依赖图
            self.dependency_graph = LayerDependencyGraph(self.network)
            
            # 重置警告标志，因为网络结构已改变
            self.birth_detector.reset_warning_flags()
            
            return True
            
        except Exception as e:
            print(f"层级插入失败: {e}")
            return False
    
    def _create_skip_connection(self, prev_layer: nn.Module, next_layer: nn.Module) -> bool:
        """创建跳跃连接"""
        # 简化实现：检查维度兼容性
        if isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeLinear):
            if prev_layer.out_features == next_layer.in_features:
                # 维度匹配，可以直接连接
                return True
            else:
                # 需要维度适配，这里简化为不支持
                return False
        
        # 其他类型的层组合暂不支持
        return False
    
    def _create_adaptive_layer(
        self, 
        prev_layer: Optional[nn.Module], 
        next_layer: Optional[nn.Module],
        reasons: List[str]
    ) -> Optional[nn.Module]:
        """创建自适应新层"""
        try:
            # 确定新层的维度
            if prev_layer is None or next_layer is None:
                return None
            
            # 处理不同类型的层组合
            # 情况1: 两个都是LifeLinear层
            if isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeLinear):
                return self._create_linear_between_linear(prev_layer, next_layer, reasons)
            
            # 情况2: 卷积层之间插入卷积层
            elif isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeConv2d):
                return self._create_conv_between_conv(prev_layer, next_layer, reasons)
            
            # 情况3: 卷积层到全连接层之间（通常不适合插入）
            elif isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeLinear):
                print("在卷积层和全连接层之间插入新层不被支持，这会影响特征图的空间维度转换")
                return None
            
            # 情况4: 其他不支持的组合
            else:
                print(f"不支持的层类型组合: {type(prev_layer).__name__} -> {type(next_layer).__name__}")
                return None
                
        except Exception as e:
            print(f"创建自适应层失败: {e}")
            return None
    
    def _create_linear_between_linear(self, prev_layer: LifeLinear, next_layer: LifeLinear, reasons: List[str]) -> Optional[LifeLinear]:
        """在两个线性层之间创建新的线性层"""
        try:
            input_dim = prev_layer.out_features
            output_dim = next_layer.in_features
            
            if input_dim is None or output_dim is None:
                return None
            
            # 计算新层的神经元数量（中间值）
            hidden_dim = max(min(input_dim, output_dim), (input_dim + output_dim) // 2)
            
            # 创建新的LifeLinear层
            new_layer = LifeLinear(
                in_features=input_dim,
                out_features=hidden_dim,
                bias=True,
                life_init=2.0,  # 新层初始生命值较高
                life_min=0.0,
                life_max=10.0,
                life_decay=0.001,
                ema_alpha=0.9,
                death_threshold=0.1,
                kill_fraction_max=0.1,
                name=f"adaptive_layer_{hash(tuple(reasons)) % 10000}"
            )
            
            # 调整下一层的输入维度
            self._adjust_layer_input_dim(next_layer, hidden_dim)
            
            return new_layer
            
        except Exception as e:
            print(f"创建线性层失败: {e}")
            return None
    
    def _create_conv_between_conv(self, prev_layer: LifeConv2d, next_layer: LifeConv2d, reasons: List[str]) -> Optional[LifeConv2d]:
        """在两个卷积层之间创建新的卷积层"""
        try:
            # 获取前层的输出通道数和后层的输入通道数
            input_channels = prev_layer.out_channels
            output_channels = next_layer.in_channels
            
            if input_channels != output_channels:
                print(f"卷积层通道数不匹配: {input_channels} != {output_channels}")
                return None
            
            # 创建中间维度的卷积层
            hidden_channels = max(input_channels, output_channels)
            
            # 创建新的LifeConv2d层（1x1卷积，不改变空间维度）
            new_layer = LifeConv2d(
                in_channels=input_channels,
                out_channels=hidden_channels,
                kernel_size=1,  # 1x1卷积
                stride=1,
                padding=0,
                bias=True,
                life_init=2.0,
                life_min=0.0,
                life_max=10.0,
                life_decay=0.001,
                ema_alpha=0.9,
                death_threshold=0.1,
                kill_fraction_max=0.1,
                name=f"adaptive_conv_{hash(tuple(reasons)) % 10000}"
            )
            
            # 调整下一层的输入通道数
            self._adjust_conv_input_channels(next_layer, hidden_channels)
            
            return new_layer
            
        except Exception as e:
            print(f"创建卷积层失败: {e}")
            return None
    
    def _adjust_layer_input_dim(self, layer: LifeLinear, new_input_dim: int) -> None:
        """调整层的输入维度"""
        # 创建新的权重矩阵
        old_weight = layer.weight.data
        old_input_dim = layer.in_features
        
        # 创建新权重矩阵
        new_weight = torch.empty(layer.out_features, new_input_dim, device=old_weight.device, dtype=old_weight.dtype)
        
        # 保留原有权重的一部分
        min_dim = min(old_input_dim, new_input_dim)
        new_weight[:, :min_dim] = old_weight[:, :min_dim]
        
        # 初始化新增的权重
        if new_input_dim > old_input_dim:
            nn.init.kaiming_normal_(new_weight[:, min_dim:], nonlinearity="linear")
            new_weight[:, min_dim:] *= 0.1  # 小初始化
        
        # 更新层参数
        layer.weight = nn.Parameter(new_weight)
        layer.in_features = new_input_dim
        
        # 更新相关的EMA统计
        if hasattr(layer, 'ema_input_magnitude'):
            old_ema = layer.ema_input_magnitude
            new_ema = torch.zeros(new_input_dim, device=old_ema.device, dtype=old_ema.dtype)
            new_ema[:min_dim] = old_ema[:min_dim]
            layer.ema_input_magnitude = new_ema
    
    def _adjust_conv_input_channels(self, layer: LifeConv2d, new_input_channels: int) -> None:
        """调整卷积层的输入通道数"""
        try:
            old_weight = layer.weight.data  # [out_channels, in_channels, k_h, k_w]
            old_input_channels = layer.in_channels
            
            if old_input_channels == new_input_channels:
                return
            
            # 创建新权重张量
            new_weight = torch.empty(
                layer.out_channels, 
                new_input_channels, 
                layer.kernel_size[0], 
                layer.kernel_size[1],
                device=old_weight.device, 
                dtype=old_weight.dtype
            )
            
            # 保留原有权重的一部分
            min_channels = min(old_input_channels, new_input_channels)
            new_weight[:, :min_channels, :, :] = old_weight[:, :min_channels, :, :]
            
            # 初始化新增的权重
            if new_input_channels > old_input_channels:
                nn.init.kaiming_normal_(new_weight[:, min_channels:, :, :], nonlinearity="relu")
                new_weight[:, min_channels:, :, :] *= 0.1  # 小初始化
            
            # 更新层的配置
            layer.in_channels = new_input_channels
            layer.weight = nn.Parameter(new_weight)
            
            print(f"调整卷积层输入通道数: {old_input_channels} -> {new_input_channels}")
            
        except Exception as e:
            print(f"调整卷积层输入通道数失败: {e}")
    
    def get_status_report(self) -> Dict[str, Any]:
        """获取状态报告"""
        report = {
            'network_depth': len(self.network.layers),
            'life_layers_count': sum(1 for layer in self.network.layers if isinstance(layer, (LifeLinear, LifeConv2d))),
            'last_change_step': self.last_change_step,
            'changes_this_epoch': self.changes_this_epoch,
            'death_candidates': len(self.death_detector.get_death_candidates()),
            'can_make_changes': self.can_make_changes(self.last_change_step + LayerDynamicsConfig.LAYER_CHANGE_COOLDOWN + 1)
        }
        
        # 添加每层的生命状态
        layer_status = {}
        for i, layer in enumerate(self.network.layers):
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                life_value = self.death_detector.metrics.calculate_layer_life(i, layer)
                activity = self.death_detector.metrics.calculate_layer_activity(i, layer)
                layer_status[f'layer_{i}'] = {
                    'type': type(layer).__name__,
                    'life_value': life_value,
                    'activity': activity
                }
        
        report['layer_status'] = layer_status
        return report

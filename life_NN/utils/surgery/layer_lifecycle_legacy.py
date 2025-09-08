"""
层级生命周期管理模块

实现网络层级的动态生长与死亡机制：
- 层级重要性评估和生命周期管理
- 层级死亡检测和安全移除
- 层级生长触发和智能插入
- 全局结构完整性保护

作者：DengLinWarehouse
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
import time
import numpy as np


# 层级动态变化的全局配置
class LayerDynamicsConfig:
    """层级动态变化的配置参数"""
    
    # 安全约束
    MIN_NETWORK_DEPTH = 3  # 最小网络深度
    MAX_LAYER_CHANGES_PER_EPOCH = 1  # 每个epoch最多的层级变化次数
    LAYER_CHANGE_COOLDOWN = 50  # 层级变化后的冷却期（训练步数）
    
    # 层级死亡阈值
    LAYER_DEATH_NEURON_RATIO = 0.05  # 层内存活神经元比例阈值
    LAYER_DEATH_LIFE_THRESHOLD = 0.02  # 层级生命值阈值
    LAYER_DEATH_ACTIVATION_THRESHOLD = 1e-6  # 激活能量阈值
    LAYER_DEATH_GRADIENT_THRESHOLD = 1e-8  # 梯度流阈值
    LAYER_DEATH_CONSECUTIVE_PERIODS = 5  # 连续低生命值的周期数
    
    # 层级生长阈值
    LAYER_BIRTH_OVERFIT_SIGNAL = 3  # 过拟合信号的连续周期数
    LAYER_BIRTH_GRADIENT_ANOMALY = 1e-3  # 梯度异常检测阈值
    LAYER_BIRTH_CAPACITY_THRESHOLD = 0.9  # 容量饱和阈值
    
    # 权重系数
    ALPHA_ACTIVITY = 0.4  # 活跃度权重
    BETA_INFO_FLOW = 0.3  # 信息流权重
    GAMMA_STRUCTURE = 0.3  # 结构贡献权重


class LayerLifeMetrics:
    """层级生命指标计算器"""
    
    def __init__(self):
        self.activation_history: Dict[int, List[float]] = {}
        self.gradient_history: Dict[int, List[float]] = {}
        self.life_history: Dict[int, List[float]] = {}
        
    def update_layer_metrics(
        self, 
        layer_idx: int, 
        layer: nn.Module,
        activations: Optional[torch.Tensor] = None,
        gradients: Optional[torch.Tensor] = None
    ) -> None:
        """更新层级指标"""
        if layer_idx not in self.activation_history:
            self.activation_history[layer_idx] = []
            self.gradient_history[layer_idx] = []
            self.life_history[layer_idx] = []
        
        # 记录激活统计
        if activations is not None:
            activation_energy = float(torch.mean(torch.abs(activations)).item())
            self.activation_history[layer_idx].append(activation_energy)
            
        # 记录梯度统计
        if gradients is not None:
            gradient_energy = float(torch.mean(torch.abs(gradients)).item())
            self.gradient_history[layer_idx].append(gradient_energy)
            
        # 保持历史记录长度
        max_history = 100
        for history in [self.activation_history, self.gradient_history, self.life_history]:
            if len(history[layer_idx]) > max_history:
                history[layer_idx] = history[layer_idx][-max_history:]
    
    def calculate_layer_activity(self, layer_idx: int, layer: nn.Module) -> float:
        """计算层级活跃度"""
        if isinstance(layer, (LifeLinear, LifeConv2d)):
            if hasattr(layer, 'alive_mask') and hasattr(layer, 'life'):
                alive_count = layer.alive_mask.sum().item()
                total_count = len(layer.alive_mask)
                if total_count > 0:
                    return alive_count / total_count
        return 1.0  # 非生命层默认活跃度为1
    
    def calculate_info_flow(self, layer_idx: int) -> float:
        """计算信息传递效率"""
        if layer_idx not in self.activation_history or layer_idx not in self.gradient_history:
            return 0.5  # 默认值
            
        activation_recent = self.activation_history[layer_idx][-10:] if self.activation_history[layer_idx] else [0.5]
        gradient_recent = self.gradient_history[layer_idx][-10:] if self.gradient_history[layer_idx] else [0.5]
        
        avg_activation = np.mean(activation_recent)
        avg_gradient = np.mean(gradient_recent)
        
        return float(avg_activation * avg_gradient)
    
    def calculate_structure_contribution(self, layer_idx: int, layer: nn.Module) -> float:
        """计算结构贡献度"""
        if isinstance(layer, (LifeLinear, LifeConv2d)) and hasattr(layer, 'life'):
            life_scores = layer.life.detach().cpu().numpy()
            alive_mask = layer.alive_mask.detach().cpu().numpy() if hasattr(layer, 'alive_mask') else np.ones_like(life_scores)
            
            # 只考虑活跃神经元的生命值
            active_life_scores = life_scores[alive_mask]
            if len(active_life_scores) > 0:
                return float(np.mean(active_life_scores))
        return 1.0
    
    def calculate_layer_life(self, layer_idx: int, layer: nn.Module) -> float:
        """计算综合层级生命值"""
        activity = self.calculate_layer_activity(layer_idx, layer)
        info_flow = self.calculate_info_flow(layer_idx)
        structure = self.calculate_structure_contribution(layer_idx, layer)
        
        layer_life = (
            LayerDynamicsConfig.ALPHA_ACTIVITY * activity +
            LayerDynamicsConfig.BETA_INFO_FLOW * info_flow +
            LayerDynamicsConfig.GAMMA_STRUCTURE * structure
        )
        
        # 记录历史
        if layer_idx not in self.life_history:
            self.life_history[layer_idx] = []
        self.life_history[layer_idx].append(layer_life)
        
        return layer_life


class LayerDependencyGraph:
    """层级依赖关系图，管理层间连接和约束"""
    
    def __init__(self, network: LifeSequential):
        self.network = network
        self.dependency_matrix = self._build_dependency_matrix()
        self.critical_paths = self._identify_critical_paths()
    
    def _build_dependency_matrix(self) -> torch.Tensor:
        """构建层间依赖矩阵"""
        n_layers = len(self.network.layers)
        deps = torch.zeros(n_layers, n_layers, dtype=torch.bool)
        
        # 建立顺序连接
        for i in range(n_layers - 1):
            deps[i, i + 1] = True
        
        # 检测跳跃连接（如果实现了）
        for i, layer in enumerate(self.network.layers):
            if hasattr(layer, 'skip_connections'):
                for target_idx in layer.skip_connections:
                    if 0 <= target_idx < n_layers:
                        deps[i, target_idx] = True
        
        return deps
    
    def _identify_critical_paths(self) -> List[List[int]]:
        """识别关键路径"""
        n_layers = len(self.network.layers)
        if n_layers == 0:
            return []
        
        # 简单实现：从输入到输出的直接路径
        paths = []
        
        # 主路径：0 -> 1 -> 2 -> ... -> n-1
        if n_layers > 0:
            main_path = list(range(n_layers))
            paths.append(main_path)
        
        return paths
    
    def validate_removal(self, layer_idx: int) -> bool:
        """验证移除特定层是否会破坏关键路径"""
        n_layers = len(self.network.layers)
        
        # 检查基本约束
        if n_layers <= LayerDynamicsConfig.MIN_NETWORK_DEPTH:
            return False
        
        if layer_idx == 0 or layer_idx == n_layers - 1:
            return False  # 不能移除第一层或最后一层
        
        # 检查是否能建立跨层连接
        prev_layer_idx = self._find_prev_life_layer(layer_idx)
        next_layer_idx = self._find_next_life_layer(layer_idx)
        
        if prev_layer_idx is None or next_layer_idx is None:
            return False
        
        # 检查维度兼容性
        prev_layer = self.network.layers[prev_layer_idx]
        next_layer = self.network.layers[next_layer_idx]
        
        return self._check_dimension_compatibility(prev_layer, next_layer)
    
    def _find_prev_life_layer(self, layer_idx: int) -> Optional[int]:
        """找到前一个生命层"""
        for i in range(layer_idx - 1, -1, -1):
            layer = self.network.layers[i]
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                return i
        return None
    
    def _find_next_life_layer(self, layer_idx: int) -> Optional[int]:
        """找到后一个生命层"""
        for i in range(layer_idx + 1, len(self.network.layers)):
            layer = self.network.layers[i]
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                return i
        return None
    
    def _check_dimension_compatibility(self, layer1: nn.Module, layer2: nn.Module) -> bool:
        """检查两层之间的维度兼容性"""
        # 获取输出维度
        out_dim1 = None
        if isinstance(layer1, LifeLinear):
            out_dim1 = layer1.out_features
        elif isinstance(layer1, LifeConv2d):
            out_dim1 = layer1.out_channels
        
        # 获取输入维度
        in_dim2 = None
        if isinstance(layer2, LifeLinear):
            in_dim2 = layer2.in_features
        elif isinstance(layer2, LifeConv2d):
            in_dim2 = layer2.in_channels
        
        # 如果可以获取维度信息，检查兼容性
        if out_dim1 is not None and in_dim2 is not None:
            return out_dim1 == in_dim2
        
        # 如果无法确定，保守地返回True（允许动态适应）
        return True
    
    def suggest_insertion_points(self) -> List[Tuple[int, float]]:
        """建议新层插入位置及其得分"""
        candidates = []
        n_layers = len(self.network.layers)
        
        # 分析每个可能的插入点
        for i in range(1, n_layers):  # 不在开头或结尾插入
            score = self._score_insertion_point(i)
            if score > 0:
                candidates.append((i, score))
        
        # 按得分排序
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates
    
    def _score_insertion_point(self, position: int) -> float:
        """评估插入点的得分"""
        # 这里是简化的评分逻辑
        # 在实际实现中，应该考虑梯度流、激活分布等因素
        
        n_layers = len(self.network.layers)
        if position <= 0 or position >= n_layers:
            return 0.0
        
        # 优先在网络中间插入
        middle = n_layers // 2
        distance_from_middle = abs(position - middle)
        position_score = 1.0 / (1.0 + distance_from_middle)
        
        return position_score


class LayerDeathDetector:
    """层级死亡检测器"""
    
    def __init__(self):
        self.metrics = LayerLifeMetrics()
        self.death_candidates: Dict[int, int] = {}  # layer_idx -> consecutive_low_periods
        
    def update_metrics(
        self, 
        layer_idx: int, 
        layer: nn.Module,
        activations: Optional[torch.Tensor] = None,
        gradients: Optional[torch.Tensor] = None
    ) -> None:
        """更新层级指标"""
        self.metrics.update_layer_metrics(layer_idx, layer, activations, gradients)
    
    def check_layer_death_conditions(self, layer_idx: int, layer: nn.Module) -> bool:
        """检查层级死亡条件"""
        # 条件1: 神经元大规模死亡
        activity = self.metrics.calculate_layer_activity(layer_idx, layer)
        if activity >= LayerDynamicsConfig.LAYER_DEATH_NEURON_RATIO:
            # 如果活跃度高于阈值，重置死亡候选计数
            if layer_idx in self.death_candidates:
                del self.death_candidates[layer_idx]
            return False
        
        # 条件2: 层级生命值持续低下
        layer_life = self.metrics.calculate_layer_life(layer_idx, layer)
        if layer_life >= LayerDynamicsConfig.LAYER_DEATH_LIFE_THRESHOLD:
            # 如果生命值高于阈值，重置死亡候选计数
            if layer_idx in self.death_candidates:
                del self.death_candidates[layer_idx]
            return False
        
        # 条件3: 信息流断裂
        info_flow = self.metrics.calculate_info_flow(layer_idx)
        if info_flow >= LayerDynamicsConfig.LAYER_DEATH_ACTIVATION_THRESHOLD:
            return False
        
        # 记录连续低生命值的周期
        if layer_idx not in self.death_candidates:
            self.death_candidates[layer_idx] = 0
        self.death_candidates[layer_idx] += 1
        
        # 条件4: 连续低生命值的周期数达到阈值
        if self.death_candidates[layer_idx] >= LayerDynamicsConfig.LAYER_DEATH_CONSECUTIVE_PERIODS:
            return True
        
        return False
    
    def get_death_candidates(self) -> List[int]:
        """获取死亡候选层"""
        candidates = []
        for layer_idx, periods in self.death_candidates.items():
            if periods >= LayerDynamicsConfig.LAYER_DEATH_CONSECUTIVE_PERIODS:
                candidates.append(layer_idx)
        return candidates


class LayerBirthDetector:
    """层级生长检测器"""
    
    def __init__(self):
        self.performance_history: List[Dict[str, float]] = []
        self.gradient_anomalies: Dict[int, int] = {}  # layer_idx -> anomaly_count
        self.unsuitable_position_warned: set = set()  # 记录已经警告过的层位置
        
    def update_performance_metrics(
        self, 
        train_loss: float, 
        val_loss: float,
        metrics: Dict[str, float]
    ) -> None:
        """更新性能指标"""
        performance = {
            'train_loss': train_loss,
            'val_loss': val_loss,
            **metrics
        }
        self.performance_history.append(performance)
        
        # 保持历史记录长度
        if len(self.performance_history) > 100:
            self.performance_history = self.performance_history[-100:]
    
    def check_overfit_signal(self) -> bool:
        """检查过拟合信号"""
        if len(self.performance_history) < LayerDynamicsConfig.LAYER_BIRTH_OVERFIT_SIGNAL + 1:
            return False
        
        recent_history = self.performance_history[-LayerDynamicsConfig.LAYER_BIRTH_OVERFIT_SIGNAL:]
        
        # 检查训练损失下降但验证损失上升的模式
        train_losses = [h['train_loss'] for h in recent_history]
        val_losses = [h['val_loss'] for h in recent_history]
        
        # 训练损失趋势（期望下降）
        train_trend = np.polyfit(range(len(train_losses)), train_losses, 1)[0]
        # 验证损失趋势（过拟合时上升）
        val_trend = np.polyfit(range(len(val_losses)), val_losses, 1)[0]
        
        # 过拟合信号：训练损失下降且验证损失上升
        return train_trend < -0.001 and val_trend > 0.001
    
    def check_gradient_anomalies(self, network: LifeSequential) -> List[int]:
        """检查梯度异常，只在合适的位置（如全连接层之间）检测"""
        anomaly_layers = []
        
        for i, layer in enumerate(network.layers):
            if isinstance(layer, (LifeLinear, LifeConv2d)) and hasattr(layer, 'weight'):
                if layer.weight.grad is not None:
                    grad_norm = torch.norm(layer.weight.grad).item()
                    
                    # 检查梯度爆炸或消失
                    if grad_norm > 10.0 or grad_norm < LayerDynamicsConfig.LAYER_BIRTH_GRADIENT_ANOMALY:
                        if i not in self.gradient_anomalies:
                            self.gradient_anomalies[i] = 0
                        self.gradient_anomalies[i] += 1
                        
                        if self.gradient_anomalies[i] >= 3:  # 连续3次异常
                            # 检查是否适合在此位置插入新层
                            if self._is_suitable_insertion_position(network, i):
                                anomaly_layers.append(i)
                            else:
                                # 只在第一次时显示警告
                                if i not in self.unsuitable_position_warned:
                                    print(f"Layer {i} 梯度异常但位置不适合插入新层，跳过")
                                    self.unsuitable_position_warned.add(i)
                    else:
                        # 重置异常计数
                        if i in self.gradient_anomalies:
                            self.gradient_anomalies[i] = 0
        
        return anomaly_layers
    
    def reset_warning_flags(self) -> None:
        """重置警告标志，当网络结构改变时使用"""
        self.unsuitable_position_warned.clear()
    
    def _is_suitable_insertion_position(self, network: LifeSequential, layer_idx: int) -> bool:
        """检查是否适合在指定位置插入新层"""
        if layer_idx >= len(network.layers) - 1:
            return False  # 不在最后一层之后插入
        
        current_layer = network.layers[layer_idx]
        next_layer = network.layers[layer_idx + 1]
        
        # 只允许在两个全连接层之间插入
        
        if isinstance(current_layer, LifeLinear) and isinstance(next_layer, LifeLinear):
            return True
        
        # 可以在卷积层之间插入，但要确保它们通道数匹配
        if isinstance(current_layer, LifeConv2d) and isinstance(next_layer, LifeConv2d):
            if current_layer.out_channels == next_layer.in_channels:
                return True
        
        return False
    
    def check_capacity_saturation(self, network: LifeSequential) -> List[int]:
        """检查容量饱和"""
        saturated_layers = []
        
        for i, layer in enumerate(network.layers):
            if isinstance(layer, (LifeLinear, LifeConv2d)):
                if hasattr(layer, 'ema_importance'):
                    importance_scores = layer.ema_importance.detach().cpu().numpy()
                    
                    # 检查重要性分数是否接近饱和
                    mean_importance = np.mean(importance_scores)
                    std_importance = np.std(importance_scores)
                    
                    # 如果重要性分数的标准差很小且均值很高，说明接近饱和
                    if (mean_importance > LayerDynamicsConfig.LAYER_BIRTH_CAPACITY_THRESHOLD and 
                        std_importance < 0.1):
                        saturated_layers.append(i)
        
        return saturated_layers
    
    def should_insert_layer(self, network: LifeSequential) -> Tuple[bool, List[int]]:
        """判断是否应该插入新层"""
        insertion_reasons = []
        
        # 检查过拟合信号
        if self.check_overfit_signal():
            insertion_reasons.append("overfit_signal")
        
        # 检查梯度异常
        gradient_anomaly_layers = self.check_gradient_anomalies(network)
        if gradient_anomaly_layers:
            insertion_reasons.extend([f"gradient_anomaly_layer_{i}" for i in gradient_anomaly_layers])
        
        # 检查容量饱和
        saturated_layers = self.check_capacity_saturation(network)
        if saturated_layers:
            insertion_reasons.extend([f"capacity_saturation_layer_{i}" for i in saturated_layers])
        
        # 如果有任何插入理由，返回True
        should_insert = len(insertion_reasons) > 0
        
        return should_insert, insertion_reasons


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
            
            # 使用已导入的类型
            
            # 处理不同类型的层组合
            # 情况1: 两个都是LifeLinear层
            if isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeLinear):
                return self._create_linear_between_linear(prev_layer, next_layer)
            
            # 情况2: 卷积层之间插入卷积层
            elif isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeConv2d):
                return self._create_conv_between_conv(prev_layer, next_layer)
            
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
    
    def _create_linear_between_linear(self, prev_layer: 'LifeLinear', next_layer: 'LifeLinear') -> Optional['LifeLinear']:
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
    
    def _create_conv_between_conv(self, prev_layer: 'LifeConv2d', next_layer: 'LifeConv2d') -> Optional['LifeConv2d']:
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
    
    def _adjust_conv_input_channels(self, layer, new_input_channels: int) -> None:
        """调整卷积层的输入通道数"""
        try:
            import torch
            import torch.nn as nn
            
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

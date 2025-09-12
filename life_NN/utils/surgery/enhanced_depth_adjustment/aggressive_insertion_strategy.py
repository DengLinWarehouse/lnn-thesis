# -*- coding: utf-8 -*-
"""
激进式层级插入策略
解决生命神经网络中"差网络"难以进化成"优秀网络"的核心问题

核心创新：
1. 降低兼容性门槛，支持更多插入位置
2. 引入"救援模式"，对表现极差的网络采用激进策略
3. 多维度健康评估，更准确识别插入需求
4. 自适应插入概率，根据网络状态动态调整

作者：DengLinWarehouse
版本：v1.0 - 激进式进化策略
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from torch.nn import functional as F

from life_NN.models.layers.life_linear import LifeLinear
from life_NN.models.layers.life_conv import LifeConv2d


class AggressiveInsertionStrategy:
    """激进式层级插入策略"""
    
    def __init__(self, config: Optional[Dict] = None):
        """
        初始化激进式插入策略
        
        参数:
            config: 配置参数字典
        """
        self.config = config or {}
        
        # 救援模式阈值配置
        self.rescue_mode_thresholds = {
            'accuracy_threshold': 0.3,      # 准确率低于30%触发救援模式
            'loss_threshold': 2.0,          # 损失高于2.0触发救援模式
            'gradient_norm_threshold': 0.01, # 梯度范数低于0.01触发救援模式
            'stagnation_epochs': 10         # 连续10个epoch无改善触发救援模式
        }
        
        # 激进模式参数
        self.aggressive_params = {
            'max_insertions_per_epoch': 5,  # 每epoch最多插入5层
            'insertion_probability': 0.8,   # 插入概率80%
            'cooldown_period': 20,          # 冷却期仅20步
            'min_network_depth': 1,         # 最小深度降至1层
            'compatibility_threshold': 0.3   # 兼容性阈值降至0.3
        }
        
        # 构建增强的插入模板库
        self.enhanced_templates = self._build_enhanced_templates()
        
        # 网络状态追踪
        self.network_state_history = []
        self.rescue_mode_active = False
        
    def _build_enhanced_templates(self) -> Dict[str, Dict]:
        """构建增强的插入模板库，支持更多插入场景"""
        return {
            # 标准插入模板（兼容性要求降低）
            'linear_to_linear_relaxed': {
                'condition': self._check_linear_to_linear_relaxed,
                'create_layer': self._create_adaptive_linear,
                'compatibility_score': 0.9,  # 提高基础评分
                'description': '放宽条件的全连接层插入'
            },
            
            'conv_to_conv_relaxed': {
                'condition': self._check_conv_to_conv_relaxed,
                'create_layer': self._create_adaptive_conv,
                'compatibility_score': 0.8,
                'description': '放宽条件的卷积层插入'
            },
            
            # 跨类型插入（原本不支持的组合）
            'conv_to_linear_aggressive': {
                'condition': self._check_conv_to_linear_aggressive,
                'create_layer': self._create_conv_to_linear_bridge,
                'compatibility_score': 0.7,  # 提高跨类型评分
                'description': '激进的卷积到全连接转换'
            },
            
            'linear_to_conv_experimental': {
                'condition': self._check_linear_to_conv_experimental,
                'create_layer': self._create_linear_to_conv_bridge,
                'compatibility_score': 0.6,
                'description': '实验性的全连接到卷积转换'
            },
            
            # 救援模式专用模板
            'rescue_attention_layer': {
                'condition': self._check_rescue_attention_feasible,
                'create_layer': self._create_rescue_attention,
                'compatibility_score': 0.8,
                'description': '救援模式注意力层'
            },
            
            'rescue_residual_bypass': {
                'condition': self._check_rescue_residual_feasible,
                'create_layer': self._create_rescue_residual,
                'compatibility_score': 0.9,
                'description': '救援模式残差旁路'
            },
            
            # 通用救援层（兼容性要求极低）
            'universal_rescue_layer': {
                'condition': self._check_universal_rescue_condition,
                'create_layer': self._create_universal_rescue_layer,
                'compatibility_score': 0.5,
                'description': '通用救援层（最后手段）'
            }
        }
    
    def evaluate_network_health(self, network: nn.Module, 
                              training_metrics: Dict[str, float]) -> Dict[str, float]:
        """
        多维度网络健康评估
        
        参数:
            network: 目标网络
            training_metrics: 训练指标字典
        
        返回:
            健康评估结果字典
        """
        health_scores = {}
        
        # 1. 准确率健康度
        accuracy = training_metrics.get('accuracy', 0.0)
        health_scores['accuracy_health'] = min(accuracy / 0.8, 1.0)  # 80%为满分
        
        # 2. 损失健康度
        loss = training_metrics.get('loss', float('inf'))
        health_scores['loss_health'] = max(0.0, 1.0 - loss / 3.0)  # 损失3.0以上为0分
        
        # 3. 梯度健康度
        gradient_norm = training_metrics.get('gradient_norm', 0.0)
        health_scores['gradient_health'] = min(gradient_norm / 1.0, 1.0)  # 梯度范数1.0为满分
        
        # 4. 结构健康度（神经元存活率）
        total_neurons = 0
        alive_neurons = 0
        for module in network.modules():
            if isinstance(module, (LifeLinear, LifeConv2d)):
                if hasattr(module, 'alive_mask'):
                    total_neurons += module.alive_mask.numel()
                    alive_neurons += module.alive_mask.sum().item()
        
        structure_health = alive_neurons / max(total_neurons, 1)
        health_scores['structure_health'] = structure_health
        
        # 5. 综合健康度
        weights = {'accuracy_health': 0.4, 'loss_health': 0.3, 
                  'gradient_health': 0.2, 'structure_health': 0.1}
        
        overall_health = sum(health_scores[key] * weights[key] 
                           for key in weights.keys())
        health_scores['overall_health'] = overall_health
        
        return health_scores
    
    def should_activate_rescue_mode(self, health_scores: Dict[str, float],
                                  training_metrics: Dict[str, float]) -> bool:
        """
        判断是否应该激活救援模式
        
        参数:
            health_scores: 健康评估结果
            training_metrics: 训练指标
        
        返回:
            是否激活救援模式
        """
        # 检查各项救援触发条件
        triggers = []
        
        # 1. 准确率过低
        if training_metrics.get('accuracy', 1.0) < self.rescue_mode_thresholds['accuracy_threshold']:
            triggers.append('low_accuracy')
        
        # 2. 损失过高
        if training_metrics.get('loss', 0.0) > self.rescue_mode_thresholds['loss_threshold']:
            triggers.append('high_loss')
        
        # 3. 梯度消失
        if training_metrics.get('gradient_norm', 1.0) < self.rescue_mode_thresholds['gradient_norm_threshold']:
            triggers.append('gradient_vanishing')
        
        # 4. 综合健康度过低
        if health_scores.get('overall_health', 1.0) < 0.3:
            triggers.append('poor_overall_health')
        
        # 5. 训练停滞
        if len(self.network_state_history) >= self.rescue_mode_thresholds['stagnation_epochs']:
            recent_accuracies = [state.get('accuracy', 0) for state in 
                               self.network_state_history[-self.rescue_mode_thresholds['stagnation_epochs']:]]
            if max(recent_accuracies) - min(recent_accuracies) < 0.01:  # 变化小于1%
                triggers.append('training_stagnation')
        
        # 满足任意两个条件即激活救援模式
        should_rescue = len(triggers) >= 2
        
        if should_rescue and not self.rescue_mode_active:
            print(f"🚨 激活救援模式！触发条件: {', '.join(triggers)}")
            self.rescue_mode_active = True
        elif not should_rescue and self.rescue_mode_active:
            print(f"✅ 退出救援模式，网络健康度已恢复")
            self.rescue_mode_active = False
        
        return should_rescue
    
    def find_insertion_opportunities(self, network: nn.Module,
                                   health_scores: Dict[str, float],
                                   training_metrics: Dict[str, float]) -> List[Dict]:
        """
        寻找层级插入机会（激进策略）
        
        参数:
            network: 目标网络
            health_scores: 健康评估结果
            training_metrics: 训练指标
        
        返回:
            插入机会列表
        """
        opportunities = []
        
        # 判断是否需要激活救援模式
        rescue_mode = self.should_activate_rescue_mode(health_scores, training_metrics)
        
        # 根据模式选择不同的策略参数
        if rescue_mode:
            compatibility_threshold = 0.2  # 救援模式下进一步降低门槛
            max_insertions = self.aggressive_params['max_insertions_per_epoch']
            insertion_probability = 0.9  # 救援模式下提高插入概率
        else:
            compatibility_threshold = self.aggressive_params['compatibility_threshold']
            max_insertions = 3  # 正常模式下适度激进
            insertion_probability = self.aggressive_params['insertion_probability']
        
        # 遍历所有可能的插入位置
        layers = list(network.modules())
        for i in range(len(layers) - 1):
            if len(opportunities) >= max_insertions:
                break
                
            prev_layer = layers[i]
            next_layer = layers[i + 1]
            
            # 跳过非生命层（但在救援模式下放宽限制）
            if not rescue_mode:
                if not isinstance(prev_layer, (LifeLinear, LifeConv2d)):
                    continue
                if not isinstance(next_layer, (LifeLinear, LifeConv2d)):
                    continue
            
            # 评估所有可能的插入策略
            for strategy_name, template in self.enhanced_templates.items():
                if template['condition'](prev_layer, next_layer):
                    base_score = template['compatibility_score']
                    
                    # 根据网络健康状况调整评分
                    adjusted_score = self._adjust_score_by_health(
                        base_score, health_scores, rescue_mode
                    )
                    
                    # 根据训练指标调整评分
                    adjusted_score = self._adjust_score_by_metrics(
                        adjusted_score, training_metrics, rescue_mode
                    )
                    
                    # 检查是否满足插入条件
                    if (adjusted_score >= compatibility_threshold and 
                        torch.rand(1).item() < insertion_probability):
                        
                        opportunities.append({
                            'position': i + 1,
                            'strategy': strategy_name,
                            'template': template,
                            'score': adjusted_score,
                            'prev_layer': prev_layer,
                            'next_layer': next_layer,
                            'rescue_mode': rescue_mode
                        })
        
        # 按评分排序，优先选择高分机会
        opportunities.sort(key=lambda x: x['score'], reverse=True)
        
        return opportunities[:max_insertions]
    
    def _adjust_score_by_health(self, base_score: float, 
                               health_scores: Dict[str, float],
                               rescue_mode: bool) -> float:
        """根据网络健康状况调整评分"""
        overall_health = health_scores.get('overall_health', 0.5)
        
        if rescue_mode:
            # 救援模式下，健康度越低，插入需求越强
            health_bonus = (1.0 - overall_health) * 0.3
            return min(base_score + health_bonus, 1.0)
        else:
            # 正常模式下，适度调整
            health_adjustment = (overall_health - 0.5) * 0.1
            return max(base_score + health_adjustment, 0.1)
    
    def _adjust_score_by_metrics(self, base_score: float,
                                training_metrics: Dict[str, float],
                                rescue_mode: bool) -> float:
        """根据训练指标调整评分"""
        accuracy = training_metrics.get('accuracy', 0.5)
        loss = training_metrics.get('loss', 1.0)
        
        if rescue_mode:
            # 救援模式下，表现越差，插入需求越强
            performance_penalty = max(0.0, (0.5 - accuracy) * 0.4)
            loss_penalty = max(0.0, (loss - 1.0) * 0.1)
            return min(base_score + performance_penalty + loss_penalty, 1.0)
        else:
            # 正常模式下，根据表现适度调整
            performance_adjustment = (accuracy - 0.5) * 0.1
            return max(base_score + performance_adjustment, 0.1)
    
    # ==================== 条件检查函数 ====================
    
    def _check_linear_to_linear_relaxed(self, prev_layer: nn.Module, 
                                       next_layer: nn.Module) -> bool:
        """放宽条件的全连接层检查"""
        # 基础检查
        if isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeLinear):
            return True
        
        # 救援模式下，允许普通Linear层
        if self.rescue_mode_active:
            if isinstance(prev_layer, nn.Linear) and isinstance(next_layer, nn.Linear):
                return True
        
        return False
    
    def _check_conv_to_conv_relaxed(self, prev_layer: nn.Module, 
                                   next_layer: nn.Module) -> bool:
        """放宽条件的卷积层检查"""
        # 基础检查
        if isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeConv2d):
            return True
        
        # 救援模式下，允许普通Conv2d层
        if self.rescue_mode_active:
            if isinstance(prev_layer, nn.Conv2d) and isinstance(next_layer, nn.Conv2d):
                return True
        
        return False
    
    def _check_conv_to_linear_aggressive(self, prev_layer: nn.Module, 
                                        next_layer: nn.Module) -> bool:
        """激进的卷积到全连接检查"""
        # 检查是否为卷积到全连接的转换点
        is_conv_prev = isinstance(prev_layer, (LifeConv2d, nn.Conv2d))
        is_linear_next = isinstance(next_layer, (LifeLinear, nn.Linear))
        
        return is_conv_prev and is_linear_next
    
    def _check_linear_to_conv_experimental(self, prev_layer: nn.Module, 
                                          next_layer: nn.Module) -> bool:
        """实验性的全连接到卷积检查"""
        # 仅在救援模式下尝试这种转换
        if not self.rescue_mode_active:
            return False
        
        is_linear_prev = isinstance(prev_layer, (LifeLinear, nn.Linear))
        is_conv_next = isinstance(next_layer, (LifeConv2d, nn.Conv2d))
        
        return is_linear_prev and is_conv_next
    
    def _check_rescue_attention_feasible(self, prev_layer: nn.Module, 
                                        next_layer: nn.Module) -> bool:
        """救援模式注意力层可行性检查"""
        if not self.rescue_mode_active:
            return False
        
        # 注意力层可以插入在大多数位置
        return isinstance(prev_layer, (LifeLinear, nn.Linear, LifeConv2d, nn.Conv2d))
    
    def _check_rescue_residual_feasible(self, prev_layer: nn.Module, 
                                       next_layer: nn.Module) -> bool:
        """救援模式残差连接可行性检查"""
        if not self.rescue_mode_active:
            return False
        
        # 残差连接需要维度匹配
        if isinstance(prev_layer, (LifeLinear, nn.Linear)) and isinstance(next_layer, (LifeLinear, nn.Linear)):
            return hasattr(prev_layer, 'out_features') and hasattr(next_layer, 'in_features')
        
        return False
    
    def _check_universal_rescue_condition(self, prev_layer: nn.Module, 
                                         next_layer: nn.Module) -> bool:
        """通用救援条件（最后手段）"""
        # 仅在救援模式且其他策略都不可行时使用
        return self.rescue_mode_active
    
    # ==================== 层创建函数 ====================
    
    def _create_adaptive_linear(self, prev_layer: nn.Module, 
                               next_layer: nn.Module) -> nn.Module:
        """创建自适应全连接层"""
        in_features = getattr(prev_layer, 'out_features', 128)
        out_features = getattr(next_layer, 'in_features', 128)
        
        # 在救援模式下使用更高的初始生命值
        life_init = 3.0 if self.rescue_mode_active else 2.0
        
        return LifeLinear(
            in_features=in_features,
            out_features=out_features,
            life_init=life_init,
            name=f"AdaptiveLinear_Rescue_{self.rescue_mode_active}"
        )
    
    def _create_adaptive_conv(self, prev_layer: nn.Module, 
                             next_layer: nn.Module) -> nn.Module:
        """创建自适应卷积层"""
        in_channels = getattr(prev_layer, 'out_channels', 64)
        out_channels = getattr(next_layer, 'in_channels', 64)
        
        # 使用1x1卷积进行通道调整
        life_init = 3.0 if self.rescue_mode_active else 2.0
        
        return LifeConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,  # 1x1卷积
            life_init=life_init,
            name=f"AdaptiveConv_Rescue_{self.rescue_mode_active}"
        )
    
    def _create_conv_to_linear_bridge(self, prev_layer: nn.Module, 
                                     next_layer: nn.Module) -> nn.Module:
        """创建卷积到全连接的桥接层"""
        # 这是一个复合层，包含池化、展平和线性变换
        class ConvToLinearBridge(nn.Module):
            def __init__(self, in_channels: int, out_features: int, life_init: float = 2.0):
                super().__init__()
                self.adaptive_pool = nn.AdaptiveAvgPool2d((1, 1))
                self.flatten = nn.Flatten()
                self.linear = LifeLinear(in_channels, out_features, life_init=life_init)
                
            def forward(self, x):
                x = self.adaptive_pool(x)
                x = self.flatten(x)
                x = self.linear(x)
                return x
        
        in_channels = getattr(prev_layer, 'out_channels', 64)
        out_features = getattr(next_layer, 'in_features', 128)
        life_init = 3.0 if self.rescue_mode_active else 2.0
        
        return ConvToLinearBridge(in_channels, out_features, life_init)
    
    def _create_linear_to_conv_bridge(self, prev_layer: nn.Module, 
                                     next_layer: nn.Module) -> nn.Module:
        """创建全连接到卷积的桥接层（实验性）"""
        # 这是一个实验性的转换，仅在救援模式下使用
        class LinearToConvBridge(nn.Module):
            def __init__(self, in_features: int, out_channels: int, 
                        target_size: Tuple[int, int] = (4, 4), life_init: float = 2.0):
                super().__init__()
                self.target_size = target_size
                self.linear = LifeLinear(in_features, out_channels * target_size[0] * target_size[1], 
                                       life_init=life_init)
                self.out_channels = out_channels
                
            def forward(self, x):
                batch_size = x.size(0)
                x = self.linear(x)
                x = x.view(batch_size, self.out_channels, self.target_size[0], self.target_size[1])
                return x
        
        in_features = getattr(prev_layer, 'out_features', 128)
        out_channels = getattr(next_layer, 'in_channels', 64)
        life_init = 3.0 if self.rescue_mode_active else 2.0
        
        return LinearToConvBridge(in_features, out_channels, life_init=life_init)
    
    def _create_rescue_attention(self, prev_layer: nn.Module, 
                                next_layer: nn.Module) -> nn.Module:
        """创建救援模式注意力层"""
        # 简化的自注意力机制
        class RescueAttention(nn.Module):
            def __init__(self, features: int, life_init: float = 3.0):
                super().__init__()
                self.features = features
                self.query = LifeLinear(features, features, life_init=life_init)
                self.key = LifeLinear(features, features, life_init=life_init)
                self.value = LifeLinear(features, features, life_init=life_init)
                self.scale = features ** -0.5
                
            def forward(self, x):
                if x.dim() > 2:
                    # 处理卷积特征图
                    batch_size = x.size(0)
                    x_flat = x.view(batch_size, -1)
                    features = x_flat.size(1)
                    
                    # 简化处理：直接使用全连接
                    if not hasattr(self, 'input_proj'):
                        self.input_proj = LifeLinear(features, self.features).to(x.device)
                    
                    x_flat = self.input_proj(x_flat)
                    
                    # 注意力计算
                    q = self.query(x_flat)
                    k = self.key(x_flat)
                    v = self.value(x_flat)
                    
                    attn = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
                    out = attn @ v
                    
                    # 残差连接
                    return out + x_flat
                else:
                    # 处理全连接特征
                    q = self.query(x)
                    k = self.key(x)
                    v = self.value(x)
                    
                    attn = torch.softmax(q @ k.transpose(-2, -1) * self.scale, dim=-1)
                    out = attn @ v
                    
                    return out + x
        
        # 推断特征维度
        if hasattr(prev_layer, 'out_features'):
            features = prev_layer.out_features
        elif hasattr(prev_layer, 'out_channels'):
            features = prev_layer.out_channels
        else:
            features = 128  # 默认值
        
        return RescueAttention(features, life_init=3.0)
    
    def _create_rescue_residual(self, prev_layer: nn.Module, 
                               next_layer: nn.Module) -> nn.Module:
        """创建救援模式残差连接"""
        class RescueResidual(nn.Module):
            def __init__(self, features: int, life_init: float = 3.0):
                super().__init__()
                self.transform = nn.Sequential(
                    LifeLinear(features, features, life_init=life_init),
                    nn.ReLU(),
                    LifeLinear(features, features, life_init=life_init)
                )
                
            def forward(self, x):
                return x + self.transform(x)
        
        features = getattr(prev_layer, 'out_features', 128)
        return RescueResidual(features, life_init=3.0)
    
    def _create_universal_rescue_layer(self, prev_layer: nn.Module, 
                                      next_layer: nn.Module) -> nn.Module:
        """创建通用救援层（最后手段）"""
        # 这是一个自适应层，能够处理各种输入输出组合
        class UniversalRescueLayer(nn.Module):
            def __init__(self, life_init: float = 3.0):
                super().__init__()
                self.life_init = life_init
                self.initialized = False
                
            def forward(self, x):
                if not self.initialized:
                    self._initialize_from_input(x)
                    self.initialized = True
                
                return self.adaptive_transform(x)
            
            def _initialize_from_input(self, x):
                """根据输入动态初始化层结构"""
                if x.dim() == 2:  # 全连接输入
                    in_features = x.size(1)
                    out_features = in_features  # 保持维度不变
                    self.adaptive_transform = LifeLinear(
                        in_features, out_features, life_init=self.life_init
                    ).to(x.device)
                elif x.dim() == 4:  # 卷积输入
                    in_channels = x.size(1)
                    out_channels = in_channels  # 保持通道数不变
                    self.adaptive_transform = LifeConv2d(
                        in_channels, out_channels, kernel_size=1, life_init=self.life_init
                    ).to(x.device)
                else:
                    # 其他情况，使用恒等映射
                    self.adaptive_transform = nn.Identity()
        
        return UniversalRescueLayer(life_init=3.0)
    
    def update_network_state(self, training_metrics: Dict[str, float]):
        """更新网络状态历史"""
        self.network_state_history.append(training_metrics.copy())
        
        # 保持历史记录在合理范围内
        if len(self.network_state_history) > 50:
            self.network_state_history = self.network_state_history[-50:]
    
    def get_strategy_statistics(self) -> Dict[str, Any]:
        """获取策略使用统计"""
        return {
            'rescue_mode_active': self.rescue_mode_active,
            'network_state_history_length': len(self.network_state_history),
            'rescue_mode_thresholds': self.rescue_mode_thresholds,
            'aggressive_params': self.aggressive_params,
            'available_templates': list(self.enhanced_templates.keys())
        }

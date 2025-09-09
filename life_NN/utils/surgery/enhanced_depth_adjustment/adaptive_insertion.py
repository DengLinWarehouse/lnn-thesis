"""
自适应层级插入策略

实现智能的层级插入机制，支持多种层类型组合和插入策略。
根据插入原因和网络架构自动选择最佳的插入方案。

作者：DengLinWarehouse
"""

from typing import Dict, List, Optional, Tuple, Callable
import torch
import torch.nn as nn
import math

from life_NN.models.layers import LifeLinear, LifeConv2d


class ResidualBlock(nn.Module):
    """残差块，实现 y = f(x) + x"""
    
    def __init__(self, transform_layers: nn.Module):
        super().__init__()
        self.transform = transform_layers
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播：实现残差连接 y = f(x) + x"""
        return self.transform(x) + x


class SimpleSelfAttention(nn.Module):
    """简化的自注意力层，用于增强特征表示"""
    
    def __init__(self, feature_dim: int, num_heads: int = 4, dropout: float = 0.1):
        """
        初始化自注意力层
        
        参数:
            feature_dim: 特征维度
            num_heads: 注意力头数
            dropout: dropout概率
        """
        super().__init__()
        assert feature_dim % num_heads == 0
        
        self.feature_dim = feature_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        
        self.query = nn.Linear(feature_dim, feature_dim, bias=False)
        self.key = nn.Linear(feature_dim, feature_dim, bias=False) 
        self.value = nn.Linear(feature_dim, feature_dim, bias=False)
        self.out_proj = nn.Linear(feature_dim, feature_dim)
        
        self.dropout = nn.Dropout(dropout)
        self.scale = math.sqrt(self.head_dim)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
            x: 输入张量 [batch_size, feature_dim]
        
        返回:
            输出张量 [batch_size, feature_dim]
        """
        batch_size = x.size(0)
        
        # 计算 Q, K, V
        q = self.query(x).view(batch_size, self.num_heads, self.head_dim)
        k = self.key(x).view(batch_size, self.num_heads, self.head_dim)
        v = self.value(x).view(batch_size, self.num_heads, self.head_dim)
        
        # 计算注意力分数
        scores = torch.matmul(q, k.transpose(-2, -1)) / self.scale
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        
        # 应用注意力权重
        attn_output = torch.matmul(attn_weights, v)
        attn_output = attn_output.view(batch_size, self.feature_dim)
        
        # 输出投影
        output = self.out_proj(attn_output)
        return output + x  # 残差连接


class AdaptiveLayerInsertion:
    """自适应层级插入机制"""
    
    def __init__(self):
        """初始化自适应层级插入机制"""
        self.insertion_templates = self._build_insertion_templates()
        self.insertion_statistics = {}  # 插入统计信息
    
    def _build_insertion_templates(self) -> Dict[str, Dict]:
        """构建层级插入模板库"""
        return {
            # 全连接层间插入
            'linear_to_linear': {
                'condition': self._check_linear_to_linear,
                'create_layer': self._create_intermediate_linear,
                'compatibility_score': 1.0,
                'description': '全连接层间插入中间层'
            },
            
            # 卷积层间插入（1x1卷积）
            'conv_to_conv': {
                'condition': self._check_conv_to_conv,
                'create_layer': self._create_intermediate_conv,
                'compatibility_score': 0.8,
                'description': '卷积层间插入1x1卷积层'
            },
            
            # 跨类型插入（卷积到全连接）
            'conv_to_linear': {
                'condition': self._check_conv_to_linear,
                'create_layer': self._create_adaptive_transition,
                'compatibility_score': 0.6,
                'description': '卷积层到全连接层的自适应转换'
            },
            
            # 注意力增强层
            'attention_enhancement': {
                'condition': self._check_attention_feasible,
                'create_layer': self._create_attention_layer,
                'compatibility_score': 0.7,
                'description': '插入自注意力增强层'
            },
            
            # 残差连接层
            'residual_enhancement': {
                'condition': self._check_residual_feasible,
                'create_layer': self._create_residual_layer,
                'compatibility_score': 0.9,
                'description': '插入残差连接层'
            }
        }
    
    def find_best_insertion_strategy(
        self, 
        prev_layer: nn.Module, 
        next_layer: nn.Module,
        insertion_reasons: List[str],
        layer_health_scores: Optional[Dict[str, float]] = None
    ) -> Optional[Dict]:
        """
        找到最佳的层级插入策略
        
        参数:
            prev_layer: 前一层
            next_layer: 后一层
            insertion_reasons: 插入原因列表
            layer_health_scores: 层级健康分数
        
        返回:
            最佳插入策略字典，包含策略名称、模板和得分
        """
        compatible_strategies = []
        
        for strategy_name, template in self.insertion_templates.items():
            if template['condition'](prev_layer, next_layer):
                score = template['compatibility_score']
                
                # 根据插入原因调整分数
                score = self._adjust_score_by_reasons(score, strategy_name, insertion_reasons)
                
                # 根据层级健康状况调整分数
                if layer_health_scores:
                    score = self._adjust_score_by_health(score, strategy_name, layer_health_scores)
                
                compatible_strategies.append({
                    'name': strategy_name,
                    'template': template,
                    'score': score
                })
        
        if not compatible_strategies:
            return None
        
        # 选择得分最高的策略
        best_strategy = max(compatible_strategies, key=lambda x: x['score'])
        
        # 记录插入统计
        self._record_insertion_attempt(best_strategy['name'], insertion_reasons)
        
        return best_strategy
    
    def _adjust_score_by_reasons(self, 
                                base_score: float, 
                                strategy_name: str, 
                                reasons: List[str]) -> float:
        """根据插入原因调整策略得分"""
        adjusted_score = base_score
        
        # 梯度异常时的策略偏好
        if any('gradient_anomaly' in reason for reason in reasons):
            if strategy_name == 'attention_enhancement':
                adjusted_score += 0.3  # 注意力机制有助于梯度流
            elif strategy_name == 'residual_enhancement':
                adjusted_score += 0.2  # 残差连接有助于梯度传播
            elif strategy_name == 'linear_to_linear':
                adjusted_score += 0.1  # 简单中间层
        
        # 容量饱和时的策略偏好
        if any('capacity_saturation' in reason for reason in reasons):
            if strategy_name in ['linear_to_linear', 'conv_to_conv']:
                adjusted_score += 0.2  # 同类型扩展适合容量不足
            elif strategy_name == 'attention_enhancement':
                adjusted_score += 0.1  # 注意力机制提升表达能力
        
        # 过拟合信号时的策略偏好
        if any('overfit_signal' in reason for reason in reasons):
            if strategy_name == 'attention_enhancement':
                adjusted_score += 0.15  # 注意力机制有一定正则化效果
            elif strategy_name == 'residual_enhancement':
                adjusted_score += 0.1  # 残差连接有助于缓解过拟合
        
        return min(adjusted_score, 1.5)  # 限制最大得分
    
    def _adjust_score_by_health(self, 
                               base_score: float,
                               strategy_name: str,
                               health_scores: Dict[str, float]) -> float:
        """根据层级健康状况调整策略得分"""
        adjusted_score = base_score
        
        # 梯度健康状况影响
        gradient_health = health_scores.get('gradient_health', 0.5)
        if gradient_health < 0.3:  # 梯度健康状况差
            if strategy_name in ['attention_enhancement', 'residual_enhancement']:
                adjusted_score += 0.1
        
        # 信息流健康状况影响
        info_flow_health = health_scores.get('info_flow_health', 0.5)
        if info_flow_health < 0.3:  # 信息流效率低
            if strategy_name == 'attention_enhancement':
                adjusted_score += 0.15
        
        return adjusted_score
    
    # 条件检查函数
    def _check_linear_to_linear(self, prev_layer: nn.Module, next_layer: nn.Module) -> bool:
        """检查是否可以在两个全连接层之间插入"""
        return isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeLinear)
    
    def _check_conv_to_conv(self, prev_layer: nn.Module, next_layer: nn.Module) -> bool:
        """检查是否可以在两个卷积层之间插入"""
        return (isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeConv2d) and
                prev_layer.out_channels == next_layer.in_channels)
    
    def _check_conv_to_linear(self, prev_layer: nn.Module, next_layer: nn.Module) -> bool:
        """检查是否可以在卷积层和全连接层之间插入"""
        return isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeLinear)
    
    def _check_attention_feasible(self, prev_layer: nn.Module, next_layer: nn.Module) -> bool:
        """检查是否可以插入注意力层"""
        return (isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeLinear) and
                prev_layer.out_features >= 32 and prev_layer.out_features == next_layer.in_features)
    
    def _check_residual_feasible(self, prev_layer: nn.Module, next_layer: nn.Module) -> bool:
        """检查是否可以插入残差层"""
        # 支持全连接层间的残差连接
        if (isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeLinear) and
            prev_layer.out_features == next_layer.in_features):
            return True
        
        # 支持卷积层间的残差连接
        if (isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeConv2d) and
            prev_layer.out_channels == next_layer.in_channels):
            return True
        
        # 🆕 支持跨类型残差连接：卷积层到全连接层
        if (isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeLinear)):
            return True
        
        # 🆕 支持跨类型残差连接：全连接层到卷积层（理论上可能，但实际很少见）
        # if (isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeConv2d)):
        #     return True
            
        return False
    
    # 层创建函数
    def _create_intermediate_linear(self, 
                                   prev_layer: LifeLinear, 
                                   next_layer: LifeLinear,
                                   reasons: List[str]) -> LifeLinear:
        """创建中间全连接层"""
        input_dim = prev_layer.out_features
        output_dim = next_layer.in_features
        
        # 根据插入原因调整中间层大小
        if any('capacity_saturation' in reason for reason in reasons):
            # 容量饱和时，创建较大的中间层
            hidden_dim = max(input_dim, output_dim, 128)
        elif any('gradient_anomaly' in reason for reason in reasons):
            # 梯度异常时，创建适中的中间层
            hidden_dim = (input_dim + output_dim) // 2
        else:
            # 默认情况，创建较小的中间层
            hidden_dim = min(input_dim, output_dim)
        
        # 确保维度合理
        hidden_dim = max(hidden_dim, 32)  # 最小32维
        hidden_dim = min(hidden_dim, max(input_dim, output_dim) * 2)  # 最大不超过2倍
        
        # 创建新的LifeLinear层
        new_layer = LifeLinear(
            in_features=input_dim,
            out_features=hidden_dim,
            life_init=3.0,  # 较高的初始生命值
            death_threshold=0.5,  # 较低的死亡阈值，允许快速适应
            name=f"adaptive_linear_{input_dim}_{hidden_dim}"
        )
        
        return new_layer
    
    def _create_intermediate_conv(self, 
                                 prev_layer: LifeConv2d, 
                                 next_layer: LifeConv2d,
                                 reasons: List[str]) -> LifeConv2d:
        """创建中间卷积层（1x1卷积）"""
        in_channels = prev_layer.out_channels
        out_channels = next_layer.in_channels
        
        # 创建1x1卷积层，不改变空间维度
        new_layer = LifeConv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            life_init=3.0,
            death_threshold=0.5,
            name=f"adaptive_conv1x1_{in_channels}_{out_channels}"
        )
        
        return new_layer
    
    def _create_adaptive_transition(self, 
                                   prev_layer: LifeConv2d, 
                                   next_layer: LifeLinear,
                                   reasons: List[str]) -> nn.Module:
        """创建卷积到全连接的自适应转换层"""
        # 这里可以插入全局平均池化或自适应池化
        # 简化实现，返回自适应平均池化
        return nn.AdaptiveAvgPool2d((1, 1))
    
    def _create_attention_layer(self, 
                               prev_layer: LifeLinear, 
                               next_layer: LifeLinear,
                               reasons: List[str]) -> SimpleSelfAttention:
        """创建注意力增强层"""
        feature_dim = prev_layer.out_features
        
        # 根据特征维度确定注意力头数
        if feature_dim >= 512:
            num_heads = 8
        elif feature_dim >= 256:
            num_heads = 4
        elif feature_dim >= 64:
            num_heads = 2
        else:
            num_heads = 1
        
        return SimpleSelfAttention(
            feature_dim=feature_dim,
            num_heads=num_heads,
            dropout=0.1
        )
    
    def _create_residual_layer(self, 
                              prev_layer: nn.Module, 
                              next_layer: nn.Module,
                              reasons: List[str]) -> nn.Module:
        """创建残差连接层 - 支持全连接层、卷积层和跨类型残差连接"""
        
        # 全连接层的残差连接
        if isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeLinear):
            return self._create_linear_residual_block(prev_layer, next_layer, reasons)
        
        # 卷积层的残差连接
        elif isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeConv2d):
            return self._create_conv_residual_block(prev_layer, next_layer, reasons)
        
        # 🆕 跨类型残差连接：卷积层到全连接层
        elif isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeLinear):
            return self._create_cross_type_residual_block(prev_layer, next_layer, reasons)
        
        else:
            # 降级方案：简单的恒等映射
            return nn.Identity()
    
    def _create_linear_residual_block(self, 
                                     prev_layer: LifeLinear, 
                                     next_layer: LifeLinear,
                                     reasons: List[str]) -> nn.Module:
        """创建全连接层的残差块"""
        input_dim = prev_layer.out_features
        
        # 根据插入原因决定残差块的复杂度
        if any('gradient_anomaly' in reason for reason in reasons):
            # 梯度异常时，使用更深的残差块
            transform = nn.Sequential(
                LifeLinear(input_dim, input_dim, life_init=3.0),
                nn.ReLU(),
                LifeLinear(input_dim, input_dim, life_init=3.0)
            )
        else:
            # 标准残差块
            transform = nn.Sequential(
                LifeLinear(input_dim, input_dim, life_init=3.0),
                nn.ReLU()
            )
        
        return ResidualBlock(transform)
    
    def _create_conv_residual_block(self, 
                                   prev_layer: LifeConv2d, 
                                   next_layer: LifeConv2d,
                                   reasons: List[str]) -> nn.Module:
        """创建卷积层的残差块"""
        channels = prev_layer.out_channels
        
        # 根据插入原因决定残差块的类型
        if any('capacity_saturation' in reason for reason in reasons):
            # 容量饱和时，使用瓶颈结构
            transform = nn.Sequential(
                LifeConv2d(channels, channels // 4, 1, life_init=3.0),  # 1x1降维
                nn.BatchNorm2d(channels // 4),
                nn.ReLU(),
                LifeConv2d(channels // 4, channels // 4, 3, padding=1, life_init=3.0),  # 3x3卷积
                nn.BatchNorm2d(channels // 4),
                nn.ReLU(),
                LifeConv2d(channels // 4, channels, 1, life_init=3.0),  # 1x1升维
                nn.BatchNorm2d(channels)
            )
        else:
            # 标准卷积残差块
            transform = nn.Sequential(
                LifeConv2d(channels, channels, 3, padding=1, life_init=3.0),
                nn.BatchNorm2d(channels),
                nn.ReLU(),
                LifeConv2d(channels, channels, 3, padding=1, life_init=3.0),
                nn.BatchNorm2d(channels)
            )
        
        return ResidualBlock(transform)
    
    def _create_cross_type_residual_block(self, 
                                         prev_layer: LifeConv2d, 
                                         next_layer: LifeLinear,
                                         reasons: List[str]) -> nn.Module:
        """创建跨类型残差块：卷积层到全连接层"""
        
        class CrossTypeResidualBlock(nn.Module):
            """跨类型残差块，处理维度不匹配的残差连接"""
            
            def __init__(self, conv_channels: int, linear_features: int, reasons: List[str]):
                super().__init__()
                
                # 主路径：卷积特征提取 + 维度转换
                if any('capacity_saturation' in reason for reason in reasons):
                    # 容量饱和时，使用深度特征提取
                    self.transform = nn.Sequential(
                        LifeConv2d(conv_channels, conv_channels * 2, 3, padding=1, life_init=3.0),
                        nn.BatchNorm2d(conv_channels * 2),
                        nn.ReLU(),
                        LifeConv2d(conv_channels * 2, conv_channels, 3, padding=1, life_init=3.0),
                        nn.BatchNorm2d(conv_channels),
                        nn.AdaptiveAvgPool2d((1, 1)),
                        nn.Flatten(),
                        LifeLinear(conv_channels, linear_features, life_init=3.0)
                    )
                else:
                    # 标准跨类型残差块
                    self.transform = nn.Sequential(
                        LifeConv2d(conv_channels, conv_channels, 3, padding=1, life_init=3.0),
                        nn.BatchNorm2d(conv_channels),
                        nn.ReLU(),
                        nn.AdaptiveAvgPool2d((1, 1)),
                        nn.Flatten(),
                        LifeLinear(conv_channels, linear_features, life_init=3.0)
                    )
                
                # 残差路径：直接维度转换
                self.shortcut = nn.Sequential(
                    nn.AdaptiveAvgPool2d((1, 1)),
                    nn.Flatten(),
                    LifeLinear(conv_channels, linear_features, life_init=1.0) if conv_channels != linear_features else nn.Identity()
                )
            
            def forward(self, x: torch.Tensor) -> torch.Tensor:
                """前向传播：实现跨类型残差连接"""
                return self.transform(x) + self.shortcut(x)
        
        return CrossTypeResidualBlock(
            conv_channels=prev_layer.out_channels,
            linear_features=next_layer.in_features,
            reasons=reasons
        )
    
    def _record_insertion_attempt(self, strategy_name: str, reasons: List[str]) -> None:
        """记录插入尝试的统计信息"""
        if strategy_name not in self.insertion_statistics:
            self.insertion_statistics[strategy_name] = {
                'attempts': 0,
                'reasons': {}
            }
        
        self.insertion_statistics[strategy_name]['attempts'] += 1
        
        for reason in reasons:
            if reason not in self.insertion_statistics[strategy_name]['reasons']:
                self.insertion_statistics[strategy_name]['reasons'][reason] = 0
            self.insertion_statistics[strategy_name]['reasons'][reason] += 1
    
    def get_insertion_statistics(self) -> Dict[str, Dict]:
        """获取插入统计信息"""
        return self.insertion_statistics.copy()
    
    def reset_statistics(self) -> None:
        """重置统计信息"""
        self.insertion_statistics.clear()

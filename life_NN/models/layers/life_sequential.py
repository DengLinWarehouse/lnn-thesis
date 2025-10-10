"""
生命层序列容器实现

实现了生命神经网络的顺序容器LifeSequential，支持：
- 混合层类型管理（LifeLinear + LifeConv2d）
- 统一的生命状态管理
- 协调的结构手术操作
- 网络级统计信息收集
"""
from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

# 导入生命层类型，使用TYPE_CHECKING避免循环导入
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from .life_linear import LifeLinear
    from .life_conv import LifeConv2d


class LifeSequential(nn.Module):
    """
    生命神经网络的顺序容器
    
    这是一个轻量级的顺序容器，专门用于管理LifeLinear和LifeConv2d层的序列。
    它不仅能执行标准的前向传播，还能协调各层之间的结构变化。
    
    主要功能：
    - 顺序执行各层的前向传播
    - 统一管理所有LifeLinear和LifeConv2d层的生命周期
    - 支持动态结构重建和形状传播
    """

    def __init__(self, layers: List[nn.Module]):
        """
        初始化生命顺序容器
        
        参数:
            layers: 神经网络层的列表，可以包含LifeLinear、LifeConv2d和其他标准层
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
            # 检查是否为生命层（避免直接导入造成循环依赖）
            if hasattr(m, 'step_life') and callable(getattr(m, 'step_life')):
                results.append(m.step_life())
        return results

    @torch.no_grad()
    def compact(self) -> None:
        """
        压缩整个网络：移除所有死亡神经元/通道
        
        这个方法协调所有LifeLinear和LifeConv2d层的压缩操作，确保层间连接的一致性。
        当一层移除了神经元/通道后，下一层的输入维度也需要相应调整。
        
        执行步骤：
        1. 遍历所有层
        2. 如果前一层有神经元/通道被移除，调整当前层的输入维度
        3. 压缩当前层的输出（移除死亡神经元/通道）
        4. 记录保留的神经元/通道索引，供下一层使用
        """
        prev_alive_idx: Optional[torch.Tensor] = None
        
        for i, m in enumerate(self.layers):
            # 如果前一层有神经元/通道被移除，调整当前层的输入维度
            if prev_alive_idx is not None and hasattr(m, 'shrink_input_inplace'):
                m.shrink_input_inplace(prev_alive_idx)
                prev_alive_idx = None
            
            # 如果当前层是生命层，进行输出压缩
            if hasattr(m, 'compact_out') and callable(getattr(m, 'compact_out')):
                new_m, alive_idx = m.compact_out()
                self.layers[i] = new_m  # 替换为压缩后的层
                prev_alive_idx = alive_idx  # 记录保留的神经元/通道索引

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
        网络重生：为各层添加新神经元/通道
        
        这是LNN"重生"机制的网络级实现。当网络被过度剪枝后，
        通过添加新神经元/通道来恢复网络的表达能力。
        
        参数:
            per_layer_fraction: 每层新增神经元/通道占现有的比例
            min_new: 每层最少新增的神经元/通道数量
            max_new_total: 全网络最多新增的神经元/通道总数
            strategy: 初始化策略（"targeted"表示基于重要性的初始化）
            input_bias_gamma: 输入偏置的幂次参数
            init_scale: 新权重的缩放因子
            birth_life: 新神经元/通道的初始生命值
        
        返回:
            List[Tuple[int, int]]: 每层的(层索引, 新增数量)列表
        """
        total_added = 0  # 记录已添加的神经元/通道总数
        results: List[Tuple[int, int]] = []  # 记录每层的添加结果
        
        for i, m in enumerate(self.layers):
            if not hasattr(m, 'grow_out'):
                continue
            
            # 找到下一个生命层，如果没有则跳过（输出层不需要扩展）
            next_life_idx: Optional[int] = None
            for k in range(i + 1, len(self.layers)):
                if hasattr(self.layers[k], 'expand_input_inplace'):
                    next_life_idx = k
                    break
            if next_life_idx is None:
                continue  # 这是最后一层，不需要扩展
            
            # 计算要添加的神经元/通道数量
            if hasattr(m, 'out_channels'):  # LifeConv2d
                current_out = m.out_channels
            elif hasattr(m, 'out_features'):  # LifeLinear
                current_out = m.out_features
            else:
                continue
                
            k_new = max(int(round(per_layer_fraction * current_out)), int(min_new))
            
            # 检查全局限制
            if max_new_total is not None and total_added + k_new > max_new_total:
                k_new = max(0, max_new_total - total_added)
            
            if k_new <= 0:
                continue
                
            # 为当前层添加新神经元/通道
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
            next_life_layer = self.layers[next_life_idx]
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
            # 检查是否为生命层
            if hasattr(m, 'life') and hasattr(m, 'alive_mask'):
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
                
                # 添加层特定信息
                if hasattr(m, 'out_channels'):  # LifeConv2d
                    layer_info.update({
                        'in_channels': m.in_channels,
                        'out_channels': m.out_channels,
                        'kernel_size': getattr(m, 'kernel_size', None),
                    })
                elif hasattr(m, 'out_features'):  # LifeLinear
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

    def insert_branch(self, position: int, branch_module: nn.Module, branch_manager=None):
        """
        在指定位置插入分支模块
        参数:
            position: 插入位置（层索引）
            branch_module: 分支网络（需继承nn.Module，推荐BranchModule）
            branch_manager: 可选，分支管理器（用于注册新分支）
        """
        self.layers.insert(position, branch_module)
        if branch_manager is not None:
            branch_manager.register_branch(branch_module)

    def remove_branch(self, branch_name: str, branch_manager=None):
        """
        移除指定名称的分支模块
        参数:
            branch_name: 分支名称（BranchModule.branch_name）
            branch_manager: 可选，分支管理器（用于注销分支）
        """
        for i, m in enumerate(self.layers):
            if hasattr(m, 'branch_name') and m.branch_name == branch_name:
                self.layers.pop(i)
                if branch_manager is not None:
                    branch_manager.unregister_branch(branch_name)
                break

    def forward_with_branches(self, x: torch.Tensor, branches: list = None, branch_positions: list = None) -> torch.Tensor:
        """
        支持分支加法融合的前向传播
        参数:
            x: 输入张量
            branches: 分支模块列表（每个需实现forward）
            branch_positions: 分支插入位置列表（与branches一一对应）
        返回:
            输出张量
        """
        if branches is None or branch_positions is None or len(branches) == 0:
            return self.forward(x)
        out = x
        for idx, m in enumerate(self.layers):
            out = m(out)
            # 检查是否有分支需要在此位置融合
            for b, pos in zip(branches, branch_positions):
                if pos == idx and hasattr(b, 'is_alive') and b.is_alive():
                    branch_out = b(x)  # 分支输入可自定义（此处为主输入）
                    # 自动适配维度（如必要可扩展）
                    if branch_out.shape == out.shape:
                        out = out + branch_out
                    else:
                        # 简单适配：如通道数不同，尝试线性变换
                        if out.dim() == 2 and branch_out.dim() == 2:
                            adapt = nn.Linear(branch_out.shape[1], out.shape[1]).to(out.device)
                            out = out + adapt(branch_out)
                        elif out.dim() == 4 and branch_out.dim() == 4:
                            adapt = nn.Conv2d(branch_out.shape[1], out.shape[1], 1).to(out.device)
                            out = out + adapt(branch_out)
                        else:
                            # 维度不兼容时跳过融合
                            pass
        return out
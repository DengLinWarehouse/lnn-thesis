"""
支持分支进化的生命层序列容器

扩展LifeSequential，集成BranchManager，支持：
- 分支网络在任意层融合
- 自动维度适配
- 多分支协同进化
- 向后兼容（branch_manager=None时退化为标准LifeSequential）

作者：DengLinWarehouse
创建日期：2025-10-09
版本：3.0 - 基于生命神经网络技术文档3.0 §7.2.4-A
"""

from __future__ import annotations
from typing import List, Optional, Dict, Any
import torch
import torch.nn as nn

from .life_sequential import LifeSequential

# 导入类型检查
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from life_NN.utils.branch_manager import BranchManager


class BranchAwareLifeSequential(LifeSequential):
    """
    支持分支进化的生命神经网络顺序容器
    
    在LifeSequential的基础上增加分支融合功能：
    1. 集成BranchManager管理所有分支
    2. 在前向传播中自动融合分支输出
    3. 支持多分支在同一层融合
    4. 向后兼容：无branch_manager时等同于LifeSequential
    
    技术依据：生命神经网络技术文档3.0 §7.2.4-A 网络集成设计
    
    参数：
        layers (List[nn.Module]): 网络层列表
        branch_manager (Optional[BranchManager]): 分支管理器，默认None
    
    属性：
        layers (nn.ModuleList): 网络层
        branch_manager (Optional[BranchManager]): 分支管理器
        _branch_fusion_enabled (bool): 是否启用分支融合
    
    示例：
        >>> # 标准使用（兼容模式）
        >>> layers = [nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 10)]
        >>> model = BranchAwareLifeSequential(layers)  # 无branch_manager
        
        >>> # 启用分支进化
        >>> from life_NN import BranchManager
        >>> manager = BranchManager(max_branches=5)
        >>> model = BranchAwareLifeSequential(layers, branch_manager=manager)
        
        >>> # 注册分支
        >>> from life_NN import BranchModule, BranchConfig
        >>> branch_structure = nn.Sequential(nn.Linear(128, 128))
        >>> config = BranchConfig()
        >>> branch = BranchModule(branch_structure, connection_layer_idx=0, config=config)
        >>> manager.register_branch(branch, connection_layer_idx=0)
        
        >>> # 前向传播（自动融合分支）
        >>> x = torch.randn(32, 128)
        >>> y = model(x)  # 分支会在layer[0]后自动融合
    
    注意事项：
    1. 分支融合发生在层输出之后（'after'模式）
    2. 连接层索引从0开始
    3. 同一层可以连接多个分支，按注册顺序依次融合
    4. 死亡分支会被自动跳过
    """
    
    def __init__(self, 
                 layers: List[nn.Module],
                 branch_manager: Optional['BranchManager'] = None):
        """
        初始化支持分支进化的生命顺序容器
        
        参数：
            layers: 网络层列表
            branch_manager: 分支管理器（可选）
        """
        super().__init__(layers)
        
        # 分支管理器
        self.branch_manager = branch_manager
        self._branch_fusion_enabled = branch_manager is not None
        
        # 统计信息
        self.total_branch_fusions = 0
        self.fusion_history: List[Dict[str, Any]] = []
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播，支持分支融合
        
        处理流程：
        1. 遍历每一层
        2. 执行该层的前向传播
        3. 检查该层是否有分支连接
        4. 如果有，依次融合所有分支的输出
        
        参数：
            x (torch.Tensor): 输入张量
        
        返回：
            torch.Tensor: 输出张量，形状与无分支时相同
        
        技术细节：
        - 分支融合在层输出之后进行（'after'位置）
        - 多分支按注册顺序依次融合
        - 死亡分支自动跳过（BranchModule内部处理）
        - 梯度正常回传到分支和主干
        """
        for layer_idx, layer in enumerate(self.layers):
            # 主干层前向传播
            x = layer(x)
            
            # 分支融合（如果启用且该层有分支连接）
            if self._branch_fusion_enabled:
                x = self._fuse_branches_at_layer(x, layer_idx)
        
        return x
    
    def _fuse_branches_at_layer(self, x_main: torch.Tensor, layer_idx: int) -> torch.Tensor:
        """
        在指定层融合分支输出
        
        参数：
            x_main (torch.Tensor): 主干层输出
            layer_idx (int): 当前层索引
        
        返回：
            torch.Tensor: 融合后的特征
        
        技术实现：
        - 从branch_manager获取连接到该层的分支列表
        - 依次调用每个分支的forward()
        - BranchModule内部处理维度适配和融合
        """
        # 检查该层是否有分支连接
        if layer_idx not in self.branch_manager.connection_map:
            return x_main
        
        # 获取连接到该层的分支ID列表
        branch_ids = self.branch_manager.connection_map[layer_idx]
        
        # 依次融合每个分支
        x_fused = x_main
        active_branches_count = 0
        
        for branch_id in branch_ids:
            branch = self.branch_manager.branches.get(branch_id)
            
            if branch is None:
                # 分支已被删除（罕见情况）
                continue
            
            if not branch.is_alive:
                # 死亡分支跳过（但仍在connection_map中，等待清理）
                continue
            
            # 融合分支输出
            x_fused = branch(x_fused)
            active_branches_count += 1
        
        # 统计信息
        if active_branches_count > 0:
            self.total_branch_fusions += 1
            if self.training:
                # 记录融合历史（训练时）
                self.fusion_history.append({
                    'layer_idx': layer_idx,
                    'num_branches': active_branches_count,
                    'branch_ids': [bid for bid in branch_ids 
                                  if self.branch_manager.branches.get(bid) is not None 
                                  and self.branch_manager.branches[bid].is_alive]
                })
        
        return x_fused
    
    def enable_branch_fusion(self, enable: bool = True) -> None:
        """
        启用/禁用分支融合
        
        参数：
            enable (bool): True启用，False禁用
        
        用途：
        - 用于消融实验（对比有/无分支的性能）
        - 调试时临时禁用分支
        """
        self._branch_fusion_enabled = enable and (self.branch_manager is not None)
    
    def get_branch_statistics(self) -> Dict[str, Any]:
        """
        获取分支融合统计信息
        
        返回：
            Dict包含：
            - total_fusions: 总融合次数
            - fusion_enabled: 是否启用融合
            - num_branches: 当前分支数量
            - connection_layers: 有分支连接的层索引列表
            - recent_fusions: 最近10次融合记录
        """
        if not self._branch_fusion_enabled:
            return {
                'total_fusions': 0,
                'fusion_enabled': False,
                'num_branches': 0,
                'connection_layers': [],
                'recent_fusions': []
            }
        
        return {
            'total_fusions': self.total_branch_fusions,
            'fusion_enabled': self._branch_fusion_enabled,
            'num_branches': len(self.branch_manager.branches),
            'connection_layers': list(self.branch_manager.connection_map.keys()),
            'recent_fusions': self.fusion_history[-10:] if len(self.fusion_history) > 0 else []
        }
    
    def reset_fusion_history(self) -> None:
        """重置融合历史记录"""
        self.fusion_history.clear()
        self.total_branch_fusions = 0
    
    def __repr__(self) -> str:
        """字符串表示"""
        num_layers = len(self.layers)
        num_branches = len(self.branch_manager.branches) if self._branch_fusion_enabled else 0
        branch_status = f", branches={num_branches}" if self._branch_fusion_enabled else ""
        return f"BranchAwareLifeSequential(layers={num_layers}{branch_status})"


__all__ = ['BranchAwareLifeSequential']


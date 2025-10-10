"""
分支网络工厂(Branch Factory)

根据BranchManager的生长建议创建分支网络结构。

支持的分支类型：
- Conv残差块分支
- MLP分支  
- 混合分支（Conv + Linear）
- 注意力分支（实验性）

作者：DengLinWarehouse
创建日期：2025-10-09
版本：1.0
技术依据：§7.2.3-B 分支结构生成算法
"""

import torch
import torch.nn as nn
import sys
import os
from typing import Dict, Any, Optional, Tuple, List
import uuid

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from life_NN.models.branch_module import BranchModule, BranchConfig


class BranchFactory:
    """
    分支网络工厂
    
    根据层类型和健康信息自动创建合适的分支结构。
    
    用法示例：
        >>> factory = BranchFactory()
        >>> opportunity = {
        ...     'connection_layer_idx': 3,
        ...     'suggested_structure': {
        ...         'structure_type': 'conv_residual',
        ...         'hidden_dim_ratio': 0.5,
        ...         'depth': 2
        ...     }
        ... }
        >>> branch = factory.create_branch_from_opportunity(
        ...     opportunity, input_shape=(64, 32, 32), config=branch_config
        ... )
    """
    
    def __init__(self, structure_hints: Optional[Dict[str, Any]] = None):
        """
        初始化工厂
        
        参数：
            structure_hints: 结构提示配置（来自master_config）
        """
        self.structure_hints = structure_hints or self._get_default_hints()
    
    @staticmethod
    def _get_default_hints() -> Dict[str, Any]:
        """获取默认的结构提示"""
        return {
            'conv_residual': {
                'hidden_dim_ratio': 0.5,
                'depth': 2,
                'activation': 'relu',
            },
            'mlp_branch': {
                'hidden_dim_ratio': 0.75,
                'depth': 3,
                'activation': 'relu',
                'dropout': 0.1,
            },
            'attention_branch': {
                'num_heads': 4,
                'hidden_dim_ratio': 1.0,
                'dropout': 0.1,
            },
        }
    
    def create_branch_from_opportunity(self,
                                      opportunity: Dict[str, Any],
                                      input_shape: Tuple[int, ...],
                                      config: BranchConfig,
                                      device: str = 'cpu') -> BranchModule:
        """
        根据生长机会创建分支
        
        参数：
            opportunity: 生长机会字典（来自BranchManager.check_growth_opportunities）
                - connection_layer_idx: 连接层索引
                - suggested_structure: 建议的结构参数
                - reasons: 生长原因列表
                - urgency: 紧急度
            input_shape: 输入张量形状 (C, H, W) 或 (features,)
            config: BranchConfig配置对象
            device: 设备（cpu/cuda）
        
        返回：
            BranchModule: 创建的分支模块
        """
        connection_layer_idx = opportunity['connection_layer_idx']
        suggested_structure = opportunity['suggested_structure']
        structure_type = suggested_structure.get('structure_type', 'mlp_branch')
        
        # 根据结构类型创建网络
        if structure_type == 'conv_residual':
            structure = self._create_conv_residual_branch(
                input_shape, suggested_structure
            )
        elif structure_type == 'mlp_branch':
            structure = self._create_mlp_branch(
                input_shape, suggested_structure
            )
        elif structure_type == 'hybrid':
            structure = self._create_hybrid_branch(
                input_shape, suggested_structure
            )
        elif structure_type == 'attention_branch':
            structure = self._create_attention_branch(
                input_shape, suggested_structure
            )
        else:
            # 默认：根据输入形状自动选择
            structure = self._create_auto_branch(input_shape, suggested_structure)
        
        # 移动到指定设备
        structure = structure.to(device)
        
        # 创建BranchModule
        branch = BranchModule(
            structure=structure,
            connection_layer_idx=connection_layer_idx,
            config=config
        )
        
        return branch
    
    def _create_conv_residual_branch(self,
                                    input_shape: Tuple[int, ...],
                                    params: Dict[str, Any]) -> nn.Module:
        """
        创建卷积残差块分支
        
        结构: Conv -> BN -> ReLU -> Conv -> BN -> Add(输入)
        
        参数：
            input_shape: (C, H, W)
            params: 结构参数
        
        返回：
            nn.Module: 卷积残差块
        """
        if len(input_shape) != 3:
            raise ValueError(f"Conv分支需要3D输入 (C,H,W)，得到: {input_shape}")
        
        in_channels = input_shape[0]
        hidden_dim_ratio = params.get('hidden_dim_ratio', 0.5)
        depth = params.get('depth', 2)
        activation = params.get('activation', 'relu')
        
        hidden_channels = max(8, int(in_channels * hidden_dim_ratio))
        
        layers = []
        
        # 第一个卷积块
        layers.extend([
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            self._get_activation(activation),
        ])
        
        # 中间卷积块
        for _ in range(depth - 2):
            layers.extend([
                nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(hidden_channels),
                self._get_activation(activation),
            ])
        
        # 最后一个卷积块（输出回原始通道数）
        layers.extend([
            nn.Conv2d(hidden_channels, in_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(in_channels),
        ])
        
        # 包装为残差块
        class ResidualBlock(nn.Module):
            def __init__(self, main_path):
                super().__init__()
                self.main_path = nn.Sequential(*main_path)
            
            def forward(self, x):
                return x + self.main_path(x)  # 残差连接
        
        return ResidualBlock(layers)
    
    def _create_mlp_branch(self,
                          input_shape: Tuple[int, ...],
                          params: Dict[str, Any]) -> nn.Module:
        """
        创建MLP分支
        
        结构: Linear -> ReLU -> Dropout -> Linear -> ...
        
        参数：
            input_shape: 可以是 (features,) 或 (C, H, W)
            params: 结构参数
        
        返回：
            nn.Module: MLP分支
        """
        # 计算输入特征数
        if len(input_shape) == 1:
            in_features = input_shape[0]
        else:
            # Conv输出，需要flatten
            in_features = 1
            for dim in input_shape:
                in_features *= dim
        
        hidden_dim_ratio = params.get('hidden_dim_ratio', 0.75)
        depth = params.get('depth', 3)
        activation = params.get('activation', 'relu')
        dropout = params.get('dropout', 0.1)
        
        hidden_features = max(64, int(in_features * hidden_dim_ratio))
        
        layers = []
        
        # 如果输入是多维的，先flatten
        if len(input_shape) > 1:
            layers.append(nn.Flatten())
        
        # 第一层
        layers.extend([
            nn.Linear(in_features, hidden_features),
            self._get_activation(activation),
            nn.Dropout(dropout),
        ])
        
        # 中间层
        for _ in range(depth - 2):
            layers.extend([
                nn.Linear(hidden_features, hidden_features),
                self._get_activation(activation),
                nn.Dropout(dropout),
            ])
        
        # 输出层（回到原始特征数）
        layers.append(nn.Linear(hidden_features, in_features))
        
        # 如果输入是多维的，需要reshape回去
        if len(input_shape) > 1:
            class ReshapeMLP(nn.Module):
                def __init__(self, mlp, target_shape):
                    super().__init__()
                    self.mlp = nn.Sequential(*mlp)
                    self.target_shape = target_shape
                
                def forward(self, x):
                    batch_size = x.shape[0]
                    x = x.view(batch_size, -1)  # Flatten
                    x = self.mlp(x)
                    x = x.view(batch_size, *self.target_shape)  # Reshape
                    return x
            
            return ReshapeMLP(layers, input_shape)
        else:
            return nn.Sequential(*layers)
    
    def _create_hybrid_branch(self,
                             input_shape: Tuple[int, ...],
                             params: Dict[str, Any]) -> nn.Module:
        """
        创建混合分支（Conv + Linear）
        
        结构: Conv -> Pooling -> Flatten -> Linear
        
        参数：
            input_shape: (C, H, W)
            params: 结构参数
        
        返回：
            nn.Module: 混合分支
        """
        if len(input_shape) != 3:
            # 如果是1D输入，退化为MLP
            return self._create_mlp_branch(input_shape, params)
        
        in_channels, h, w = input_shape
        hidden_dim_ratio = params.get('hidden_dim_ratio', 0.5)
        activation = params.get('activation', 'relu')
        
        hidden_channels = max(8, int(in_channels * hidden_dim_ratio))
        
        layers = []
        
        # Conv部分
        layers.extend([
            nn.Conv2d(in_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            self._get_activation(activation),
            nn.AdaptiveAvgPool2d((4, 4)),  # 固定输出大小
        ])
        
        # 计算flatten后的特征数
        flatten_features = hidden_channels * 4 * 4
        
        # Linear部分
        layers.extend([
            nn.Flatten(),
            nn.Linear(flatten_features, in_channels * h * w),
        ])
        
        # Reshape回原始形状
        class HybridBranch(nn.Module):
            def __init__(self, conv_mlp, target_shape):
                super().__init__()
                self.conv_mlp = nn.Sequential(*conv_mlp)
                self.target_shape = target_shape
            
            def forward(self, x):
                batch_size = x.shape[0]
                x = self.conv_mlp(x)
                x = x.view(batch_size, *self.target_shape)
                return x
        
        return HybridBranch(layers, input_shape)
    
    def _create_attention_branch(self,
                                input_shape: Tuple[int, ...],
                                params: Dict[str, Any]) -> nn.Module:
        """
        创建注意力分支（实验性）
        
        使用Multi-Head Attention
        
        参数：
            input_shape: 输入形状
            params: 结构参数
        
        返回：
            nn.Module: 注意力分支
        """
        # 计算embed_dim
        if len(input_shape) == 1:
            embed_dim = input_shape[0]
        else:
            embed_dim = 1
            for dim in input_shape:
                embed_dim *= dim
        
        num_heads = params.get('num_heads', 4)
        dropout = params.get('dropout', 0.1)
        
        # 确保embed_dim可以被num_heads整除
        embed_dim = (embed_dim // num_heads) * num_heads
        
        class AttentionBranch(nn.Module):
            def __init__(self, embed_dim, num_heads, dropout, original_shape):
                super().__init__()
                self.embed_dim = embed_dim
                self.original_shape = original_shape
                self.need_reshape = len(original_shape) > 1
                
                if self.need_reshape:
                    self.flatten = nn.Flatten()
                    self.unflatten_dim = 1
                    for dim in original_shape:
                        self.unflatten_dim *= dim
                    
                    # 投影到embed_dim
                    self.input_proj = nn.Linear(self.unflatten_dim, embed_dim)
                    self.output_proj = nn.Linear(embed_dim, self.unflatten_dim)
                
                self.attention = nn.MultiheadAttention(
                    embed_dim, num_heads, dropout=dropout, batch_first=True
                )
                self.norm = nn.LayerNorm(embed_dim)
            
            def forward(self, x):
                batch_size = x.shape[0]
                
                # Reshape if needed
                if self.need_reshape:
                    x = self.flatten(x)
                    x = self.input_proj(x)
                
                # 添加序列维度
                x = x.unsqueeze(1)  # (B, 1, D)
                
                # Self-attention
                attn_out, _ = self.attention(x, x, x)
                x = self.norm(x + attn_out)  # 残差连接
                
                # 移除序列维度
                x = x.squeeze(1)
                
                # Reshape back if needed
                if self.need_reshape:
                    x = self.output_proj(x)
                    x = x.view(batch_size, *self.original_shape)
                
                return x
        
        return AttentionBranch(embed_dim, num_heads, dropout, input_shape)
    
    def _create_auto_branch(self,
                           input_shape: Tuple[int, ...],
                           params: Dict[str, Any]) -> nn.Module:
        """
        根据输入形状自动选择合适的分支类型
        
        规则：
        - 3D输入 (C, H, W): Conv残差块
        - 1D输入 (features): MLP分支
        
        参数：
            input_shape: 输入形状
            params: 结构参数
        
        返回：
            nn.Module: 自动选择的分支
        """
        if len(input_shape) == 3:
            # 3D输入，使用Conv
            return self._create_conv_residual_branch(input_shape, params)
        else:
            # 1D输入，使用MLP
            return self._create_mlp_branch(input_shape, params)
    
    @staticmethod
    def _get_activation(activation: str) -> nn.Module:
        """
        获取激活函数
        
        参数：
            activation: 激活函数名称
        
        返回：
            nn.Module: 激活函数模块
        """
        activation = activation.lower()
        
        if activation == 'relu':
            return nn.ReLU(inplace=True)
        elif activation == 'gelu':
            return nn.GELU()
        elif activation == 'silu' or activation == 'swish':
            return nn.SiLU(inplace=True)
        elif activation == 'leaky_relu':
            return nn.LeakyReLU(0.1, inplace=True)
        elif activation == 'elu':
            return nn.ELU(inplace=True)
        else:
            return nn.ReLU(inplace=True)  # 默认ReLU


# 便捷函数
def create_branch_from_config(opportunity: Dict[str, Any],
                              input_shape: Tuple[int, ...],
                              branch_config: BranchConfig,
                              structure_hints: Optional[Dict[str, Any]] = None,
                              device: str = 'cpu') -> BranchModule:
    """
    从配置创建分支的便捷函数
    
    参数：
        opportunity: 生长机会
        input_shape: 输入形状
        branch_config: 分支配置
        structure_hints: 结构提示
        device: 设备
    
    返回：
        BranchModule: 创建的分支
    """
    factory = BranchFactory(structure_hints)
    return factory.create_branch_from_opportunity(
        opportunity, input_shape, branch_config, device
    )


if __name__ == "__main__":
    # 测试代码
    print("=" * 70)
    print("分支工厂测试")
    print("=" * 70)
    
    from life_NN.utils.branch_config_parser import load_branch_config_from_master
    
    try:
        factory = BranchFactory()
        
        # 测试1: Conv残差分支
        print("\n[测试1] Conv残差分支")
        opportunity_conv = {
            'connection_layer_idx': 2,
            'suggested_structure': {
                'structure_type': 'conv_residual',
                'hidden_dim_ratio': 0.5,
                'depth': 2,
                'activation': 'relu',
            }
        }
        config = load_branch_config_from_master(branch_id="test_conv")
        branch_conv = factory.create_branch_from_opportunity(
            opportunity_conv, input_shape=(64, 32, 32), config=config
        )
        print(f"  ✓ Conv分支创建成功")
        print(f"  - 参数数量: {sum(p.numel() for p in branch_conv.parameters())}")
        
        # 测试前向传播
        x = torch.randn(2, 64, 32, 32)
        y = branch_conv(x)
        print(f"  - 输入形状: {x.shape}")
        print(f"  - 输出形状: {y.shape}")
        
        # 测试2: MLP分支
        print("\n[测试2] MLP分支")
        opportunity_mlp = {
            'connection_layer_idx': 5,
            'suggested_structure': {
                'structure_type': 'mlp_branch',
                'hidden_dim_ratio': 0.75,
                'depth': 3,
                'activation': 'relu',
                'dropout': 0.1,
            }
        }
        config2 = load_branch_config_from_master(branch_id="test_mlp")
        branch_mlp = factory.create_branch_from_opportunity(
            opportunity_mlp, input_shape=(512,), config=config2
        )
        print(f"  ✓ MLP分支创建成功")
        print(f"  - 参数数量: {sum(p.numel() for p in branch_mlp.parameters())}")
        
        # 测试前向传播
        x2 = torch.randn(2, 512)
        y2 = branch_mlp(x2)
        print(f"  - 输入形状: {x2.shape}")
        print(f"  - 输出形状: {y2.shape}")
        
        # 测试3: 自动选择
        print("\n[测试3] 自动分支选择")
        opportunity_auto = {
            'connection_layer_idx': 3,
            'suggested_structure': {
                'structure_type': 'auto',
                'hidden_dim_ratio': 0.5,
                'depth': 2,
            }
        }
        config3 = load_branch_config_from_master(branch_id="test_auto")
        branch_auto = factory.create_branch_from_opportunity(
            opportunity_auto, input_shape=(128, 16, 16), config=config3
        )
        print(f"  ✓ 自动分支创建成功（应选择Conv）")
        print(f"  - 参数数量: {sum(p.numel() for p in branch_auto.parameters())}")
        
        print("\n" + "=" * 70)
        print("✅ 所有测试通过！")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()


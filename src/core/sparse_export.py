"""
稀疏模型推理导出工具
====================

将训练时使用的 COO 稀疏格式转换为更高效的推理格式。

支持的导出格式：
1. CSR (Compressed Sparse Row) - 适合 CPU 推理
2. Dense (稀疏 -> 密集) - 适合小模型或需要密集格式的场景
3. ONNX-Sparse - 支持稀疏算子的 ONNX 导出 (实验性)
4. TorchScript - 带稀疏权重的 TorchScript 导出

创建日期: 2025-12-20
版本: v1.0
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union
import json
import os

# 导入稀疏层
from src.core.sparse_life_linear import SparseLifeLinear
from src.core.sparse_life_conv import SparseLifeConv2d


class SparseModelExporter:
    """
    稀疏模型导出器
    
    将使用 SparseLifeLinear/SparseLifeConv2d 训练的模型导出为各种推理格式。
    """
    
    def __init__(self, model: nn.Module):
        """
        Args:
            model: 包含 SparseLife* 层的模型
        """
        self.model = model
        self.sparse_layers: List[nn.Module] = []
        self.layer_names: Dict[nn.Module, str] = {}
        
        # 自动发现稀疏层
        self._discover_sparse_layers()
    
    def _discover_sparse_layers(self):
        """递归发现所有稀疏层"""
        for name, module in self.model.named_modules():
            if isinstance(module, (SparseLifeLinear, SparseLifeConv2d)):
                self.sparse_layers.append(module)
                self.layer_names[module] = name
    
    def get_model_summary(self) -> Dict:
        """获取模型摘要信息"""
        total_connections = 0
        total_max_connections = 0
        layer_info = []
        
        for layer in self.sparse_layers:
            info = {
                'name': self.layer_names[layer],
                'type': type(layer).__name__,
                'connections': layer.num_connections,
                'max_connections': layer.max_connections,
                'sparsity': layer.sparsity,
            }
            
            if isinstance(layer, SparseLifeLinear):
                info['in_features'] = layer.in_features
                info['out_features'] = layer.out_features
            elif isinstance(layer, SparseLifeConv2d):
                info['in_channels'] = layer.in_channels
                info['out_channels'] = layer.out_channels
                info['kernel_size'] = layer.kernel_size
            
            layer_info.append(info)
            total_connections += layer.num_connections
            total_max_connections += layer.max_connections
        
        return {
            'num_sparse_layers': len(self.sparse_layers),
            'total_connections': total_connections,
            'total_max_connections': total_max_connections,
            'overall_sparsity': 1 - (total_connections / max(total_max_connections, 1)),
            'layers': layer_info,
        }
    
    def export_to_csr(self, save_path: str) -> Dict:
        """
        导出为 CSR (Compressed Sparse Row) 格式
        
        CSR 格式对于行遍历（矩阵-向量乘法）更高效，适合 CPU 推理。
        
        Args:
            save_path: 保存路径（.pt 文件）
        
        Returns:
            导出统计信息
        """
        csr_data = {}
        stats = {'layers_exported': 0, 'total_nnz': 0}
        
        for layer in self.sparse_layers:
            name = self.layer_names[layer]
            
            if isinstance(layer, SparseLifeLinear):
                # 构建 COO 稀疏张量
                coo_tensor = torch.sparse_coo_tensor(
                    layer.edge_indices,
                    layer.weight_values.data,
                    size=(layer.out_features, layer.in_features)
                ).coalesce()
                
                # 转换为 CSR
                csr_tensor = coo_tensor.to_sparse_csr()
                
                csr_data[name] = {
                    'type': 'SparseLifeLinear',
                    'crow_indices': csr_tensor.crow_indices().cpu(),
                    'col_indices': csr_tensor.col_indices().cpu(),
                    'values': csr_tensor.values().cpu(),
                    'shape': (layer.out_features, layer.in_features),
                    'bias': layer.bias.data.cpu() if layer.bias is not None else None,
                }
                
            elif isinstance(layer, SparseLifeConv2d):
                # Conv2d 使用 4D 索引，需要特殊处理
                # 展平为 2D 后再转 CSR
                out_c, in_c, kh, kw = layer.out_channels, layer.in_channels, layer.kernel_size[0], layer.kernel_size[1]
                flat_out = out_c
                flat_in = in_c * kh * kw
                
                # 重新计算展平后的索引
                indices = layer.connection_indices
                flat_row = indices[0]  # out_channel
                flat_col = indices[1] * (kh * kw) + indices[2] * kw + indices[3]
                
                coo_tensor = torch.sparse_coo_tensor(
                    torch.stack([flat_row, flat_col]),
                    layer.connection_weights.data,
                    size=(flat_out, flat_in)
                ).coalesce()
                
                csr_tensor = coo_tensor.to_sparse_csr()
                
                csr_data[name] = {
                    'type': 'SparseLifeConv2d',
                    'crow_indices': csr_tensor.crow_indices().cpu(),
                    'col_indices': csr_tensor.col_indices().cpu(),
                    'values': csr_tensor.values().cpu(),
                    'shape': (flat_out, flat_in),
                    'original_shape': (out_c, in_c, kh, kw),
                    'stride': layer.stride,
                    'padding': layer.padding,
                    'bias': layer.bias.data.cpu() if layer.bias is not None else None,
                }
            
            stats['layers_exported'] += 1
            stats['total_nnz'] += layer.num_connections
        
        # 保存
        torch.save({
            'format': 'CSR',
            'version': '1.0',
            'layers': csr_data,
            'model_summary': self.get_model_summary(),
        }, save_path)
        
        stats['save_path'] = save_path
        print(f"[SparseExporter] CSR 导出完成: {save_path}")
        print(f"  - 导出层数: {stats['layers_exported']}")
        print(f"  - 总非零元素: {stats['total_nnz']}")
        
        return stats
    
    def export_to_dense(self, save_path: str) -> Dict:
        """
        导出为密集格式（将稀疏权重转换为标准 PyTorch 模型）
        
        适合小模型或需要标准格式的部署场景。
        
        Args:
            save_path: 保存路径（.pt 文件）
        
        Returns:
            导出统计信息
        """
        # 创建模型状态字典
        state_dict = {}
        stats = {'layers_exported': 0, 'memory_reduction': 0}
        
        for name, module in self.model.named_modules():
            if isinstance(module, SparseLifeLinear):
                # 重建密集权重
                dense_weight = torch.zeros(module.out_features, module.in_features)
                indices = module.edge_indices
                dense_weight[indices[0], indices[1]] = module.weight_values.data
                
                state_dict[f'{name}.weight'] = dense_weight.cpu()
                if module.bias is not None:
                    state_dict[f'{name}.bias'] = module.bias.data.cpu()
                
                # 计算内存节省
                sparse_size = module.num_connections * 20  # COO: 4+8+8 bytes
                dense_size = module.out_features * module.in_features * 4
                stats['memory_reduction'] += dense_size - sparse_size
                stats['layers_exported'] += 1
                
            elif isinstance(module, SparseLifeConv2d):
                # 重建密集权重
                out_c, in_c = module.out_channels, module.in_channels
                kh, kw = module.kernel_size
                dense_weight = torch.zeros(out_c, in_c, kh, kw)
                
                indices = module.connection_indices
                dense_weight[indices[0], indices[1], indices[2], indices[3]] = module.connection_weights.data
                
                state_dict[f'{name}.weight'] = dense_weight.cpu()
                if module.bias is not None:
                    state_dict[f'{name}.bias'] = module.bias.data.cpu()
                
                stats['layers_exported'] += 1
                
            elif hasattr(module, 'weight') and not isinstance(module, (SparseLifeLinear, SparseLifeConv2d)):
                # 标准层直接保存
                if module.weight is not None:
                    state_dict[f'{name}.weight'] = module.weight.data.cpu()
                if hasattr(module, 'bias') and module.bias is not None:
                    state_dict[f'{name}.bias'] = module.bias.data.cpu()
        
        # 保存
        torch.save({
            'format': 'Dense',
            'version': '1.0',
            'state_dict': state_dict,
            'model_summary': self.get_model_summary(),
        }, save_path)
        
        stats['save_path'] = save_path
        print(f"[SparseExporter] Dense 导出完成: {save_path}")
        
        return stats
    
    def export_metadata(self, save_path: str) -> Dict:
        """
        导出模型元数据（用于重建模型结构）
        
        Args:
            save_path: 保存路径（.json 文件）
        
        Returns:
            元数据字典
        """
        metadata = {
            'format': 'LNN-Sparse-Metadata',
            'version': '1.0',
            'summary': self.get_model_summary(),
            'layer_configs': [],
        }
        
        for layer in self.sparse_layers:
            name = self.layer_names[layer]
            
            if isinstance(layer, SparseLifeLinear):
                config = {
                    'name': name,
                    'type': 'SparseLifeLinear',
                    'in_features': layer.in_features,
                    'out_features': layer.out_features,
                    'has_bias': layer.bias is not None,
                    'num_connections': layer.num_connections,
                    'sparsity': layer.sparsity,
                }
            elif isinstance(layer, SparseLifeConv2d):
                config = {
                    'name': name,
                    'type': 'SparseLifeConv2d',
                    'in_channels': layer.in_channels,
                    'out_channels': layer.out_channels,
                    'kernel_size': layer.kernel_size,
                    'stride': layer.stride,
                    'padding': layer.padding,
                    'has_bias': layer.bias is not None,
                    'num_connections': layer.num_connections,
                    'sparsity': layer.sparsity,
                }
            else:
                continue
            
            metadata['layer_configs'].append(config)
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print(f"[SparseExporter] 元数据导出完成: {save_path}")
        return metadata


class CSRSparseLinear(nn.Module):
    """
    CSR 格式稀疏线性层 - 用于推理
    
    使用 CSR 格式存储权重，比 COO 格式更适合推理。
    """
    
    def __init__(
        self, 
        crow_indices: torch.Tensor,
        col_indices: torch.Tensor,
        values: torch.Tensor,
        shape: Tuple[int, int],
        bias: Optional[torch.Tensor] = None
    ):
        super().__init__()
        
        self.out_features, self.in_features = shape
        
        # 注册为 buffer（非训练参数）
        self.register_buffer('crow_indices', crow_indices)
        self.register_buffer('col_indices', col_indices)
        self.register_buffer('values', values)
        
        if bias is not None:
            self.register_buffer('bias', bias)
        else:
            self.bias = None
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播（CSR 稀疏矩阵乘法）"""
        # 重建 CSR 张量
        csr_weight = torch.sparse_csr_tensor(
            self.crow_indices,
            self.col_indices,
            self.values,
            size=(self.out_features, self.in_features),
            device=x.device
        )
        
        # CSR 稀疏矩阵乘法
        batch_shape = x.shape[:-1]
        x_2d = x.view(-1, self.in_features)
        output = torch.sparse.mm(csr_weight, x_2d.T).T
        
        if self.bias is not None:
            output = output + self.bias
        
        return output.view(*batch_shape, self.out_features)
    
    @property
    def num_connections(self) -> int:
        return self.values.numel()
    
    @property
    def sparsity(self) -> float:
        return 1.0 - (self.num_connections / (self.out_features * self.in_features))


def load_csr_model(csr_path: str) -> Dict[str, CSRSparseLinear]:
    """
    加载 CSR 格式导出的模型
    
    Args:
        csr_path: CSR 导出文件路径
    
    Returns:
        层名到 CSRSparseLinear 的映射
    """
    data = torch.load(csr_path, map_location='cpu')
    
    if data['format'] != 'CSR':
        raise ValueError(f"Expected CSR format, got {data['format']}")
    
    layers = {}
    for name, layer_data in data['layers'].items():
        if layer_data['type'] == 'SparseLifeLinear':
            layers[name] = CSRSparseLinear(
                crow_indices=layer_data['crow_indices'],
                col_indices=layer_data['col_indices'],
                values=layer_data['values'],
                shape=layer_data['shape'],
                bias=layer_data['bias'],
            )
        else:
            print(f"[Warning] Unsupported layer type for loading: {layer_data['type']}")
    
    return layers


# ============================================================
# 便捷函数
# ============================================================

def export_sparse_model(
    model: nn.Module, 
    output_dir: str, 
    formats: List[str] = ['csr', 'dense', 'metadata']
) -> Dict:
    """
    便捷函数：一次性导出多种格式
    
    Args:
        model: 包含稀疏层的模型
        output_dir: 输出目录
        formats: 导出格式列表 ('csr', 'dense', 'metadata')
    
    Returns:
        各格式的导出统计
    """
    os.makedirs(output_dir, exist_ok=True)
    
    exporter = SparseModelExporter(model)
    results = {}
    
    if 'csr' in formats:
        results['csr'] = exporter.export_to_csr(
            os.path.join(output_dir, 'model_csr.pt')
        )
    
    if 'dense' in formats:
        results['dense'] = exporter.export_to_dense(
            os.path.join(output_dir, 'model_dense.pt')
        )
    
    if 'metadata' in formats:
        results['metadata'] = exporter.export_metadata(
            os.path.join(output_dir, 'model_metadata.json')
        )
    
    return results


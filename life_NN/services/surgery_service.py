"""
统一手术服务

这个服务解决了surgery模块复杂依赖的问题，将原来分散在多个文件中的
手术功能统一管理，通过依赖注入实现松耦合设计。

主要功能：
1. 神经元级手术操作（剪枝、再生）
2. 层级手术操作（插入、删除层）
3. 网络健康分析
4. 手术建议生成
5. 协调器统一管理

作者: DengLinWarehouse
版本: 1.0
日期: 2025年9月22日
"""

from typing import Dict, Any, List, Optional, Tuple
import torch
import torch.nn as nn
import copy

# 导入核心接口和基础类
from ..core.interfaces.surgery_interface import (
    ISurgeryService, INeuronSurgery, ILayerSurgery, ICoordinator
)
from ..core.base_classes.base_service import BaseService
from ..core.base_classes.base_coordinator import BaseCoordinator
from ..core.base_classes.coordination_context import (
    CoordinationContext, CoordinationType, CoordinationPriority
)


class NeuronSurgeryImpl(INeuronSurgery):
    """
    神经元手术实现类
    
    这个类负责具体的神经元级手术操作，包括：
    - 剪枝死亡的神经元
    - 添加新的神经元
    - 权重迁移和初始化
    """
    
    def __init__(self):
        """初始化神经元手术实现"""
        self.surgery_count = 0  # 记录手术次数
        print("🔬 神经元手术实现初始化完成")
    
    def prune_neurons(self, layer: nn.Module, indices: List[int]) -> nn.Module:
        """
        剪枝指定的神经元
        
        参数说明：
            layer (nn.Module): 要操作的神经网络层
            indices (List[int]): 要剪枝的神经元索引列表
            
        返回值：
            nn.Module: 剪枝后的新层
            
        工作原理：
            1. 检查层的类型（Linear或Conv2d）
            2. 创建新的层，排除要剪枝的神经元
            3. 复制保留神经元的权重
            4. 返回新的层
        """
        if not indices:
            print("⚠️ 没有指定要剪枝的神经元，返回原层")
            return layer
        
        print(f"✂️ 开始剪枝神经元，数量: {len(indices)}")
        
        try:
            if isinstance(layer, nn.Linear):
                return self._prune_linear_neurons(layer, indices)
            elif isinstance(layer, nn.Conv2d):
                return self._prune_conv_neurons(layer, indices)
            else:
                print(f"⚠️ 不支持的层类型: {type(layer)}")
                return layer
                
        except Exception as e:
            print(f"❌ 神经元剪枝失败: {e}")
            return layer
    
    def add_neurons(self, layer: nn.Module, count: int) -> nn.Module:
        """
        添加新的神经元
        
        参数说明：
            layer (nn.Module): 要操作的神经网络层
            count (int): 要添加的神经元数量
            
        返回值：
            nn.Module: 添加神经元后的新层
        """
        if count <= 0:
            print("⚠️ 添加神经元数量必须大于0")
            return layer
        
        print(f"➕ 开始添加神经元，数量: {count}")
        
        try:
            if isinstance(layer, nn.Linear):
                return self._add_linear_neurons(layer, count)
            elif isinstance(layer, nn.Conv2d):
                return self._add_conv_neurons(layer, count)
            else:
                print(f"⚠️ 不支持的层类型: {type(layer)}")
                return layer
                
        except Exception as e:
            print(f"❌ 添加神经元失败: {e}")
            return layer
    
    def _prune_linear_neurons(self, layer: nn.Linear, indices: List[int]) -> nn.Linear:
        """剪枝线性层的神经元"""
        # 获取原始参数
        in_features = layer.in_features
        out_features = layer.out_features
        has_bias = layer.bias is not None
        
        # 计算保留的神经元索引
        all_indices = set(range(out_features))
        prune_indices = set(indices)
        keep_indices = sorted(list(all_indices - prune_indices))
        
        if not keep_indices:
            print("⚠️ 不能剪枝所有神经元，至少保留一个")
            keep_indices = [0]
        
        # 创建新的线性层
        new_out_features = len(keep_indices)
        new_layer = nn.Linear(in_features, new_out_features, bias=has_bias)
        
        # 复制权重
        with torch.no_grad():
            new_layer.weight.data = layer.weight.data[keep_indices, :]
            if has_bias:
                new_layer.bias.data = layer.bias.data[keep_indices]
        
        print(f"✅ 线性层剪枝完成: {out_features} -> {new_out_features}")
        return new_layer
    
    def _prune_conv_neurons(self, layer: nn.Conv2d, indices: List[int]) -> nn.Conv2d:
        """剪枝卷积层的通道"""
        # 获取原始参数
        in_channels = layer.in_channels
        out_channels = layer.out_channels
        kernel_size = layer.kernel_size
        stride = layer.stride
        padding = layer.padding
        has_bias = layer.bias is not None
        
        # 计算保留的通道索引
        all_indices = set(range(out_channels))
        prune_indices = set(indices)
        keep_indices = sorted(list(all_indices - prune_indices))
        
        if not keep_indices:
            print("⚠️ 不能剪枝所有通道，至少保留一个")
            keep_indices = [0]
        
        # 创建新的卷积层
        new_out_channels = len(keep_indices)
        new_layer = nn.Conv2d(
            in_channels, new_out_channels, kernel_size,
            stride=stride, padding=padding, bias=has_bias
        )
        
        # 复制权重
        with torch.no_grad():
            new_layer.weight.data = layer.weight.data[keep_indices, :, :, :]
            if has_bias:
                new_layer.bias.data = layer.bias.data[keep_indices]
        
        print(f"✅ 卷积层剪枝完成: {out_channels} -> {new_out_channels}")
        return new_layer
    
    def _add_linear_neurons(self, layer: nn.Linear, count: int) -> nn.Linear:
        """为线性层添加神经元"""
        # 获取原始参数
        in_features = layer.in_features
        out_features = layer.out_features
        has_bias = layer.bias is not None
        
        # 创建新的线性层
        new_out_features = out_features + count
        new_layer = nn.Linear(in_features, new_out_features, bias=has_bias)
        
        # 复制原有权重
        with torch.no_grad():
            new_layer.weight.data[:out_features, :] = layer.weight.data
            if has_bias:
                new_layer.bias.data[:out_features] = layer.bias.data
            
            # 初始化新神经元的权重（使用Xavier初始化）
            nn.init.xavier_uniform_(new_layer.weight.data[out_features:, :])
            if has_bias:
                nn.init.zeros_(new_layer.bias.data[out_features:])
        
        print(f"✅ 线性层添加神经元完成: {out_features} -> {new_out_features}")
        return new_layer
    
    def _add_conv_neurons(self, layer: nn.Conv2d, count: int) -> nn.Conv2d:
        """为卷积层添加通道"""
        # 获取原始参数
        in_channels = layer.in_channels
        out_channels = layer.out_channels
        kernel_size = layer.kernel_size
        stride = layer.stride
        padding = layer.padding
        has_bias = layer.bias is not None
        
        # 创建新的卷积层
        new_out_channels = out_channels + count
        new_layer = nn.Conv2d(
            in_channels, new_out_channels, kernel_size,
            stride=stride, padding=padding, bias=has_bias
        )
        
        # 复制原有权重
        with torch.no_grad():
            new_layer.weight.data[:out_channels, :, :, :] = layer.weight.data
            if has_bias:
                new_layer.bias.data[:out_channels] = layer.bias.data
            
            # 初始化新通道的权重
            nn.init.kaiming_uniform_(new_layer.weight.data[out_channels:, :, :, :])
            if has_bias:
                nn.init.zeros_(new_layer.bias.data[out_channels:])
        
        print(f"✅ 卷积层添加通道完成: {out_channels} -> {new_out_channels}")
        return new_layer


class LayerSurgeryImpl(ILayerSurgery):
    """
    层级手术实现类
    
    这个类负责网络层级的手术操作，包括：
    - 插入新的层
    - 删除现有的层
    - 重构网络连接
    """
    
    def __init__(self):
        """初始化层级手术实现"""
        print("🏗️ 层级手术实现初始化完成")
    
    def insert_layer(self, model: nn.Module, position: int, layer: nn.Module) -> nn.Module:
        """
        在指定位置插入新层
        
        参数说明：
            model (nn.Module): 原始模型
            position (int): 插入位置
            layer (nn.Module): 要插入的层
            
        返回值：
            nn.Module: 插入层后的新模型
        """
        print(f"🔧 在位置 {position} 插入新层: {type(layer).__name__}")
        
        try:
            # 这里实现层插入的具体逻辑
            # 由于模型结构复杂，这里提供一个简化的实现框架
            
            # 获取模型的层列表
            layers = list(model.children())
            
            # 在指定位置插入新层
            layers.insert(position, layer)
            
            # 重新构建模型
            new_model = nn.Sequential(*layers)
            
            print(f"✅ 层插入完成，新模型层数: {len(layers)}")
            return new_model
            
        except Exception as e:
            print(f"❌ 层插入失败: {e}")
            return model
    
    def remove_layer(self, model: nn.Module, position: int) -> nn.Module:
        """
        删除指定位置的层
        
        参数说明：
            model (nn.Module): 原始模型
            position (int): 要删除的层位置
            
        返回值：
            nn.Module: 删除层后的新模型
        """
        print(f"🗑️ 删除位置 {position} 的层")
        
        try:
            # 获取模型的层列表
            layers = list(model.children())
            
            if 0 <= position < len(layers):
                # 删除指定位置的层
                removed_layer = layers.pop(position)
                print(f"🗑️ 已删除层: {type(removed_layer).__name__}")
                
                # 重新构建模型
                new_model = nn.Sequential(*layers)
                
                print(f"✅ 层删除完成，新模型层数: {len(layers)}")
                return new_model
            else:
                print(f"⚠️ 无效的层位置: {position}")
                return model
                
        except Exception as e:
            print(f"❌ 层删除失败: {e}")
            return model


class MasterCoordinator(BaseCoordinator):
    """
    主协调器
    
    这个类统一管理所有子协调器，解决协调器功能重叠的问题。
    通过注册机制管理不同类型的协调器。
    """
    
    def __init__(self):
        """初始化主协调器"""
        super().__init__("Master")
        
        # 子协调器注册表
        self.sub_coordinators: Dict[str, ICoordinator] = {}
        
        print("👑 主协调器初始化完成")
    
    def register_coordinator(self, name: str, coordinator: ICoordinator) -> None:
        """
        注册子协调器
        
        参数说明：
            name (str): 协调器名称
            coordinator (ICoordinator): 协调器实例
        """
        self.sub_coordinators[name] = coordinator
        print(f"📝 注册子协调器: {name}")
    
    def _can_handle_context(self, context: CoordinationContext) -> bool:
        """
        判断是否能处理指定上下文
        
        主协调器总是可以处理，会委托给合适的子协调器
        """
        return True
    
    def _do_coordinate(self, context: CoordinationContext) -> Dict[str, Any]:
        """
        执行协调操作
        
        参数说明：
            context (CoordinationContext): 协调上下文
            
        返回值：
            Dict[str, Any]: 协调结果
        """
        results = []
        handled_count = 0
        
        # 遍历所有子协调器，找到能处理当前上下文的协调器
        for name, coordinator in self.sub_coordinators.items():
            try:
                if coordinator.can_handle(context):
                    print(f"🎯 委托给子协调器: {name}")
                    result = coordinator.coordinate(context)
                    results.append({
                        'coordinator': name,
                        'result': result
                    })
                    handled_count += 1
                    
                    # 如果上下文标记为紧急停止，立即退出
                    if context.emergency_stop:
                        print("🚨 检测到紧急停止信号，终止协调")
                        break
                        
            except Exception as e:
                error_msg = f"子协调器 {name} 执行失败: {e}"
                print(f"❌ {error_msg}")
                results.append({
                    'coordinator': name,
                    'result': {'success': False, 'message': error_msg}
                })
        
        # 生成总体结果
        success_count = sum(1 for r in results if r['result'].get('success', False))
        
        return self._create_success_result(
            f"主协调完成，处理了 {handled_count} 个协调器，{success_count} 个成功",
            {
                'handled_coordinators': handled_count,
                'successful_coordinators': success_count,
                'results': results
            }
        )


class UnifiedSurgeryService(BaseService, ISurgeryService):
    """
    统一手术服务
    
    这个服务统一管理所有的神经网络手术操作，解决了原来surgery模块
    复杂依赖的问题。通过组合模式整合不同类型的手术操作。
    """
    
    def __init__(self, config_service=None):
        """初始化统一手术服务"""
        super().__init__(service_name="UnifiedSurgery")
        self.config_service = config_service
        
        # 初始化手术实现组件
        self.neuron_surgery = NeuronSurgeryImpl()
        self.layer_surgery = LayerSurgeryImpl()
        self.master_coordinator = MasterCoordinator()
        
        # 手术统计
        self.surgery_stats = {
            'total_surgeries': 0,
            'successful_surgeries': 0,
            'failed_surgeries': 0
        }
        
        print("🏥 统一手术服务初始化完成")
    
    def perform_neuron_surgery(self, model: nn.Module, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行神经元手术操作
        
        参数说明：
            model (nn.Module): 要操作的神经网络模型
            config (Dict[str, Any]): 手术配置
            
        返回值：
            Dict[str, Any]: 手术结果统计
        """
        self.log_operation("perform_neuron_surgery", config)
        self.surgery_stats['total_surgeries'] += 1
        
        try:
            results = {}
            modified_layers = 0
            
            # 遍历模型的所有层
            for name, layer in model.named_modules():
                if isinstance(layer, (nn.Linear, nn.Conv2d)):
                    # 检查是否需要对这一层进行手术
                    if self._should_perform_surgery(layer, config):
                        print(f"🔬 对层 {name} 执行神经元手术")
                        
                        # 执行剪枝操作
                        if 'prune_indices' in config:
                            layer = self.neuron_surgery.prune_neurons(
                                layer, config['prune_indices']
                            )
                            modified_layers += 1
                        
                        # 执行添加操作
                        if 'add_count' in config and config['add_count'] > 0:
                            layer = self.neuron_surgery.add_neurons(
                                layer, config['add_count']
                            )
                            modified_layers += 1
            
            results = {
                'success': True,
                'message': f'神经元手术完成，修改了 {modified_layers} 个层',
                'modified_layers': modified_layers,
                'total_layers_checked': len(list(model.modules()))
            }
            
            self.surgery_stats['successful_surgeries'] += 1
            return results
            
        except Exception as e:
            self.surgery_stats['failed_surgeries'] += 1
            self.handle_error(e, "神经元手术")
            return {
                'success': False,
                'message': f'神经元手术失败: {str(e)}',
                'error': str(e)
            }
    
    def perform_layer_surgery(self, model: nn.Module, config: Dict[str, Any]) -> Dict[str, Any]:
        """
        执行层级手术操作
        
        参数说明：
            model (nn.Module): 要操作的神经网络模型
            config (Dict[str, Any]): 手术配置
            
        返回值：
            Dict[str, Any]: 手术结果统计
        """
        self.log_operation("perform_layer_surgery", config)
        self.surgery_stats['total_surgeries'] += 1
        
        try:
            operation = config.get('operation', 'none')
            
            if operation == 'insert':
                # 插入新层
                position = config.get('position', 0)
                layer_config = config.get('layer_config', {})
                new_layer = self._create_layer_from_config(layer_config)
                
                modified_model = self.layer_surgery.insert_layer(model, position, new_layer)
                
            elif operation == 'remove':
                # 删除层
                position = config.get('position', 0)
                modified_model = self.layer_surgery.remove_layer(model, position)
                
            else:
                raise ValueError(f"不支持的层级手术操作: {operation}")
            
            results = {
                'success': True,
                'message': f'层级手术完成，操作: {operation}',
                'operation': operation,
                'model_modified': True
            }
            
            self.surgery_stats['successful_surgeries'] += 1
            return results
            
        except Exception as e:
            self.surgery_stats['failed_surgeries'] += 1
            self.handle_error(e, "层级手术")
            return {
                'success': False,
                'message': f'层级手术失败: {str(e)}',
                'error': str(e)
            }
    
    def analyze_network_health(self, model: nn.Module) -> Dict[str, Any]:
        """
        分析网络健康状况
        
        参数说明：
            model (nn.Module): 要分析的神经网络模型
            
        返回值：
            Dict[str, Any]: 网络健康报告
        """
        self.log_operation("analyze_network_health")
        
        try:
            health_report = {
                'total_parameters': sum(p.numel() for p in model.parameters()),
                'trainable_parameters': sum(p.numel() for p in model.parameters() if p.requires_grad),
                'total_layers': len(list(model.modules())),
                'layer_types': {},
                'parameter_distribution': {},
                'health_score': 0.0,
                'recommendations': []
            }
            
            # 分析层类型分布
            for module in model.modules():
                layer_type = type(module).__name__
                health_report['layer_types'][layer_type] = health_report['layer_types'].get(layer_type, 0) + 1
            
            # 分析参数分布
            for name, param in model.named_parameters():
                if param.requires_grad:
                    health_report['parameter_distribution'][name] = {
                        'shape': list(param.shape),
                        'numel': param.numel(),
                        'mean': float(param.data.mean()),
                        'std': float(param.data.std()),
                        'min': float(param.data.min()),
                        'max': float(param.data.max())
                    }
            
            # 计算健康评分（简化版本）
            health_score = min(100.0, max(0.0, 
                80.0 - (health_report['total_parameters'] / 1000000) * 5  # 参数越多分数越低
            ))
            health_report['health_score'] = health_score
            
            # 生成建议
            if health_score < 60:
                health_report['recommendations'].append("模型参数过多，建议进行剪枝")
            if health_score > 90:
                health_report['recommendations'].append("模型健康状况良好")
            
            return health_report
            
        except Exception as e:
            self.handle_error(e, "网络健康分析")
            return {'error': str(e)}
    
    def get_surgery_recommendations(self, model: nn.Module, metrics: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        获取手术建议
        
        参数说明：
            model (nn.Module): 神经网络模型
            metrics (Dict[str, Any]): 性能指标
            
        返回值：
            List[Dict[str, Any]]: 手术建议列表
        """
        self.log_operation("get_surgery_recommendations", metrics)
        
        try:
            recommendations = []
            
            # 基于性能指标生成建议
            accuracy = metrics.get('accuracy', 0.0)
            loss = metrics.get('loss', float('inf'))
            
            if accuracy < 0.5:
                recommendations.append({
                    'type': 'neuron_surgery',
                    'operation': 'add_neurons',
                    'reason': '准确率较低，建议增加神经元',
                    'priority': 'high',
                    'config': {'add_count': 10}
                })
            
            if loss > 2.0:
                recommendations.append({
                    'type': 'layer_surgery',
                    'operation': 'insert',
                    'reason': '损失较高，建议增加网络深度',
                    'priority': 'medium',
                    'config': {'position': -1, 'layer_type': 'linear'}
                })
            
            # 基于网络健康状况生成建议
            health_report = self.analyze_network_health(model)
            if health_report.get('health_score', 100) < 60:
                recommendations.append({
                    'type': 'neuron_surgery',
                    'operation': 'prune_neurons',
                    'reason': '网络参数过多，建议剪枝',
                    'priority': 'medium',
                    'config': {'prune_ratio': 0.1}
                })
            
            return recommendations
            
        except Exception as e:
            self.handle_error(e, "生成手术建议")
            return []
    
    def _should_perform_surgery(self, layer: nn.Module, config: Dict[str, Any]) -> bool:
        """
        判断是否应该对指定层执行手术
        
        参数说明：
            layer (nn.Module): 网络层
            config (Dict[str, Any]): 手术配置
            
        返回值：
            bool: 是否应该执行手术
        """
        # 简化的判断逻辑，实际应用中可以更复杂
        layer_types = config.get('target_layer_types', ['Linear', 'Conv2d'])
        return type(layer).__name__ in layer_types
    
    def _create_layer_from_config(self, layer_config: Dict[str, Any]) -> nn.Module:
        """
        根据配置创建新的网络层
        
        参数说明：
            layer_config (Dict[str, Any]): 层配置
            
        返回值：
            nn.Module: 创建的网络层
        """
        layer_type = layer_config.get('type', 'Linear')
        
        if layer_type == 'Linear':
            in_features = layer_config.get('in_features', 128)
            out_features = layer_config.get('out_features', 64)
            return nn.Linear(in_features, out_features)
        
        elif layer_type == 'Conv2d':
            in_channels = layer_config.get('in_channels', 64)
            out_channels = layer_config.get('out_channels', 128)
            kernel_size = layer_config.get('kernel_size', 3)
            return nn.Conv2d(in_channels, out_channels, kernel_size)
        
        else:
            # 默认返回线性层
            return nn.Linear(128, 64)
    
    def get_surgery_stats(self) -> Dict[str, Any]:
        """
        获取手术统计信息
        
        返回值：
            Dict[str, Any]: 手术统计
        """
        total = self.surgery_stats['total_surgeries']
        success_rate = (self.surgery_stats['successful_surgeries'] / total * 100) if total > 0 else 0
        
        return {
            **self.surgery_stats,
            'success_rate': round(success_rate, 2)
        }

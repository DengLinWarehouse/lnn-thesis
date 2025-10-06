# life_NN/services/model_service.py
"""
统一模型服务实现

整合所有模型构建和管理功能，提供统一的模型接口，支持：
1. 多种模型架构的构建（CNN、LSTM、MLP等）
2. 生命神经网络层的集成
3. 模型配置的验证和优化
4. 模型状态的保存和恢复
5. 模型性能分析和优化建议

作者: DengLinWarehouse
版本: 1.0 - 架构重构版
日期: 2025年9月22日
"""

from typing import Dict, Any, Optional, List, Type, Union
import logging
from pathlib import Path
import json

import torch
import torch.nn as nn

from life_NN.core.interfaces.model_interface import IModelService
from life_NN.core.base_classes.base_service import BaseService


class ModelArchitecture:
    """
    模型架构枚举类
    
    定义了支持的模型架构类型，用于模型构建和配置。
    """
    # 基础架构
    CNN_SMALL = "cnn_small"                    # 小型CNN（适用于CIFAR等）
    LIFE_CNN = "life_cnn"                      # 生命卷积网络
    OPTIMIZED_LIFE_CNN = "optimized_life_cnn"  # 优化版生命CNN
    
    # 表格数据架构
    MLP = "mlp"                                # 多层感知机
    TAB_MLP = "tab_mlp"                        # 表格数据MLP
    LIFE_MLP = "life_mlp"                      # 生命MLP
    
    # 序列模型架构
    LSTM_SMALL = "lstm_small"                  # 小型LSTM
    LIFE_LSTM = "life_lstm"                    # 生命LSTM
    
    # 高级架构
    RESNET = "resnet"                          # ResNet系列
    TRANSFORMER = "transformer"                # Transformer架构
    ATTENTION_ENHANCED = "attention_enhanced"  # 注意力增强网络


class ModelFactory:
    """
    模型工厂类
    
    负责根据配置创建不同类型的模型实例。
    采用工厂模式，支持灵活的模型构建和扩展。
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
        self._model_builders = self._register_model_builders()
    
    def _register_model_builders(self) -> Dict[str, callable]:
        """
        注册模型构建器
        
        Returns:
            模型构建器字典，键为架构名称，值为构建函数
        """
        return {
            ModelArchitecture.CNN_SMALL: self._build_cnn_small,
            ModelArchitecture.LIFE_CNN: self._build_life_cnn,
            ModelArchitecture.OPTIMIZED_LIFE_CNN: self._build_optimized_life_cnn,
            ModelArchitecture.MLP: self._build_mlp,
            ModelArchitecture.TAB_MLP: self._build_tab_mlp,
            ModelArchitecture.LIFE_MLP: self._build_life_mlp,
            ModelArchitecture.LSTM_SMALL: self._build_lstm_small,
            ModelArchitecture.LIFE_LSTM: self._build_life_lstm,
            ModelArchitecture.RESNET: self._build_resnet,
            ModelArchitecture.TRANSFORMER: self._build_transformer,
            ModelArchitecture.ATTENTION_ENHANCED: self._build_attention_enhanced,
        }
    
    def create_model(self, architecture: str, config: Dict[str, Any]) -> nn.Module:
        """
        创建模型实例
        
        Args:
            architecture: 模型架构名称
            config: 模型配置字典
            
        Returns:
            构建好的模型实例
            
        Raises:
            ValueError: 如果架构不支持
        """
        if architecture not in self._model_builders:
            supported_archs = list(self._model_builders.keys())
            raise ValueError(f"不支持的模型架构: {architecture}。支持的架构: {supported_archs}")
        
        self.logger.info(f"🏗️ 构建模型架构: {architecture}")
        
        try:
            builder = self._model_builders[architecture]
            model = builder(config)
            
            # 验证模型
            self._validate_model(model, config)
            
            self.logger.info(f"✅ 模型构建成功: {architecture}")
            return model
        
        except Exception as e:
            self.logger.error(f"❌ 模型构建失败: {e}")
            raise
    
    def _build_cnn_small(self, config: Dict[str, Any]) -> nn.Module:
        """构建小型CNN模型"""
        from life_NN.models.backbones import CnnSmall
        from life_NN.models.heads import MLP
        
        # 获取配置参数
        num_classes = config.get('num_classes', 10)
        hidden_dim = config.get('hidden_dim', 512)
        
        # 构建模型
        backbone = CnnSmall()
        head = MLP(hidden_dim, num_classes)
        
        model = nn.Sequential(backbone, head)
        return model
    
    def _build_life_cnn(self, config: Dict[str, Any]) -> nn.Module:
        """构建生命卷积网络"""
        from life_NN.models.backbones import LifeCnnBackbone
        from life_NN.models.heads import MLP
        
        # 获取配置参数
        num_classes = config.get('num_classes', 10)
        channels = config.get('channels', [64, 128, 256, 512])
        life_config = config.get('life_config', {})
        
        # 构建模型
        backbone = LifeCnnBackbone(channels=channels, life_config=life_config)
        head = MLP(channels[-1], num_classes)
        
        model = nn.Sequential(backbone, head)
        return model
    
    def _build_optimized_life_cnn(self, config: Dict[str, Any]) -> nn.Module:
        """构建优化版生命CNN"""
        from life_NN.models.optimized_life_cnn import OptimizedLifeCNN
        
        return OptimizedLifeCNN(config)
    
    def _build_mlp(self, config: Dict[str, Any]) -> nn.Module:
        """构建多层感知机"""
        input_dim = config.get('input_dim', 784)
        hidden_dims = config.get('hidden_dims', [256, 128])
        output_dim = config.get('output_dim', 10)
        dropout = config.get('dropout', 0.0)
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout) if dropout > 0 else nn.Identity()
            ])
            prev_dim = hidden_dim
        
        layers.append(nn.Linear(prev_dim, output_dim))
        
        return nn.Sequential(*layers)
    
    def _build_tab_mlp(self, config: Dict[str, Any]) -> nn.Module:
        """构建表格数据MLP"""
        from life_NN.models.backbones import TabMLPBackbone
        from life_NN.models.heads import MLP
        
        input_dim = config.get('input_dim', 30)
        hidden_dims = config.get('hidden_dims', (128, 64))
        num_classes = config.get('num_classes', 2)
        
        backbone = TabMLPBackbone(input_dim, hidden_dims)
        head = MLP(hidden_dims[-1], num_classes)
        
        model = nn.Sequential(backbone, head)
        return model
    
    def _build_life_mlp(self, config: Dict[str, Any]) -> nn.Module:
        """构建生命MLP"""
        from life_NN.models.layers import LifeLinear
        
        input_dim = config.get('input_dim', 784)
        hidden_dims = config.get('hidden_dims', [256, 128])
        output_dim = config.get('output_dim', 10)
        life_config = config.get('life_config', {})
        
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            layers.extend([
                LifeLinear(prev_dim, hidden_dim, **life_config),
                nn.ReLU()
            ])
            prev_dim = hidden_dim
        
        layers.append(LifeLinear(prev_dim, output_dim, **life_config))
        
        return nn.Sequential(*layers)
    
    def _build_lstm_small(self, config: Dict[str, Any]) -> nn.Module:
        """构建小型LSTM"""
        from life_NN.models.backbones import LstmSmall
        
        vocab_size = config.get('vocab_size', 10000)
        embed_dim = config.get('embed_dim', 256)
        hidden_dim = config.get('hidden_dim', 512)
        num_layers = config.get('num_layers', 2)
        dropout = config.get('dropout', 0.2)
        
        return LstmSmall(vocab_size, embed_dim, hidden_dim, num_layers, dropout)
    
    def _build_life_lstm(self, config: Dict[str, Any]) -> nn.Module:
        """构建生命LSTM（待实现）"""
        # TODO: 实现生命LSTM架构
        self.logger.warning("⚠️ 生命LSTM架构尚未实现，使用标准LSTM")
        return self._build_lstm_small(config)
    
    def _build_resnet(self, config: Dict[str, Any]) -> nn.Module:
        """构建ResNet模型（待实现）"""
        # TODO: 实现ResNet架构
        self.logger.warning("⚠️ ResNet架构尚未实现，使用CNN_SMALL")
        return self._build_cnn_small(config)
    
    def _build_transformer(self, config: Dict[str, Any]) -> nn.Module:
        """构建Transformer模型（待实现）"""
        # TODO: 实现Transformer架构
        self.logger.warning("⚠️ Transformer架构尚未实现，使用LSTM_SMALL")
        return self._build_lstm_small(config)
    
    def _build_attention_enhanced(self, config: Dict[str, Any]) -> nn.Module:
        """构建注意力增强网络（待实现）"""
        # TODO: 实现注意力增强架构
        self.logger.warning("⚠️ 注意力增强架构尚未实现，使用CNN_SMALL")
        return self._build_cnn_small(config)
    
    def _validate_model(self, model: nn.Module, config: Dict[str, Any]):
        """
        验证模型的有效性
        
        Args:
            model: 待验证的模型
            config: 模型配置
        """
        # 检查模型参数数量
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        self.logger.info(f"📊 模型参数统计 - 总参数: {total_params:,}, 可训练参数: {trainable_params:,}")
        
        # 检查模型是否过大
        max_params = config.get('max_params', 50_000_000)  # 默认最大5000万参数
        if total_params > max_params:
            self.logger.warning(f"⚠️ 模型参数量({total_params:,})超过限制({max_params:,})")
        
        # 检查模型是否过小
        min_params = config.get('min_params', 1000)  # 默认最小1000参数
        if total_params < min_params:
            self.logger.warning(f"⚠️ 模型参数量({total_params:,})可能过小({min_params:,})")


class ModelOptimizer:
    """
    模型优化器类
    
    负责分析模型性能并提供优化建议。
    """
    
    def __init__(self):
        self.logger = logging.getLogger(self.__class__.__name__)
    
    def analyze_model_efficiency(self, model: nn.Module) -> Dict[str, Any]:
        """
        分析模型效率
        
        Args:
            model: 待分析的模型
            
        Returns:
            效率分析报告
        """
        analysis = {
            'parameter_count': self._count_parameters(model),
            'memory_usage': self._estimate_memory_usage(model),
            'computational_complexity': self._estimate_flops(model),
            'layer_distribution': self._analyze_layer_distribution(model),
            'optimization_suggestions': []
        }
        
        # 生成优化建议
        suggestions = self._generate_optimization_suggestions(analysis)
        analysis['optimization_suggestions'] = suggestions
        
        return analysis
    
    def _count_parameters(self, model: nn.Module) -> Dict[str, int]:
        """统计模型参数"""
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'non_trainable': total_params - trainable_params
        }
    
    def _estimate_memory_usage(self, model: nn.Module) -> Dict[str, float]:
        """估算内存使用"""
        param_memory = sum(p.numel() * p.element_size() for p in model.parameters())
        buffer_memory = sum(b.numel() * b.element_size() for b in model.buffers())
        
        return {
            'parameters_mb': param_memory / (1024 * 1024),
            'buffers_mb': buffer_memory / (1024 * 1024),
            'total_mb': (param_memory + buffer_memory) / (1024 * 1024)
        }
    
    def _estimate_flops(self, model: nn.Module) -> Dict[str, Any]:
        """估算计算复杂度（FLOPs）"""
        # 简化的FLOP估算
        total_flops = 0
        layer_flops = {}
        
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                flops = module.in_features * module.out_features
                layer_flops[name] = flops
                total_flops += flops
            elif isinstance(module, nn.Conv2d):
                # 简化估算：不考虑输入尺寸
                flops = (module.in_channels * module.out_channels * 
                        module.kernel_size[0] * module.kernel_size[1])
                layer_flops[name] = flops
                total_flops += flops
        
        return {
            'total_flops': total_flops,
            'layer_flops': layer_flops
        }
    
    def _analyze_layer_distribution(self, model: nn.Module) -> Dict[str, int]:
        """分析层分布"""
        layer_counts = {}
        
        for module in model.modules():
            layer_type = type(module).__name__
            layer_counts[layer_type] = layer_counts.get(layer_type, 0) + 1
        
        return layer_counts
    
    def _generate_optimization_suggestions(self, analysis: Dict[str, Any]) -> List[str]:
        """生成优化建议"""
        suggestions = []
        
        # 参数数量建议
        param_count = analysis['parameter_count']['total']
        if param_count > 10_000_000:
            suggestions.append("考虑使用模型剪枝或知识蒸馏减少参数量")
        elif param_count < 100_000:
            suggestions.append("模型可能过小，考虑增加网络容量")
        
        # 内存使用建议
        memory_mb = analysis['memory_usage']['total_mb']
        if memory_mb > 500:
            suggestions.append("内存使用较高，考虑使用混合精度训练")
        
        # 层分布建议
        layer_dist = analysis['layer_distribution']
        if layer_dist.get('Linear', 0) > 10:
            suggestions.append("线性层较多，考虑使用生命神经网络层优化")
        
        return suggestions


class UnifiedModelService(BaseService, IModelService):
    """
    统一模型服务
    
    实现IModelService接口，提供统一的模型管理功能。
    整合了模型构建、优化、分析等功能。
    """
    
    def __init__(self):
        """
        初始化统一模型服务
        """
        super().__init__(service_name="LNN.UnifiedModel")
        
        # 初始化组件
        self.model_factory = ModelFactory()
        self.model_optimizer = ModelOptimizer()
        
        # 模型缓存
        self.model_cache = {}
        
        self.logger.info("🏗️ 统一模型服务初始化完成")
    
    def _do_initialize(self, *args, **kwargs):
        """
        具体的初始化逻辑
        """
        self.logger.info("📋 统一模型服务配置完成")
        
        # 预热模型工厂
        supported_architectures = list(self.model_factory._model_builders.keys())
        self.logger.info(f"🎯 支持的模型架构: {len(supported_architectures)}个")
        for arch in supported_architectures[:5]:  # 只显示前5个
            self.logger.debug(f"  - {arch}")
        if len(supported_architectures) > 5:
            self.logger.debug(f"  - ... 还有{len(supported_architectures) - 5}个架构")
    
    def build_model(self, config: Dict[str, Any]) -> nn.Module:
        """
        根据配置构建模型
        
        Args:
            config: 模型构建配置，必须包含'architecture'字段
            
        Returns:
            构建好的PyTorch模型
            
        Raises:
            ValueError: 如果配置无效
        """
        self.logger.info("🔨 开始构建模型")
        
        # 验证配置
        self._validate_config(config)
        
        # 获取架构类型
        architecture = config['architecture']
        
        # 检查缓存
        cache_key = self._generate_cache_key(config)
        if cache_key in self.model_cache:
            self.logger.info(f"📦 从缓存加载模型: {architecture}")
            return self.model_cache[cache_key]
        
        # 构建模型
        try:
            model = self.model_factory.create_model(architecture, config)
            
            # 应用模型优化
            if config.get('auto_optimize', False):
                model = self._apply_auto_optimization(model, config)
            
            # 缓存模型（如果启用）
            if config.get('enable_cache', True):
                self.model_cache[cache_key] = model
            
            self.logger.info(f"✅ 模型构建完成: {architecture}")
            return model
        
        except Exception as e:
            self.logger.error(f"❌ 模型构建失败: {e}")
            raise
    
    def analyze_model(self, model: nn.Module) -> Dict[str, Any]:
        """
        分析模型性能和特征
        
        Args:
            model: 待分析的模型
            
        Returns:
            模型分析报告
        """
        self.logger.info("📊 开始模型分析")
        
        try:
            analysis = self.model_optimizer.analyze_model_efficiency(model)
            
            # 添加生命神经网络特有的分析
            lnn_analysis = self._analyze_life_neural_features(model)
            analysis['life_neural_features'] = lnn_analysis
            
            self.logger.info("✅ 模型分析完成")
            return analysis
        
        except Exception as e:
            self.logger.error(f"❌ 模型分析失败: {e}")
            raise
    
    def optimize_model(self, model: nn.Module, config: Dict[str, Any]) -> nn.Module:
        """
        优化模型性能
        
        Args:
            model: 待优化的模型
            config: 优化配置
            
        Returns:
            优化后的模型
        """
        self.logger.info("⚡ 开始模型优化")
        
        try:
            optimized_model = self._apply_optimization_strategies(model, config)
            
            self.logger.info("✅ 模型优化完成")
            return optimized_model
        
        except Exception as e:
            self.logger.error(f"❌ 模型优化失败: {e}")
            raise
    
    def save_model(self, model: nn.Module, path: str, metadata: Optional[Dict[str, Any]] = None):
        """
        保存模型到文件
        
        Args:
            model: 待保存的模型
            path: 保存路径
            metadata: 模型元数据
        """
        try:
            save_path = Path(path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            
            # 准备保存数据
            save_data = {
                'model_state_dict': model.state_dict(),
                'model_class': type(model).__name__,
                'metadata': metadata or {}
            }
            
            # 保存模型
            torch.save(save_data, save_path)
            
            # 保存模型信息
            info_path = save_path.with_suffix('.json')
            model_info = {
                'model_class': type(model).__name__,
                'parameter_count': sum(p.numel() for p in model.parameters()),
                'metadata': metadata or {},
                'save_time': str(torch.tensor(time.time()).item())
            }
            
            with open(info_path, 'w', encoding='utf-8') as f:
                json.dump(model_info, f, indent=2, ensure_ascii=False)
            
            self.logger.info(f"💾 模型保存成功: {save_path}")
        
        except Exception as e:
            self.logger.error(f"❌ 模型保存失败: {e}")
            raise
    
    def load_model(self, path: str, model_class: Optional[Type[nn.Module]] = None) -> nn.Module:
        """
        从文件加载模型
        
        Args:
            path: 模型文件路径
            model_class: 模型类（如果不提供，将尝试从保存的数据中推断）
            
        Returns:
            加载的模型
        """
        try:
            load_path = Path(path)
            
            # 加载模型数据
            save_data = torch.load(load_path, map_location='cpu')
            
            # 获取模型类
            if model_class is None:
                # TODO: 实现从保存数据推断模型类的逻辑
                raise ValueError("必须提供model_class参数")
            
            # 创建模型实例
            model = model_class()
            model.load_state_dict(save_data['model_state_dict'])
            
            self.logger.info(f"📂 模型加载成功: {load_path}")
            return model
        
        except Exception as e:
            self.logger.error(f"❌ 模型加载失败: {e}")
            raise
    
    def _validate_config(self, config: Dict[str, Any]):
        """验证模型配置"""
        if 'architecture' not in config:
            raise ValueError("配置中缺少'architecture'字段")
        
        architecture = config['architecture']
        supported_archs = list(self.model_factory._model_builders.keys())
        
        if architecture not in supported_archs:
            raise ValueError(f"不支持的架构: {architecture}。支持的架构: {supported_archs}")
    
    def _generate_cache_key(self, config: Dict[str, Any]) -> str:
        """生成缓存键"""
        # 简化的缓存键生成
        key_parts = [
            config.get('architecture', 'unknown'),
            str(config.get('num_classes', 10)),
            str(config.get('input_dim', 0))
        ]
        return '_'.join(key_parts)
    
    def _apply_auto_optimization(self, model: nn.Module, config: Dict[str, Any]) -> nn.Module:
        """应用自动优化"""
        # TODO: 实现自动优化逻辑
        self.logger.info("🔧 应用自动优化（占位符实现）")
        return model
    
    def _analyze_life_neural_features(self, model: nn.Module) -> Dict[str, Any]:
        """分析生命神经网络特征"""
        life_features = {
            'life_layers_count': 0,
            'total_neurons': 0,
            'alive_neurons': 0,
            'life_layers_info': []
        }
        
        for name, module in model.named_modules():
            # 检查是否为生命层
            if hasattr(module, 'life') and hasattr(module, 'alive_mask'):
                life_features['life_layers_count'] += 1
                
                if hasattr(module, 'out_features'):
                    total_neurons = module.out_features
                    alive_neurons = module.alive_mask.sum().item() if hasattr(module.alive_mask, 'sum') else total_neurons
                    
                    life_features['total_neurons'] += total_neurons
                    life_features['alive_neurons'] += alive_neurons
                    
                    life_features['life_layers_info'].append({
                        'name': name,
                        'type': type(module).__name__,
                        'total_neurons': total_neurons,
                        'alive_neurons': alive_neurons,
                        'survival_rate': alive_neurons / total_neurons if total_neurons > 0 else 0.0
                    })
        
        # 计算整体存活率
        if life_features['total_neurons'] > 0:
            life_features['overall_survival_rate'] = (
                life_features['alive_neurons'] / life_features['total_neurons']
            )
        else:
            life_features['overall_survival_rate'] = 1.0
        
        return life_features
    
    def _apply_optimization_strategies(self, model: nn.Module, config: Dict[str, Any]) -> nn.Module:
        """应用优化策略"""
        # TODO: 实现具体的优化策略
        self.logger.info("⚡ 应用优化策略（占位符实现）")
        
        optimization_types = config.get('optimization_types', [])
        
        for opt_type in optimization_types:
            if opt_type == 'pruning':
                self.logger.info("🔪 应用剪枝优化")
            elif opt_type == 'quantization':
                self.logger.info("📏 应用量化优化")
            elif opt_type == 'distillation':
                self.logger.info("🏫 应用知识蒸馏优化")
        
        return model
    
    def get_supported_architectures(self) -> List[str]:
        """
        获取支持的模型架构列表
        
        Returns:
            支持的架构名称列表
        """
        return list(self.model_factory._model_builders.keys())
    
    def clear_model_cache(self):
        """清空模型缓存"""
        self.model_cache.clear()
        self.logger.info("🗑️ 模型缓存已清空")
    
    def get_cache_info(self) -> Dict[str, Any]:
        """
        获取缓存信息
        
        Returns:
            缓存信息字典
        """
        return {
            'cached_models': len(self.model_cache),
            'cache_keys': list(self.model_cache.keys())
        }
    
    def get_model_info(self, model: nn.Module) -> Dict[str, Any]:
        """
        获取模型信息
        
        Args:
            model: 神经网络模型
            
        Returns:
            模型信息字典
        """
        try:
            # 计算模型参数数量
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            # 获取模型结构信息
            model_info = {
                'model_class': model.__class__.__name__,
                'total_parameters': total_params,
                'trainable_parameters': trainable_params,
                'non_trainable_parameters': total_params - trainable_params,
                'model_size_mb': total_params * 4 / (1024 * 1024),  # 假设float32
                'layers': []
            }
            
            # 遍历模型层
            for name, module in model.named_modules():
                if len(list(module.children())) == 0:  # 叶子节点
                    layer_info = {
                        'name': name,
                        'type': module.__class__.__name__,
                        'parameters': sum(p.numel() for p in module.parameters())
                    }
                    
                    # 添加特定层的信息
                    if hasattr(module, 'in_features') and hasattr(module, 'out_features'):
                        layer_info['in_features'] = module.in_features
                        layer_info['out_features'] = module.out_features
                    elif hasattr(module, 'in_channels') and hasattr(module, 'out_channels'):
                        layer_info['in_channels'] = module.in_channels
                        layer_info['out_channels'] = module.out_channels
                        if hasattr(module, 'kernel_size'):
                            layer_info['kernel_size'] = module.kernel_size
                    
                    model_info['layers'].append(layer_info)
            
            self.logger.info(f"📊 模型信息: {total_params:,} 参数, {model_info['model_size_mb']:.2f}MB")
            return model_info
            
        except Exception as e:
            self.logger.error(f"❌ 获取模型信息失败: {e}")
            return {'error': str(e)}
    
    def validate_model_config(self, config: Dict[str, Any]) -> bool:
        """
        验证模型配置
        
        Args:
            config: 模型配置
            
        Returns:
            配置是否有效
        """
        try:
            # 检查必需字段
            required_fields = ['model_type']
            for field in required_fields:
                if field not in config:
                    self.logger.error(f"❌ 缺少必需配置字段: {field}")
                    return False
            
            model_type = config.get('model_type')
            if model_type not in ['classic_nn', 'life_nn']:
                self.logger.error(f"❌ 不支持的模型类型: {model_type}")
                return False
            
            # 验证主干配置
            backbone_config = config.get('backbone', {})
            if backbone_config:
                backbone_name = backbone_config.get('name')
                if not backbone_name:
                    self.logger.error("❌ 主干配置缺少名称")
                    return False
                
                # 验证特定主干的参数
                if backbone_name == 'TabMLPBackbone' and 'in_features' not in backbone_config:
                    self.logger.error("❌ TabMLPBackbone需要in_features参数")
                    return False
                elif backbone_name == 'LstmSmall':
                    required_lstm_params = ['vocab_size', 'embedding_dim', 'hidden_size', 'num_layers']
                    for param in required_lstm_params:
                        if param not in backbone_config:
                            self.logger.error(f"❌ LstmSmall缺少参数: {param}")
                            return False
            
            # 验证头部配置
            head_config = config.get('head', {})
            if head_config and 'out_features' not in head_config:
                self.logger.error("❌ 头部配置缺少out_features参数")
                return False
            
            self.logger.debug("✅ 模型配置验证通过")
            return True
            
        except Exception as e:
            self.logger.error(f"❌ 配置验证失败: {e}")
            return False

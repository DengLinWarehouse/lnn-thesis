# -*- coding: utf-8 -*-
"""
生长执行器主类

统一管理层级生长的执行过程。

作者：DengLinWarehouse
版本：v1.0 - 生长执行器模块
"""

from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential

from .insertion_validator import InsertionValidator
from .layer_designer import LayerDesigner
from .connection_manager import ConnectionManager


class LayerBirthExecutor:
    """层级生长执行器"""
    
    def __init__(self):
        self.inserted_layers_history: List[Dict[str, Any]] = []
        self.layer_performance_tracker: Dict[int, Dict[str, List[float]]] = {}
        
        # 初始化子组件
        self.validator = InsertionValidator()
        self.designer = LayerDesigner()
        self.connection_manager = ConnectionManager()
    
    def intelligent_layer_insertion(
        self,
        network: LifeSequential,
        insertion_position: int,
        insertion_reason: str = "general_enhancement",
        layer_config: Optional[Dict[str, Any]] = None
    ) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """
        智能层插入
        
        参数:
            network: 目标网络
            insertion_position: 插入位置
            insertion_reason: 插入原因
            layer_config: 层配置参数
        
        返回:
            (是否成功, 操作记录)
        """
        try:
            # 1. 验证插入条件
            if not self.validator.validate_insertion_conditions(network, insertion_position):
                return False, None
            
            # 2. 分析插入环境
            prev_layer, next_layer = self.validator.analyze_insertion_environment(network, insertion_position)
            if prev_layer is None or next_layer is None:
                return False, None
            
            # 3. 设计新层
            new_layer_config = self.designer.design_new_layer(prev_layer, next_layer, insertion_reason, layer_config)
            if new_layer_config is None:
                return False, None
            
            # 4. 创建新层
            new_layer = self.connection_manager.create_new_layer(new_layer_config)
            if new_layer is None:
                return False, None
            
            # 5. 执行插入和连接调整
            success = self.connection_manager.execute_insertion_and_adjustment(
                network, insertion_position, new_layer, prev_layer, next_layer
            )
            
            if not success:
                return False, None
            
            # 6. 记录操作
            operation_record = {
                'timestamp': torch.tensor(0.0),
                'insertion_position': insertion_position,
                'insertion_reason': insertion_reason,
                'layer_type': type(new_layer).__name__,
                'layer_config': new_layer_config,
                'network_depth_before': len(network.layers) - 1,  # 减去刚插入的层
                'network_depth_after': len(network.layers)
            }
            self.inserted_layers_history.append(operation_record)
            
            print(f"成功在位置{insertion_position}插入新层 ({type(new_layer).__name__})，原因: {insertion_reason}")
            return True, operation_record
            
        except Exception as e:
            print(f"层级插入失败: {e}")
            return False, None
    
    def get_insertion_history(self) -> List[Dict[str, Any]]:
        """获取插入历史记录"""
        return self.inserted_layers_history.copy()
    
    def clear_history(self):
        """清空历史记录"""
        self.inserted_layers_history.clear()
        self.layer_performance_tracker.clear()
    
    def get_network_health_report(self, network: LifeSequential) -> Dict[str, Any]:
        """获取网络健康报告"""
        return self.validator.check_network_health(network)
    
    def suggest_insertion_positions(self, network: LifeSequential, max_suggestions: int = 3) -> List[int]:
        """
        建议插入位置
        
        参数:
            network: 目标网络
            max_suggestions: 最大建议数量
            
        返回:
            建议的插入位置列表
        """
        suggestions = []
        layers = network.layers
        
        # 简单策略：在生命层之间建议插入位置
        for i in range(1, len(layers)):
            if len(suggestions) >= max_suggestions:
                break
                
            prev_layer = layers[i-1]
            curr_layer = layers[i]
            
            # 如果前一层是生命层且当前层也是生命层，建议在它们之间插入
            if isinstance(prev_layer, (LifeLinear, LifeConv2d)) and isinstance(curr_layer, (LifeLinear, LifeConv2d)):
                if self.validator.validate_insertion_conditions(network, i):
                    suggestions.append(i)
        
        return suggestions

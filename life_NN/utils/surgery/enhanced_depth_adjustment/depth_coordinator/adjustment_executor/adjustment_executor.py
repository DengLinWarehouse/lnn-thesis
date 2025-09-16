# -*- coding: utf-8 -*-
"""
调整执行器

执行网络层级调整操作。

作者：DengLinWarehouse
版本：v1.0 - 调整执行模块
"""

from typing import Dict, List, Optional, Any, Tuple
import torch
import torch.nn as nn
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential

from .layer_adjustment_manager import LayerAdjustmentManager


class AdjustmentExecutor:
    """调整执行器"""
    
    def __init__(self, network: LifeSequential):
        """初始化调整执行器"""
        self.network = network
        self.layer_manager = LayerAdjustmentManager()
        self.adjustment_history = []
        self.last_adjustment_step = -1
        
    def execute_layer_adjustment(self, 
                                reasons: List[str],
                                layer_health_summary: Dict[int, Dict[str, float]],
                                optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """
        执行层级调整
        
        参数:
            reasons: 调整原因列表
            layer_health_summary: 层健康摘要
            optimizer: 优化器
            
        返回:
            调整结果字典
        """
        result = {
            'actions': [],
            'network_changed': False,
            'warnings': []
        }
        
        try:
            # 分析调整原因，确定是插入还是删除
            death_reasons = [r for r in reasons if 'critical_health' in r]
            birth_reasons = [r for r in reasons if r not in death_reasons]
            
            # 优先处理层级插入（更安全）
            if birth_reasons:
                insertion_result = self._attempt_layer_insertion(
                    birth_reasons, layer_health_summary
                )
                result['actions'].extend(insertion_result['actions'])
                result['network_changed'] = insertion_result['success']
                result['warnings'].extend(insertion_result['warnings'])
            
            # 谨慎处理层级删除
            elif death_reasons:
                # 暂时不实现自动层级删除，过于危险
                result['warnings'].append("检测到层级健康问题，建议人工检查")
            
            # 记录调整结果
            if result['network_changed']:
                self._record_successful_adjustment(reasons, result)
        
        except Exception as e:
            result['warnings'].append(f"层级调整执行失败: {str(e)}")
        
        return result
    
    def _attempt_layer_insertion(self, 
                                reasons: List[str],
                                layer_health_summary: Dict[int, Dict[str, float]]) -> Dict[str, Any]:
        """尝试层级插入"""
        result = {
            'actions': [],
            'success': False,
            'warnings': []
        }
        
        # 寻找合适的插入位置
        insertion_candidates = self._find_insertion_candidates(reasons, layer_health_summary)
        
        if not insertion_candidates:
            result['warnings'].append("未找到合适的层级插入位置")
            return result
        
        # 选择最佳插入候选
        best_candidate = max(insertion_candidates, key=lambda x: x.get('score', 0.0))
        
        try:
            # 执行插入
            success = self.layer_manager.insert_layer(
                self.network,
                best_candidate['position'],
                best_candidate['layer_config']
            )
            
            if success:
                result['success'] = True
                result['actions'].append(
                    f"在位置{best_candidate['position']}插入新层: {best_candidate['layer_type']}"
                )
            else:
                result['warnings'].append("层级插入失败")
        
        except Exception as e:
            result['warnings'].append(f"层级插入过程出错: {str(e)}")
        
        return result
    
    def _find_insertion_candidates(self, 
                                  reasons: List[str],
                                  layer_health_summary: Dict[int, Dict[str, float]]) -> List[Dict[str, Any]]:
        """寻找插入候选位置"""
        candidates = []
        
        # 兼容不同网络类型的层获取
        if hasattr(self.network, 'layers'):
            layers = self.network.layers
        else:
            layers = list(self.network.children())
            
        for i in range(len(layers) - 1):
            current_layer = layers[i]
            next_layer = layers[i + 1]
            
            # 跳过非生命层
            if not isinstance(current_layer, (LifeLinear, LifeConv2d)):
                continue
            if not isinstance(next_layer, (LifeLinear, LifeConv2d)):
                continue
            
            # 获取层级健康分数
            current_health = layer_health_summary.get(i, {})
            next_health = layer_health_summary.get(i + 1, {})
            
            # 评估插入可行性
            insertion_score = self._evaluate_insertion_feasibility(
                current_layer, next_layer, current_health, next_health, reasons
            )
            
            if insertion_score > 0.3:  # 阈值
                candidates.append({
                    'position': i + 1,
                    'score': insertion_score,
                    'layer_type': self._determine_layer_type(current_layer, next_layer),
                    'layer_config': self._generate_layer_config(current_layer, next_layer, reasons),
                    'prev_layer': current_layer,
                    'next_layer': next_layer
                })
        
        return candidates
    
    def _evaluate_insertion_feasibility(self, 
                                       prev_layer: nn.Module,
                                       next_layer: nn.Module,
                                       prev_health: Dict[str, float],
                                       next_health: Dict[str, float],
                                       reasons: List[str]) -> float:
        """评估插入可行性"""
        base_score = 0.5
        
        # 根据健康状况调整
        avg_health = (prev_health.get('overall_health', 0.5) + 
                     next_health.get('overall_health', 0.5)) / 2
        health_bonus = (1.0 - avg_health) * 0.3
        
        # 根据调整原因调整
        reason_bonus = 0.0
        if 'performance_stagnation' in reasons:
            reason_bonus += 0.2
        if 'gradient_anomaly' in reasons:
            reason_bonus += 0.3
        
        # 检查维度兼容性
        compatibility_score = self._check_dimension_compatibility(prev_layer, next_layer)
        
        final_score = base_score + health_bonus + reason_bonus + compatibility_score
        return min(1.0, max(0.0, final_score))
    
    def _check_dimension_compatibility(self, prev_layer: nn.Module, next_layer: nn.Module) -> float:
        """检查维度兼容性"""
        try:
            if isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeLinear):
                if prev_layer.out_features == next_layer.in_features:
                    return 0.3  # 完全兼容
                else:
                    return 0.1  # 需要适配
            elif isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeConv2d):
                if prev_layer.out_channels == next_layer.in_channels:
                    return 0.3  # 完全兼容
                else:
                    return 0.1  # 需要适配
            else:
                return 0.05  # 跨类型，较难处理
        except:
            return 0.0
    
    def _determine_layer_type(self, prev_layer: nn.Module, next_layer: nn.Module) -> str:
        """确定新层类型"""
        if isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeLinear):
            return "LifeLinear"
        elif isinstance(prev_layer, LifeConv2d) and isinstance(next_layer, LifeConv2d):
            return "LifeConv2d"
        else:
            return "Adaptive"  # 自适应层
    
    def _generate_layer_config(self, 
                              prev_layer: nn.Module,
                              next_layer: nn.Module,
                              reasons: List[str]) -> Dict[str, Any]:
        """生成层配置"""
        config = {
            'layer_type': self._determine_layer_type(prev_layer, next_layer),
            'life_init': 2.5,  # 新层较高的初始生命值
            'death_threshold': 0.1,
            'life_decay': 0.001
        }
        
        # 根据调整原因调整配置
        if 'gradient_anomaly' in reasons:
            config['use_residual'] = True
            config['life_init'] = 3.0
        
        if 'performance_stagnation' in reasons:
            config['use_attention'] = True
            config['activation'] = 'adaptive'
        
        return config
    
    def _record_successful_adjustment(self, reasons: List[str], result: Dict[str, Any]):
        """记录成功的调整"""
        record = {
            'timestamp': len(self.adjustment_history),
            'reasons': reasons.copy(),
            'actions': result['actions'].copy(),
            'network_depth_after': len(self.network.layers) if hasattr(self.network, 'layers') else len(list(self.network.children()))
        }
        self.adjustment_history.append(record)
    
    def get_adjustment_statistics(self) -> Dict[str, Any]:
        """获取调整统计信息"""
        return {
            'total_adjustments': len(self.adjustment_history),
            'last_adjustment_step': self.last_adjustment_step,
            'adjustment_history': self.adjustment_history[-5:] if self.adjustment_history else []
        }

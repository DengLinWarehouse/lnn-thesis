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
            
            # 如果有严重的健康问题，优先考虑删除
            if death_reasons and len(death_reasons) >= 2:  # 多个层有健康问题时优先删除
                deletion_result = self._attempt_layer_deletion(
                    death_reasons, layer_health_summary
                )
                result['actions'].extend(deletion_result['actions'])
                if deletion_result['success']:
                    result['network_changed'] = True
                result['warnings'].extend(deletion_result['warnings'])
                
                # 如果删除失败，再尝试插入
                if not deletion_result['success'] and birth_reasons:
                    insertion_result = self._attempt_layer_insertion(
                        birth_reasons, layer_health_summary
                    )
                    result['actions'].extend(insertion_result['actions'])
                    result['network_changed'] = insertion_result['success']
                    result['warnings'].extend(insertion_result['warnings'])
            
            # 优先处理层级插入（健康问题较少时）
            elif birth_reasons:
                insertion_result = self._attempt_layer_insertion(
                    birth_reasons, layer_health_summary
                )
                result['actions'].extend(insertion_result['actions'])
                result['network_changed'] = insertion_result['success']
                result['warnings'].extend(insertion_result['warnings'])
            
            # 处理单个层级删除
            elif death_reasons:
                deletion_result = self._attempt_layer_deletion(
                    death_reasons, layer_health_summary
                )
                result['actions'].extend(deletion_result['actions'])
                if deletion_result['success']:
                    result['network_changed'] = True
                result['warnings'].extend(deletion_result['warnings'])
            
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
    
    def _attempt_layer_deletion(self, 
                               death_reasons: List[str],
                               layer_health_summary: Dict[int, Dict[str, float]]) -> Dict[str, Any]:
        """尝试层级删除"""
        result = {
            'actions': [],
            'success': False,
            'warnings': []
        }
        
        # 获取网络层
        if hasattr(self.network, 'layers'):
            layers = self.network.layers
        else:
            layers = list(self.network.children())
        
        # 安全检查：确保网络不会变得太浅
        min_depth = 2
        if len(layers) <= min_depth:
            result['warnings'].append(f"网络深度已达最小值({min_depth})，跳过层级删除")
            return result
        
        # 寻找最不健康的层
        deletion_candidates = self._find_deletion_candidates(death_reasons, layer_health_summary, layers)
        
        # 使用logger记录调试信息
        if self.logger:
            self.logger.debug(f"Found {len(deletion_candidates)} deletion candidates")
            if deletion_candidates:
                for i, candidate in enumerate(deletion_candidates[:3]):  # 显示前3个候选
                    self.logger.debug(f"  Candidate {i+1}: position {candidate['position']}, health {candidate.get('health_score', 'N/A'):.3f}")
        
        if not deletion_candidates:
            if self.logger:
                self.logger.debug("No deletion candidates found, trying to force find unhealthy layers")
            # 强制查找不健康的层
            deletion_candidates = self._force_find_deletion_candidates(layer_health_summary)
        
        if not deletion_candidates:
            result['warnings'].append("未找到合适的层级删除候选")
            return result
        
        # 选择最不健康的层进行删除
        worst_candidate = min(deletion_candidates, key=lambda x: x.get('health_score', 1.0))
        
        try:
            # 在删除前获取相邻层信息用于维度同步
            position = worst_candidate['position']
            prev_layer = None
            next_layer = None
            
            # 找到前一个LifeLinear/LifeConv2d层
            for i in range(position - 1, -1, -1):
                if isinstance(self.network.layers[i], (LifeLinear, LifeConv2d)):
                    prev_layer = self.network.layers[i]
                    break
            
            # 找到后一个LifeLinear/LifeConv2d层
            for i in range(position + 1, len(self.network.layers)):
                if isinstance(self.network.layers[i], (LifeLinear, LifeConv2d)):
                    next_layer = self.network.layers[i]
                    next_layer_pos = i
                    break
            
            # 执行删除
            success = self.layer_manager.remove_layer(
                self.network,
                position
            )
            
            if success:
                # 删除成功后，同步相邻层的维度
                if prev_layer and next_layer and isinstance(prev_layer, LifeLinear) and isinstance(next_layer, LifeLinear):
                    self._sync_adjacent_layers_after_deletion(prev_layer, next_layer, next_layer_pos - 1)  # 位置减1因为删除了一层
                
                result['success'] = True
                result['actions'].append(
                    f"删除位置{position}的不健康层: {worst_candidate['layer_type']} "
                    f"(健康度: {worst_candidate['health_score']:.3f})"
                )
                print(f"LAYER DEATH: Removed {worst_candidate['layer_type']} at position {position} "
                      f"(health: {worst_candidate['health_score']:.3f})")
            else:
                result['warnings'].append("层级删除失败")
        
        except Exception as e:
            result['warnings'].append(f"层级删除过程出错: {str(e)}")
        
        return result
    
    def _find_deletion_candidates(self, 
                                 death_reasons: List[str],
                                 layer_health_summary: Dict[int, Dict[str, float]],
                                 layers: List) -> List[Dict[str, Any]]:
        """寻找删除候选层"""
        candidates = []
        
        for i, layer in enumerate(layers):
            # 只考虑生命层
            if not isinstance(layer, (LifeLinear, LifeConv2d)):
                continue
            
            # 跳过第一层和最后一层（通常是关键层）
            if i == 0 or i == len(layers) - 1:
                continue
            
            # 获取层级健康分数
            health_info = layer_health_summary.get(i, {})
            overall_health = health_info.get('overall_health', 1.0)
            
            # 检查是否满足删除条件
            if self._should_delete_layer(layer, health_info, death_reasons):
                candidates.append({
                    'position': i,
                    'layer_type': type(layer).__name__,
                    'health_score': overall_health,
                    'layer': layer,
                    'health_info': health_info
                })
        
        return candidates
    
    def _should_delete_layer(self, 
                           layer: nn.Module,
                           health_info: Dict[str, float],
                           death_reasons: List[str]) -> bool:
        """判断是否应该删除该层"""
        overall_health = health_info.get('overall_health', 1.0)
        activity_health = health_info.get('activity_health', 1.0)
        stability_health = health_info.get('stability_health', 1.0)
        
        # 删除条件（针对过度增长的网络，更宽松的删除条件）
        conditions = [
            overall_health < 0.65,  # 综合健康度过低
            activity_health < 0.5,  # 活动健康度过低
            stability_health < 0.4,  # 稳定性健康度过低
        ]
        
        # 满足任意两个条件即可删除
        return sum(conditions) >= 2
    
    def _sync_adjacent_layers_after_deletion(self, prev_layer: LifeLinear, next_layer: LifeLinear, next_layer_pos: int):
        """删除层后同步相邻层的维度"""
        try:
            # 获取前一层的输出维度
            prev_out_features = prev_layer.out_features
            
            # 如果下一层的输入维度与前一层的输出维度不匹配，需要调整
            if next_layer.in_features != prev_out_features:
                print(f"DIMENSION SYNC: Adjusting next layer input from {next_layer.in_features} to {prev_out_features}")
                
                # 创建新的下一层，输入维度匹配前一层的输出
                new_next_layer = LifeLinear(
                    in_features=prev_out_features,
                    out_features=next_layer.out_features,
                    life_init=getattr(next_layer, 'life_init_default', 1.0),
                    death_threshold=next_layer.death_threshold,
                    life_decay=next_layer.life_decay
                )
                
                # 尽可能保留原有权重
                with torch.no_grad():
                    min_in_features = min(prev_out_features, next_layer.in_features)
                    new_next_layer.weight.data[:, :min_in_features] = next_layer.weight.data[:, :min_in_features]
                    
                    if next_layer.bias is not None:
                        new_next_layer.bias.data.copy_(next_layer.bias.data)
                    
                    # 保留生命值和存活状态
                    if hasattr(next_layer, 'life'):
                        new_next_layer.life = next_layer.life.clone()
                    if hasattr(next_layer, 'alive_mask'):
                        new_next_layer.alive_mask = next_layer.alive_mask.clone()
                
                # 确保新层在正确的设备上
                device = next_layer.weight.device
                new_next_layer = new_next_layer.to(device)
                
                # 替换层
                self.network.layers[next_layer_pos] = new_next_layer
                print(f"DIMENSION SYNC: Successfully updated layer at position {next_layer_pos} (device: {device})")
                
        except Exception as e:
            print(f"DIMENSION SYNC ERROR: {str(e)}")
    
    def _force_find_deletion_candidates(self, layer_health_summary: Dict[int, Dict[str, float]]) -> List[Dict[str, Any]]:
        """强制查找删除候选（当常规方法找不到时）"""
        candidates = []
        
        try:
            # 遍历所有LifeLinear/LifeConv2d层，找到可以删除的层
            for i, layer in enumerate(self.network.layers):
                if isinstance(layer, (LifeLinear, LifeConv2d)):
                    # 跳过第一层和最后一层
                    if i == 0 or i == len(self.network.layers) - 1:
                        continue
                    
                    # 计算健康度（如果没有提供，使用默认值）
                    health_info = layer_health_summary.get(i, {})
                    overall_health = health_info.get('overall_health', 0.5)
                    
                    candidates.append({
                        'position': i,
                        'layer_type': type(layer).__name__,
                        'health_score': overall_health
                    })
            
            # 按健康度排序，最不健康的在前
            candidates.sort(key=lambda x: x['health_score'])
            
            print(f"FORCE FIND: Found {len(candidates)} potential deletion targets")
            return candidates[:5]  # 返回最多5个候选
            
        except Exception as e:
            print(f"FORCE FIND ERROR: {str(e)}")
            return []

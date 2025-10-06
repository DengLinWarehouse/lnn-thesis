# -*- coding: utf-8 -*-
"""
改进的调整执行器

解决层级插入位置查找失败问题的核心组件。
集成改进的插入查找器，大幅提升层级进化成功率。

主要改进：
1. 集成ImprovedInsertionFinder - 使用更宽容的插入位置查找算法
2. 增强错误处理和调试能力 - 详细的失败原因分析
3. 多重插入策略 - 在标准策略失败时尝试备用方案
4. 实时统计和监控 - 跟踪插入成功率和失败模式

作者：Aether Code
创建日期：2025年9月30日
基于：层级插入失败问题的深度分析和改进方案
"""

from typing import Dict, List, Optional, Any, Tuple
import torch
import torch.nn as nn
import time
from dataclasses import dataclass

from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
from .adjustment_executor import AdjustmentExecutor
from ...improved_insertion_finder import ImprovedInsertionFinder, InsertionCandidate
from .layer_adjustment_manager import LayerAdjustmentManager


class ImprovedAdjustmentExecutor(AdjustmentExecutor):
    """改进的调整执行器"""
    
    def __init__(self, network: nn.Module, layer_manager: Optional[LayerAdjustmentManager] = None):
        """
        初始化改进的调整执行器
        
        参数:
            network: 目标网络
            layer_manager: 层调整管理器
        """
        super().__init__(network)  # 父类构造函数只接受network参数
        
        # 使用改进的插入查找器
        self.insertion_finder = ImprovedInsertionFinder(
            min_insertion_score=0.45,     # 提高阈值防止过度插入
            enable_debug=False,           # 关闭详细调试日志
            enable_summary=True,          # 启用简洁摘要日志
            allow_risky_insertions=False, # 禁用风险插入
            max_network_depth=10          # 降低最大网络深度限制，促进删除
        )
        
        # 执行统计
        self.execution_statistics = {
            'total_attempts': 0,
            'successful_insertions': 0,
            'failed_insertions': 0,
            'no_candidates_found': 0,
            'execution_errors': 0,
            'last_success_time': None,
            'consecutive_failures': 0
        }
        
        # 备用插入策略
        self.fallback_strategies = [
            'force_middle_insertion',    # 强制中间插入
            'adaptive_dimension_match',  # 自适应维度匹配
            'minimal_layer_insertion',   # 最小层插入
        ]
        
        self.enable_detailed_logging = False  # 默认关闭详细日志
        self.enable_summary_logging = True   # 启用简洁摘要日志
    
    def execute_layer_adjustment(self, 
                                reasons: List[str],
                                layer_health_summary: Dict[int, Dict[str, float]],
                                optimizer: Optional[torch.optim.Optimizer] = None) -> Dict[str, Any]:
        """
        Execute layer adjustment (improved version)
        
        参数:
            reasons: 调整原因列表
            layer_health_summary: 层级健康摘要
            optimizer: 优化器（如果需要更新）
        
        返回:
            调整结果字典
        """
        self.execution_statistics['total_attempts'] += 1
        
        # 极简日志输出 - 只在重要节点显示
        should_show_status = (
            self.execution_statistics['total_attempts'] == 1 or  # 首次尝试
            self.execution_statistics['total_attempts'] % 50 == 0  # 每50次显示一次
        )
        
        if self.enable_summary_logging and should_show_status:
            success_rate = (self.execution_statistics['successful_insertions'] / max(1, self.execution_statistics['total_attempts'] - 1)) * 100
            print(f"Layer adjustment status: attempt #{self.execution_statistics['total_attempts']}, success rate {success_rate:.1f}%")
        
        result = {
            'actions': [],
            'success': False,
            'warnings': [],
            'debug_info': {},
            'statistics': {}
        }
        
        # 检查网络深度，如果超过限制则强制删除
        current_depth = len([l for l in self.network.layers if isinstance(l, (LifeLinear, LifeConv2d))])
        if current_depth > 10:  # 超过深度限制
            # 限制删除尝试频率，避免日志刷屏
            if not hasattr(self, '_last_force_deletion_attempt'):
                self._last_force_deletion_attempt = 0
            
            if self.execution_statistics['total_attempts'] - self._last_force_deletion_attempt >= 10:
                print(f"FORCE DELETION: Network depth {current_depth} exceeds limit 10, forcing layer deletion")
                self._last_force_deletion_attempt = self.execution_statistics['total_attempts']
                
                # 强制删除最不健康的层
                deletion_result = self._attempt_layer_deletion(
                    [f'force_deletion_depth_{current_depth}'], layer_health_summary
                )
                result['actions'].extend(deletion_result['actions'])
                
                if deletion_result['success']:
                    new_depth = len([l for l in self.network.layers if isinstance(l, (LifeLinear, LifeConv2d))])
                    print(f"FORCE DELETION SUCCESS: Network depth reduced from {current_depth} to {new_depth}")
                    result['success'] = True
                    result['network_changed'] = True
                    return result
                else:
                    print(f"FORCE DELETION FAILED: {deletion_result.get('warnings', ['Unknown error'])}")
                
                result['warnings'].extend(deletion_result['warnings'])
            
            # 如果删除失败，跳过插入尝试
            return result
        
        # 尝试标准插入策略
        insertion_result = self._attempt_improved_layer_insertion(reasons, layer_health_summary)
        
        if insertion_result['success']:
            result.update(insertion_result)
            self._record_successful_insertion()
            
            # 简洁成功日志
            if self.enable_summary_logging:
                network_depth = len([m for m in self.network.modules() if hasattr(m, 'weight')])
                print(f"Layer adjustment successful! Network depth: {network_depth}")
        else:
            # 尝试备用策略 - 大幅减少日志输出
            if self.execution_statistics['consecutive_failures'] >= 3:
                # 只在特定失败次数节点显示备用策略日志
                milestone_failures = [50, 100, 200, 300, 500]  # 关键节点
                if (self.enable_summary_logging and 
                    self.execution_statistics['consecutive_failures'] in milestone_failures):
                    print(f"Trying fallback strategy (consecutive failures: {self.execution_statistics['consecutive_failures']})")
                
                fallback_result = self._attempt_fallback_strategies(reasons, layer_health_summary)
                if fallback_result['success']:
                    result.update(fallback_result)
                    self._record_successful_insertion()
                    
                    if self.enable_summary_logging:
                        network_depth = len([m for m in self.network.modules() if hasattr(m, 'weight')])
                        print(f"Fallback strategy successful! Network depth: {network_depth}")
                else:
                    result.update(insertion_result)  # 使用原始结果
                    self._record_failed_insertion()
            else:
                result.update(insertion_result)
                self._record_failed_insertion()
        
        # 添加统计信息
        result['statistics'] = self.get_execution_statistics()
        
        # 大幅减少失败信息输出 - 只在重大里程碑显示
        if not result['success'] and self.enable_summary_logging:
            failure_milestones = [50, 100, 200, 500]  # 关键失败节点
            if self.execution_statistics['consecutive_failures'] in failure_milestones:
                success_rate = (self.execution_statistics['successful_insertions'] / max(1, self.execution_statistics['total_attempts'])) * 100
                print(f"Layer adjustment consecutive failures: {self.execution_statistics['consecutive_failures']}, total success rate: {success_rate:.1f}%")
        
        return result
    
    def _attempt_improved_layer_insertion(self, 
                                        reasons: List[str],
                                        layer_health_summary: Dict[int, Dict[str, float]]) -> Dict[str, Any]:
        """尝试改进的层级插入"""
        result = {
            'actions': [],
            'success': False,
            'warnings': [],
            'debug_info': {},
            'network_changes': False  # 默认值
        }
        
        try:
            # 使用改进的插入查找器
            candidates = self.insertion_finder.find_insertion_candidates(
                network=self.network,
                reasons=reasons,
                layer_health_summary=layer_health_summary
            )
            
            if not candidates:
                result['warnings'].append("改进的插入查找器也未找到合适的插入位置")
                self.execution_statistics['no_candidates_found'] += 1
                return result
            
            # 选择最佳候选
            best_candidate = candidates[0]  # 已按得分排序
            
            if self.enable_detailed_logging:
                print(f"    🎯 选择最佳候选: 位置 {best_candidate.position}")
                print(f"       得分: {best_candidate.score:.3f}")
                print(f"       兼容性: {best_candidate.compatibility_level}")
                print(f"       层类型: {best_candidate.layer_type}")
            
            # 执行插入
            success = self._execute_candidate_insertion(best_candidate, optimizer=None)
            
            if success:
                result['success'] = True
                result['actions'].append(
                    f"在位置{best_candidate.position}插入新层: {best_candidate.layer_type} "
                    f"(得分: {best_candidate.score:.3f}, 兼容性: {best_candidate.compatibility_level})"
                )
                result['network_changes'] = True  # 添加缺失的键
                result['debug_info'] = {
                    'insertion_candidate': best_candidate,
                    'total_candidates': len(candidates),
                    'finder_statistics': self.insertion_finder.get_statistics()
                }
            else:
                result['warnings'].append(f"最佳候选插入失败: 位置{best_candidate.position}")
                # 尝试次优候选
                if len(candidates) > 1:
                    for candidate in candidates[1:3]:  # 尝试最多2个次优候选
                        if self.enable_detailed_logging:
                            print(f"    🔄 尝试次优候选: 位置 {candidate.position} (得分: {candidate.score:.3f})")
                        
                        if self._execute_candidate_insertion(candidate):
                            result['success'] = True
                            result['actions'].append(
                                f"在位置{candidate.position}插入新层: {candidate.layer_type} "
                                f"(次优候选, 得分: {candidate.score:.3f})"
                            )
                            result['network_changes'] = True  # 添加缺失的键
                            break
        
        except Exception as e:
            result['warnings'].append(f"插入过程出现异常: {str(e)}")
            self.execution_statistics['execution_errors'] += 1
            if self.enable_detailed_logging:
                import traceback
                print(f"    💥 插入异常详情:\n{traceback.format_exc()}")
        
        return result
    
    def _execute_candidate_insertion(self, candidate: InsertionCandidate, optimizer: Optional[torch.optim.Optimizer] = None) -> bool:
        """执行候选插入"""
        try:
            # 创建新层
            new_layer = self._create_layer_from_config(candidate.layer_config)
            
            if new_layer is None:
                if self.enable_detailed_logging:
                    print(f"        ❌ 无法创建新层: {candidate.layer_config}")
                return False
            
            # 插入到网络中
            success = self._insert_layer_into_network(candidate.position, new_layer)
            
            if success:
                if self.enable_detailed_logging:
                    print(f"        Successfully inserted new layer: {type(new_layer).__name__}")
                    if hasattr(new_layer, 'in_features') and hasattr(new_layer, 'out_features'):
                        print(f"           维度: {new_layer.in_features} -> {new_layer.out_features}")
                    elif hasattr(new_layer, 'in_channels') and hasattr(new_layer, 'out_channels'):
                        print(f"           通道: {new_layer.in_channels} -> {new_layer.out_channels}")
                
                # 如果有优化器，更新优化器状态
                if optimizer is not None:
                    self._update_optimizer_for_new_layer(optimizer, new_layer)
                
                return True
            else:
                if self.enable_detailed_logging:
                    print(f"        ❌ 网络插入失败")
                return False
                
        except Exception as e:
            if self.enable_detailed_logging:
                print(f"        💥 候选插入异常: {str(e)}")
            return False
    
    def _create_layer_from_config(self, config: Dict[str, Any]) -> Optional[nn.Module]:
        """根据配置创建新层"""
        try:
            layer_type = config.get('layer_type', 'LifeLinear')
            
            if layer_type == 'LifeLinear':
                return LifeLinear(
                    in_features=config.get('in_features', 128),
                    out_features=config.get('out_features', 128),
                    bias=config.get('bias', True),
                    life_init=config.get('life_init', 3.0)
                )
            
            elif layer_type == 'LifeConv2d':
                return LifeConv2d(
                    in_channels=config.get('in_channels', 64),
                    out_channels=config.get('out_channels', 64),
                    kernel_size=config.get('kernel_size', 3),
                    padding=config.get('padding', 1),
                    bias=config.get('bias', True),
                    life_init=config.get('life_init', 3.0)
                )
            
            else:
                if self.enable_detailed_logging:
                    print(f"        Unknown layer type: {layer_type}")
                return None
                
        except Exception as e:
            if self.enable_detailed_logging:
                print(f"        💥 层创建异常: {str(e)}")
            return None
    
    def _insert_layer_into_network(self, position: int, new_layer: nn.Module) -> bool:
        """将新层插入到网络中"""
        try:
            # 确保新层在正确的设备上
            device = next(self.network.parameters()).device
            new_layer = new_layer.to(device)
            
            if hasattr(self.network, 'layers'):
                # 处理LifeSequential等有layers属性的网络
                self.network.layers.insert(position, new_layer)
                return True
            
            elif hasattr(self.network, '_modules'):
                # 处理标准PyTorch Sequential
                modules_list = list(self.network._modules.items())
                modules_list.insert(position, (f'inserted_layer_{int(time.time())}', new_layer))
                
                # 重建Sequential
                self.network._modules.clear()
                for name, module in modules_list:
                    self.network._modules[name] = module
                
                return True
            
            else:
                if self.enable_detailed_logging:
                    print(f"        Unsupported network type: {type(self.network).__name__}")
                return False
                
        except Exception as e:
            if self.enable_detailed_logging:
                print(f"        💥 网络插入异常: {str(e)}")
            return False
    
    def _attempt_fallback_strategies(self, 
                                   reasons: List[str],
                                   layer_health_summary: Dict[int, Dict[str, float]]) -> Dict[str, Any]:
        """尝试备用策略"""
        result = {
            'actions': [],
            'success': False,
            'warnings': [],
            'debug_info': {'fallback_used': True},
            'network_changes': False  # 默认值
        }
        
        if self.enable_detailed_logging:
            print(f"    🆘 启动备用插入策略...")
        
        for strategy_name in self.fallback_strategies:
            if self.enable_detailed_logging:
                print(f"       尝试策略: {strategy_name}")
            
            strategy_result = self._execute_fallback_strategy(strategy_name, reasons, layer_health_summary)
            
            if strategy_result:
                result['success'] = True
                result['actions'].append(f"备用策略成功: {strategy_name}")
                result['network_changes'] = True  # 添加缺失的键
                result['debug_info']['successful_strategy'] = strategy_name
                
                if self.enable_detailed_logging:
                    print(f"       Fallback strategy successful: {strategy_name}")
                break
            else:
                if self.enable_detailed_logging:
                    print(f"       ❌ 备用策略失败: {strategy_name}")
        
        if not result['success']:
            result['warnings'].append("所有备用策略都失败了")
        
        return result
    
    def _execute_fallback_strategy(self, strategy_name: str, reasons: List[str], layer_health_summary: Dict[int, Dict[str, float]]) -> bool:
        """执行具体的备用策略"""
        try:
            if strategy_name == 'force_middle_insertion':
                return self._force_middle_insertion()
            
            elif strategy_name == 'adaptive_dimension_match':
                return self._adaptive_dimension_match()
            
            elif strategy_name == 'minimal_layer_insertion':
                return self._minimal_layer_insertion()
            
            else:
                return False
                
        except Exception as e:
            if self.enable_detailed_logging:
                print(f"           💥 备用策略异常: {str(e)}")
            return False
    
    def _force_middle_insertion(self) -> bool:
        """强制在网络中间插入一个智能选择的层"""
        try:
            layers = self._get_network_layers()
            if len(layers) < 2:
                return False
            
            # 检查深度限制 - 备用策略也必须遵循深度限制
            if len(layers) >= 10:  # 降低深度限制，促进删除
                if self.enable_detailed_logging:
                    print(f"           ❌ 备用策略也受深度限制: {len(layers)} >= 10")
                return False
            
            # 选择中间位置
            middle_position = len(layers) // 2
            
            # 获取相邻层用于智能类型选择
            prev_layer = layers[middle_position - 1] if middle_position > 0 else None
            next_layer = layers[middle_position] if middle_position < len(layers) else None
            
            if prev_layer is None or next_layer is None:
                return False
            
            # 使用智能层类型选择
            _, _, suggested_layer_type = self.insertion_finder._assess_layer_compatibility(prev_layer, next_layer)
            
            # 根据智能选择的类型创建层
            if suggested_layer_type == "LifeConv2d":
                # 创建卷积层
                if hasattr(prev_layer, 'out_channels'):
                    in_channels = prev_layer.out_channels
                elif hasattr(next_layer, 'in_channels'):
                    in_channels = next_layer.in_channels
                else:
                    in_channels = 64  # 默认值
                
                simple_layer = LifeConv2d(
                    in_channels=in_channels,
                    out_channels=in_channels,
                    kernel_size=3,
                    padding=1,
                    bias=True,
                    life_init=3.0
                )
            else:  # LifeLinear
                # 创建全连接层
                if hasattr(prev_layer, 'out_features'):
                    in_features = prev_layer.out_features
                elif hasattr(next_layer, 'in_features'):
                    in_features = next_layer.in_features
                else:
                    in_features = 256  # 安全的默认值
                
                simple_layer = LifeLinear(
                    in_features=in_features, 
                    out_features=in_features, 
                    bias=True, 
                    life_init=3.0
                )
            
            # 确保新层在正确的设备上
            try:
                device = next(self.network.parameters()).device
                simple_layer = simple_layer.to(device)
            except:
                pass  # 如果设备获取失败，忽略
            
            return self._insert_layer_into_network(middle_position, simple_layer)
            
        except Exception:
            return False
    
    def _adaptive_dimension_match(self) -> bool:
        """智能自适应维度匹配插入"""
        try:
            layers = self._get_network_layers()
            
            # 检查深度限制
            if len(layers) >= 20:
                if self.enable_detailed_logging:
                    print(f"           ❌ 自适应维度匹配受深度限制: {len(layers)} >= 20")
                return False
            
            # 寻找第一个生命层对
            for i in range(len(layers) - 1):
                if isinstance(layers[i], (LifeLinear, LifeConv2d)) and isinstance(layers[i + 1], (LifeLinear, LifeConv2d)):
                    # 使用智能层类型选择
                    _, _, suggested_layer_type = self.insertion_finder._assess_layer_compatibility(layers[i], layers[i + 1])
                    
                    if suggested_layer_type == "LifeConv2d":
                        # 创建卷积层
                        if hasattr(layers[i], 'out_channels') and hasattr(layers[i + 1], 'in_channels'):
                            new_layer = LifeConv2d(
                                in_channels=layers[i].out_channels,
                                out_channels=layers[i + 1].in_channels,
                                kernel_size=3,
                                padding=1,
                                bias=True,
                                life_init=3.0
                            )
                        else:
                            continue  # 维度不匹配，尝试下一对
                    else:  # LifeLinear
                        # 创建全连接层
                        if hasattr(layers[i], 'out_features') and hasattr(layers[i + 1], 'in_features'):
                            new_layer = LifeLinear(
                                in_features=layers[i].out_features,
                                out_features=layers[i + 1].in_features,
                                bias=True,
                                life_init=3.0
                            )
                        else:
                            continue  # 维度不匹配，尝试下一对
                    
                    # 确保新层在正确的设备上
                    try:
                        device = next(self.network.parameters()).device
                        new_layer = new_layer.to(device)
                    except:
                        pass  # 如果设备获取失败，忽略
                    
                    return self._insert_layer_into_network(i + 1, new_layer)
            
            return False
            
        except Exception:
            return False
    
    def _minimal_layer_insertion(self) -> bool:
        """智能最小层插入"""
        try:
            layers = self._get_network_layers()
            
            # 检查深度限制
            if len(layers) >= 20:
                if self.enable_detailed_logging:
                    print(f"           ❌ 最小层插入受深度限制: {len(layers)} >= 20")
                return False
            
            # 寻找合适的插入位置 - 从后往前找生命层
            for i in range(len(layers) - 1, 0, -1):  # 确保有prev_layer
                if isinstance(layers[i], (LifeLinear, LifeConv2d)):
                    # 获取相邻层进行智能类型选择
                    prev_layer = layers[i - 1] if i > 0 else None
                    next_layer = layers[i] if i < len(layers) else None
                    
                    if prev_layer is None or next_layer is None:
                        continue
                    
                    # 使用智能层类型选择
                    _, _, suggested_layer_type = self.insertion_finder._assess_layer_compatibility(prev_layer, next_layer)
                    
                    if suggested_layer_type == "LifeConv2d":
                        # 创建最小卷积层
                        if hasattr(next_layer, 'in_channels'):
                            in_channels = next_layer.in_channels
                        elif hasattr(prev_layer, 'out_channels'):
                            in_channels = prev_layer.out_channels
                        else:
                            in_channels = 32  # 默认小值
                        
                        new_layer = LifeConv2d(
                            in_channels=in_channels,
                            out_channels=in_channels,
                            kernel_size=1,  # 1x1卷积，最小开销
                            bias=True,
                            life_init=2.0
                        )
                    else:  # LifeLinear
                        # 创建最小全连接层
                        if hasattr(next_layer, 'in_features'):
                            in_features = next_layer.in_features
                        elif hasattr(prev_layer, 'out_features'):
                            in_features = prev_layer.out_features
                        else:
                            in_features = 64  # 默认小值
                        
                        new_layer = LifeLinear(
                            in_features=in_features,
                            out_features=in_features,
                            bias=True,
                            life_init=2.0
                        )
                    
                    # 确保新层在正确的设备上
                    try:
                        device = next(self.network.parameters()).device
                        new_layer = new_layer.to(device)
                    except:
                        pass  # 如果设备获取失败，忽略
                    
                    return self._insert_layer_into_network(i, new_layer)
            
            return False
            
        except Exception:
            return False
    
    def _get_network_layers(self) -> List[nn.Module]:
        """获取网络层列表"""
        if hasattr(self.network, 'layers'):
            return list(self.network.layers)
        else:
            return list(self.network.children())
    
    def _record_successful_insertion(self):
        """记录成功的插入"""
        self.execution_statistics['successful_insertions'] += 1
        self.execution_statistics['last_success_time'] = time.time()
        self.execution_statistics['consecutive_failures'] = 0
    
    def _record_failed_insertion(self):
        """记录失败的插入"""
        self.execution_statistics['failed_insertions'] += 1
        self.execution_statistics['consecutive_failures'] += 1
    
    def _update_optimizer_for_new_layer(self, optimizer: torch.optim.Optimizer, new_layer: nn.Module):
        """为新层更新优化器状态"""
        # 简化实现：添加新层的参数到优化器
        try:
            param_group = {
                'params': list(new_layer.parameters()),
                'lr': optimizer.param_groups[0]['lr'] * 0.5  # 新层使用较小的学习率
            }
            optimizer.add_param_group(param_group)
        except Exception:
            pass  # 忽略优化器更新错误
    
    def get_execution_statistics(self) -> Dict[str, Any]:
        """获取执行统计信息"""
        stats = self.execution_statistics.copy()
        
        # 计算成功率
        if stats['total_attempts'] > 0:
            stats['success_rate'] = stats['successful_insertions'] / stats['total_attempts']
        else:
            stats['success_rate'] = 0.0
        
        # 添加插入查找器统计
        stats['finder_statistics'] = self.insertion_finder.get_statistics()
        
        return stats
    
    def reset_statistics(self):
        """重置统计信息"""
        self.execution_statistics = {
            'total_attempts': 0,
            'successful_insertions': 0,
            'failed_insertions': 0,
            'no_candidates_found': 0,
            'execution_errors': 0,
            'last_success_time': None,
            'consecutive_failures': 0
        }
        self.insertion_finder.reset_statistics()

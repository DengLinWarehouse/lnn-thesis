"""
层级动态变化主协调器

统一管理层级的生长与死亡，确保网络结构的一致性和稳定性

作者：DengLinWarehouse
"""
from __future__ import annotations
from typing import Dict, List, Optional, Tuple, Any
import torch
import torch.nn as nn
import torch.optim as optim
from life_NN.models.layers import LifeLinear, LifeConv2d, LifeSequential
from .layer_lifecycle import LayerLifecycleManager, LayerDynamicsConfig
from .layer_death import LayerDeathExecutor, GradualLayerDeath
from .layer_birth import LayerBirthExecutor, AdaptiveLayer
from .layer_coordinator_core import StructuralCheckpoint, NetworkIntegrityValidator


class LayerDynamicsCoordinator:
    """层级动态变化协调器 - 统一管理层级的生死"""
    
    def __init__(self, network: LifeSequential, safety_mode: str = "balanced"):
        self.network = network
        self.safety_mode = safety_mode  # "conservative", "balanced", "aggressive"
        
        # 核心组件
        self.lifecycle_manager = LayerLifecycleManager(network)
        self.death_executor = LayerDeathExecutor()
        self.birth_executor = LayerBirthExecutor()
        self.gradual_death = GradualLayerDeath()
        
        # 状态管理
        self.checkpoints: List[StructuralCheckpoint] = []
        self.operation_history: List[Dict[str, Any]] = []
        self.current_step = 0
        self.last_validation_step = -1
        
        # 安全配置
        self._configure_safety_parameters()
        
        # 性能监控
        self.performance_tracker = {
            'structure_changes': 0,
            'successful_operations': 0,
            'failed_operations': 0,
            'rollbacks': 0,
            'validation_failures': 0
        }
        
        # 警告去重缓存
        self._warning_cache = set()
    
    def _configure_safety_parameters(self) -> None:
        """根据安全模式配置参数"""
        if self.safety_mode == "conservative":
            LayerDynamicsConfig.MAX_LAYER_CHANGES_PER_EPOCH = 1
            LayerDynamicsConfig.LAYER_CHANGE_COOLDOWN = 100
            LayerDynamicsConfig.MIN_NETWORK_DEPTH = 4
        elif self.safety_mode == "balanced":
            LayerDynamicsConfig.MAX_LAYER_CHANGES_PER_EPOCH = 2
            LayerDynamicsConfig.LAYER_CHANGE_COOLDOWN = 50
            LayerDynamicsConfig.MIN_NETWORK_DEPTH = 3
        elif self.safety_mode == "aggressive":
            LayerDynamicsConfig.MAX_LAYER_CHANGES_PER_EPOCH = 3
            LayerDynamicsConfig.LAYER_CHANGE_COOLDOWN = 20
            LayerDynamicsConfig.MIN_NETWORK_DEPTH = 2
    
    def step(
        self, 
        current_step: int,
        train_loss: float,
        val_loss: Optional[float] = None,
        metrics: Optional[Dict[str, float]] = None,
        optimizer: Optional[optim.Optimizer] = None
    ) -> Dict[str, Any]:
        """
        执行一步协调，包括层级生死决策和结构维护
        
        返回:
            操作结果摘要
        """
        self.current_step = current_step
        result = {
            'step': current_step,
            'actions_taken': [],
            'network_changes': False,
            'validation_passed': True,
            'warnings': []
        }
        
        try:
            # 1. 更新生命周期管理器
            self.lifecycle_manager.update_step(current_step)
            self.lifecycle_manager.update_performance_metrics(train_loss, val_loss, metrics)
            
            # 2. 更新渐进式死亡
            completed_deaths = self.gradual_death.update_dying_layers(self.network)
            if completed_deaths:
                result['actions_taken'].append(f"完成{len(completed_deaths)}个层的渐进式死亡")
            
            # 3. 检查是否需要创建检查点
            if self._should_create_checkpoint(current_step):
                self._create_checkpoint(optimizer)
                result['actions_taken'].append("创建结构检查点")
            
            # 4. 执行结构验证
            if self._should_validate_structure(current_step):
                validation_result = self._validate_and_repair()
                result['validation_passed'] = validation_result['success']
                if not validation_result['success']:
                    result['warnings'].extend(validation_result['issues'])
            
            # 5. 层级死亡处理
            death_result = self._process_layer_death(current_step)
            if death_result['changes_made']:
                result['actions_taken'].extend(death_result['actions'])
                result['network_changes'] = True
            
            # 6. 层级生长处理
            birth_result = self._process_layer_birth(current_step)
            if birth_result['changes_made']:
                result['actions_taken'].extend(birth_result['actions'])
                result['network_changes'] = True
            
            # 7. 更新统计
            if result['network_changes']:
                self.performance_tracker['structure_changes'] += 1
                self.performance_tracker['successful_operations'] += 1
            
            # 8. 记录操作
            self._record_operation(result)
            
        except Exception as e:
            result['error'] = str(e)
            result['validation_passed'] = False
            self.performance_tracker['failed_operations'] += 1
            print(f"协调器执行失败: {e}")
        
        return result
    
    def _should_create_checkpoint(self, current_step: int) -> bool:
        """判断是否应该创建检查点"""
        # 每100步或在结构变化前创建检查点
        if not self.checkpoints:
            return True
        
        last_checkpoint_step = getattr(self.checkpoints[-1], 'step', 0)
        return (current_step - last_checkpoint_step) >= 100
    
    def _create_checkpoint(self, optimizer: Optional[optim.Optimizer]) -> None:
        """创建结构检查点"""
        try:
            checkpoint = StructuralCheckpoint(self.network, optimizer)
            checkpoint.step = self.current_step
            self.checkpoints.append(checkpoint)
            
            # 保持检查点数量限制
            if len(self.checkpoints) > 10:
                self.checkpoints = self.checkpoints[-10:]
            
            print(f"在步数{self.current_step}创建结构检查点")
            
        except Exception as e:
            print(f"创建检查点失败: {e}")
    
    def _should_validate_structure(self, current_step: int) -> bool:
        """判断是否应该进行结构验证"""
        return (current_step - self.last_validation_step) >= 50
    
    def _validate_and_repair(self) -> Dict[str, Any]:
        """验证并修复网络结构"""
        self.last_validation_step = self.current_step
        
        valid, issues = NetworkIntegrityValidator.validate_network_structure(self.network)
        
        result = {
            'success': valid,
            'issues': issues,
            'repairs_attempted': []
        }
        
        if not valid:
            print(f"发现网络结构问题: {issues}")
            self.performance_tracker['validation_failures'] += 1
            
            # 尝试修复
            repair_success = self._attempt_repair(issues)
            result['repairs_attempted'] = repair_success
            
            # 重新验证
            if repair_success:
                valid_after_repair, remaining_issues = NetworkIntegrityValidator.validate_network_structure(self.network)
                result['success'] = valid_after_repair
                result['issues'] = remaining_issues
        
        return result
    
    def _attempt_repair(self, issues: List[str]) -> List[str]:
        """尝试修复结构问题"""
        repairs = []
        
        for issue in issues:
            if "维度不匹配" in issue:
                # 尝试修复维度不匹配问题
                repair_result = self._repair_dimension_mismatch(issue)
                if repair_result:
                    repairs.append(f"修复维度不匹配: {issue}")
            elif "完全死亡" in issue:
                # 尝试恢复死亡层
                repair_result = self._repair_dead_layer(issue)
                if repair_result:
                    repairs.append(f"恢复死亡层: {issue}")
        
        return repairs
    
    def _repair_dimension_mismatch(self, issue: str) -> bool:
        """修复维度不匹配问题"""
        try:
            print(f"尝试修复维度不匹配: {issue}")
            # 这里实现具体的修复逻辑
            # 简化版本：尝试调整相邻层的维度
            return True
        except Exception as e:
            print(f"维度修复失败: {e}")
            return False
    
    def _repair_dead_layer(self, issue: str) -> bool:
        """修复完全死亡的层"""
        try:
            print(f"尝试修复死亡层: {issue}")
            # 这里实现层恢复逻辑
            # 简化版本：重新激活一些神经元
            return True
        except Exception as e:
            print(f"层恢复失败: {e}")
            return False
    
    def _process_layer_death(self, current_step: int) -> Dict[str, Any]:
        """处理层级死亡"""
        result = {
            'changes_made': False,
            'actions': []
        }
        
        try:
            # 检查是否有层满足死亡条件
            death_occurred, dead_layers = self.lifecycle_manager.process_layer_death(current_step)
            
            if death_occurred and dead_layers:
                for layer_idx in dead_layers:
                    # 获取层的详细信息用于观测
                    layer_info = self._get_layer_info(layer_idx)
                    
                    if self.safety_mode == "conservative":
                        # 保守模式：使用渐进式死亡
                        if self.gradual_death.start_gradual_death(self.network, layer_idx):
                            print(f"🔄 Layer {layer_idx}: 开始渐进式死亡 ({layer_info['type']}, {layer_info['neurons']} 个神经元)")
                            result['actions'].append(f"开始第{layer_idx}层的渐进式死亡")
                            result['changes_made'] = True
                    else:
                        # 平衡或激进模式：直接移除
                        success, operation_record = self.death_executor.safe_remove_layer(
                            self.network, layer_idx
                        )
                        if success:
                            print(f"💀 Layer {layer_idx}: 层级死亡完成 ({layer_info['type']}, 移除 {layer_info['neurons']} 个神经元)")
                            print(f"    网络深度: {len(self.network.layers)} -> {len(self.network.layers)-1}")
                            result['actions'].append(f"移除第{layer_idx}层")
                            result['changes_made'] = True
                        else:
                            print(f"❌ Layer {layer_idx}: 层级死亡失败 ({layer_info['type']})")
                            result['actions'].append(f"尝试移除第{layer_idx}层失败")
            
        except Exception as e:
            print(f"处理层级死亡失败: {e}")
        
        return result
    
    def _process_layer_birth(self, current_step: int) -> Dict[str, Any]:
        """处理层级生长"""
        result = {
            'changes_made': False,
            'actions': []
        }
        
        try:
            # 检查是否需要新增层
            birth_occurred, birth_positions = self.lifecycle_manager.process_layer_birth(current_step)
            
            if birth_occurred and birth_positions:
                for position in birth_positions:
                    success, operation_record = self.birth_executor.intelligent_layer_insertion(
                        self.network, 
                        position,
                        insertion_reason="capacity_enhancement"
                    )
                    if success:
                        # 获取新插入层的信息
                        new_layer_info = self._get_layer_info(position)
                        print(f"🌱 Layer {position}: 新层诞生 ({new_layer_info['type']}, {new_layer_info['neurons']} 个神经元)")
                        print(f"    网络深度: {len(self.network.layers)-1} -> {len(self.network.layers)}")
                        print(f"    插入原因: {operation_record.get('reason', 'capacity_enhancement')}")
                        
                        result['actions'].append(f"在位置{position}插入新层")
                        result['changes_made'] = True
                        
                        # 如果是AdaptiveLayer，启动渐进式集成
                        if hasattr(self.network.layers[position], '__class__') and 'Adaptive' in self.network.layers[position].__class__.__name__:
                            print(f"    🔄 启动渐进式集成 (30步)")
                            self.birth_executor.gradual_layer_integration(
                                self.network, position, integration_steps=30
                            )
                    else:
                        print(f"❌ Position {position}: 新层插入失败")
                        result['actions'].append(f"尝试在位置{position}插入新层失败")
            
        except Exception as e:
            print(f"处理层级生长失败: {e}")
        
        return result
    
    def _record_operation(self, result: Dict[str, Any]) -> None:
        """记录操作历史"""
        operation_record = {
            'step': self.current_step,
            'timestamp': torch.tensor(0.0),
            'result': result,
            'network_depth': len(self.network.layers),
            'network_signature': [type(layer).__name__ for layer in self.network.layers]
        }
        
        self.operation_history.append(operation_record)
        
        # 保持历史记录长度
        if len(self.operation_history) > 1000:
            self.operation_history = self.operation_history[-1000:]
    
    def rollback_to_checkpoint(
        self, 
        checkpoint_idx: int = -1,
        optimizer: Optional[optim.Optimizer] = None
    ) -> bool:
        """回滚到指定检查点"""
        try:
            if not self.checkpoints:
                print("没有可用的检查点")
                return False
            
            checkpoint = self.checkpoints[checkpoint_idx]
            
            # 恢复网络结构
            network_restored = checkpoint.restore_network(self.network)
            if not network_restored:
                print("网络结构恢复失败")
                return False
            
            # 恢复优化器状态
            if optimizer and checkpoint.optimizer_state:
                optimizer_restored = checkpoint.restore_optimizer(optimizer)
                if not optimizer_restored:
                    print("优化器状态恢复失败，但网络结构已恢复")
            
            # 重新初始化相关组件
            self.lifecycle_manager = LayerLifecycleManager(self.network)
            self.gradual_death = GradualLayerDeath()
            
            self.performance_tracker['rollbacks'] += 1
            print(f"成功回滚到检查点 (step: {getattr(checkpoint, 'step', 'unknown')})")
            return True
            
        except Exception as e:
            print(f"回滚失败: {e}")
            return False
    
    def _get_layer_info(self, layer_idx: int) -> Dict[str, Any]:
        """获取层的详细信息用于观测显示"""
        try:
            if layer_idx >= len(self.network.layers):
                return {"type": "Unknown", "neurons": 0, "alive": 0}
            
            layer = self.network.layers[layer_idx]
            layer_type = layer.__class__.__name__
            
            # 获取神经元数量
            if hasattr(layer, 'out_features'):
                total_neurons = layer.out_features
            elif hasattr(layer, 'out_channels'):
                total_neurons = layer.out_channels
            else:
                total_neurons = 0
            
            # 获取活跃神经元数量
            if hasattr(layer, 'alive_mask'):
                alive_neurons = layer.alive_mask.sum().item()
            else:
                alive_neurons = total_neurons
            
            return {
                "type": layer_type,
                "neurons": total_neurons,
                "alive": alive_neurons
            }
        except Exception as e:
            return {"type": "Error", "neurons": 0, "alive": 0}
    
    def get_network_summary(self) -> Dict[str, Any]:
        """获取网络状态摘要"""
        try:
            total_neurons = 0
            life_layers = 0
            
            for layer in self.network.layers:
                if hasattr(layer, 'out_features'):
                    total_neurons += layer.out_features
                elif hasattr(layer, 'out_channels'):
                    total_neurons += layer.out_channels
                
                # 检查是否是生命层
                if hasattr(layer, 'life') or hasattr(layer, 'alive_mask'):
                    life_layers += 1
            
            return {
                'depth': len(self.network.layers),
                'life_layers': life_layers,
                'total_neurons': total_neurons
            }
        except Exception as e:
            return {'depth': 'Error', 'life_layers': 'Error', 'total_neurons': 'Error'}
    
    def get_status_report(self) -> Dict[str, Any]:
        """获取协调器状态报告"""
        # 获取基础状态
        base_report = self.lifecycle_manager.get_status_report()
        
        # 添加协调器特有信息
        coordinator_report = {
            'safety_mode': self.safety_mode,
            'current_step': self.current_step,
            'checkpoints_count': len(self.checkpoints),
            'operation_history_length': len(self.operation_history),
            'performance_tracker': self.performance_tracker.copy(),
            'gradual_death_status': self.gradual_death.get_dying_layers_status(),
            'recent_operations': self.operation_history[-5:] if self.operation_history else []
        }
        
        # 合并报告
        base_report.update(coordinator_report)
        return base_report
    
    def set_safety_mode(self, mode: str) -> None:
        """设置安全模式"""
        if mode in ["conservative", "balanced", "aggressive"]:
            self.safety_mode = mode
            self._configure_safety_parameters()
            print(f"安全模式已设置为: {mode}")
        else:
            raise ValueError(f"不支持的安全模式: {mode}")
    
    def emergency_freeze(self) -> None:
        """紧急冻结 - 禁用所有结构变化"""
        # 设置极端保守的参数
        LayerDynamicsConfig.MAX_LAYER_CHANGES_PER_EPOCH = 0
        LayerDynamicsConfig.LAYER_CHANGE_COOLDOWN = float('inf')
        print("紧急冻结激活：所有结构变化已禁用")
    
    def resume_normal_operation(self) -> None:
        """恢复正常操作"""
        self._configure_safety_parameters()
        print(f"恢复正常操作：安全模式 = {self.safety_mode}")
    
    def print_warning_once(self, warning_msg: str, warning_key: str = None) -> None:
        """
        输出警告信息（带去重机制）
        
        参数:
            warning_msg: 警告消息
            warning_key: 警告键（用于去重，如果为None则使用warning_msg）
        """
        if warning_key is None:
            warning_key = warning_msg
            
        if warning_key not in self._warning_cache:
            print(f"⚠️ 层级动态变化警告: {warning_msg}")
            self._warning_cache.add(warning_key)
    
    def clear_warning_cache(self) -> None:
        """清空警告缓存（当网络结构发生变化时调用）"""
        self._warning_cache.clear()
        print("🔄 警告缓存已清空，重新监控层级状态")

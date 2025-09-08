"""
层级动态变化数据收集工具

统一收集层级动态变化相关的训练数据，用于日志记录和分析

作者：DengLinWarehouse
"""
from typing import Dict, Any, Optional


def collect_layer_dynamics_stats(train_obj: Any) -> Dict[str, Any]:
    """
    收集层级动态变化统计信息
    
    参数:
        train_obj: 训练对象（通常是train函数的局部变量）
    
    返回:
        包含层级动态变化统计的字典
    """
    layer_dynamics_stats = {}
    
    # 如果启用了层级动态变化，收集相关统计
    if hasattr(train_obj, '_layer_coordinator') and train_obj._layer_coordinator is not None:
        coordinator_status = train_obj._layer_coordinator.get_status_report()
        
        # 基本状态信息
        layer_dynamics_stats["enabled"] = True
        layer_dynamics_stats["safety_mode"] = coordinator_status.get("safety_mode", "unknown")
        layer_dynamics_stats["network_depth"] = coordinator_status.get("network_depth", 0)
        layer_dynamics_stats["life_layers_count"] = coordinator_status.get("life_layers_count", 0)
        layer_dynamics_stats["structure_changes"] = coordinator_status.get("performance_tracker", {}).get("structure_changes", 0)
        layer_dynamics_stats["successful_operations"] = coordinator_status.get("performance_tracker", {}).get("successful_operations", 0)
        layer_dynamics_stats["failed_operations"] = coordinator_status.get("performance_tracker", {}).get("failed_operations", 0)
        layer_dynamics_stats["rollbacks"] = coordinator_status.get("performance_tracker", {}).get("rollbacks", 0)
        layer_dynamics_stats["validation_failures"] = coordinator_status.get("performance_tracker", {}).get("validation_failures", 0)
        
        # 检查点和操作历史
        layer_dynamics_stats["checkpoints_count"] = coordinator_status.get("checkpoints_count", 0)
        layer_dynamics_stats["operation_history_length"] = coordinator_status.get("operation_history_length", 0)
        
        # 渐进式死亡状态
        gradual_death_status = coordinator_status.get("gradual_death_status", {})
        layer_dynamics_stats["dying_layers_count"] = len(gradual_death_status)
        if gradual_death_status:
            layer_dynamics_stats["dying_layers_progress"] = {
                str(layer_idx): status["progress"] for layer_idx, status in gradual_death_status.items()
            }
        
        # 检测策略类型
        strategy_type = getattr(train_obj, '_strategy_type', 'unknown')
        layer_dynamics_stats["strategy_type"] = strategy_type
        
        # 增强策略特有信息
        enhanced_features = coordinator_status.get("enhanced_features", {})
        if enhanced_features.get("five_dimensional_evaluation", False):
            layer_dynamics_stats["enhanced_strategy"] = True
            layer_dynamics_stats["adjustment_phase"] = coordinator_status.get("adjustment_phase", "unknown")
            layer_dynamics_stats["complexity_level"] = coordinator_status.get("complexity_level", "unknown")
            layer_dynamics_stats["overall_complexity"] = coordinator_status.get("overall_complexity", 0.5)
        else:
            layer_dynamics_stats["enhanced_strategy"] = False
        
        # 层级状态详情
        layer_status = coordinator_status.get("layer_status", {})
        if layer_status:
            layer_dynamics_stats["layer_life_values"] = {}
            layer_dynamics_stats["layer_activity_values"] = {}
            
            # 增强策略的五维健康评估
            if enhanced_features.get("five_dimensional_evaluation", False):
                layer_dynamics_stats["layer_health_five_dimensional"] = {}
                for layer_name, status in layer_status.items():
                    layer_dynamics_stats["layer_health_five_dimensional"][layer_name] = {
                        "overall_health": status.get("overall_health", 0.5),
                        "activity_health": status.get("activity_health", 0.5),
                        "info_flow_health": status.get("info_flow_health", 0.5),
                        "gradient_health": status.get("gradient_health", 0.5),
                        "stability_health": status.get("stability_health", 0.5),
                        "generalization_health": status.get("generalization_health", 0.5)
                    }
            for layer_key, status in layer_status.items():
                layer_dynamics_stats["layer_life_values"][layer_key] = status.get("life_value", 0.0)
                layer_dynamics_stats["layer_activity_values"][layer_key] = status.get("activity", 0.0)
    
    # 如果启用了安全管理器，收集安全统计
    if hasattr(train_obj, '_safety_manager') and train_obj._safety_manager is not None:
        safety_status = train_obj._safety_manager.get_safety_status()
        
        layer_dynamics_stats["safety_enabled"] = safety_status.get("safety_enabled", False)
        layer_dynamics_stats["emergency_active"] = safety_status.get("emergency_active", False)
        layer_dynamics_stats["performance_degradation"] = safety_status.get("performance_degradation", False)
        layer_dynamics_stats["stability_score"] = safety_status.get("stability_score", 1.0)
        layer_dynamics_stats["consecutive_degradations"] = safety_status.get("consecutive_degradations", 0)
        layer_dynamics_stats["recent_changes"] = safety_status.get("recent_changes", 0)
        layer_dynamics_stats["emergency_history_count"] = safety_status.get("emergency_history_count", 0)
        
        # 性能退化详情
        degradation_info = safety_status.get("degradation_info")
        if degradation_info:
            layer_dynamics_stats["degradation_severity"] = degradation_info.get("severity", "none")
            layer_dynamics_stats["loss_degradation"] = degradation_info.get("loss_degradation", False)
            layer_dynamics_stats["accuracy_degradation"] = degradation_info.get("accuracy_degradation", False)
            layer_dynamics_stats["gradient_anomaly"] = degradation_info.get("gradient_anomaly", False)
    
    # 如果没有启用层级动态变化
    if not layer_dynamics_stats:
        layer_dynamics_stats["enabled"] = False
        layer_dynamics_stats["reason"] = "layer_dynamics_not_initialized"
    
    return layer_dynamics_stats


def add_layer_dynamics_integration(
    train_obj: Any,
    model: Any,
    cfg: Dict[str, Any],
    global_step: int,
    surgery_warmup_epochs: int,
    epoch: int,
    loss: float,
    stats: Any,
    optimizer: Any
) -> None:
    """
    添加层级动态变化集成到训练循环中
    
    参数:
        train_obj: 训练对象
        model: 模型
        cfg: 配置字典
        global_step: 全局步数
        surgery_warmup_epochs: 手术预热轮数
        epoch: 当前轮数
        loss: 当前损失
        stats: 统计对象
        optimizer: 优化器
    """
    # 检查是否需要初始化层级动态协调器
    if (epoch + 1) > surgery_warmup_epochs:
        # 获取生命网络层
        life_network = None
        if hasattr(model, '__len__') and len(model) > 1:
            # 多层模型（如CIFAR100, PTB）
            from life_NN.models.layers import LifeSequential
            if isinstance(model[1], LifeSequential):
                life_network = model[1]
        elif hasattr(model, 'net'):
            # 单层模型（如CreditCard）
            from life_NN.models.layers import LifeSequential
            if isinstance(model.net, LifeSequential):
                life_network = model.net
        
        if life_network is not None:
            # 初始化层级动态协调器（如果还没有初始化）
            if not hasattr(train_obj, '_layer_coordinator'):
                from life_NN.utils.surgery import create_layer_dynamics_system
                
                # 根据配置确定安全模式
                safety_mode = cfg.get("lnn", {}).get("layer_dynamics", {}).get("safety_mode", "balanced")
                enable_layer_dynamics = cfg.get("lnn", {}).get("layer_dynamics", {}).get("enabled", True)
                enable_safety = cfg.get("lnn", {}).get("layer_dynamics", {}).get("enable_safety", True)
                
                if enable_layer_dynamics:
                    train_obj._layer_coordinator, train_obj._safety_manager = create_layer_dynamics_system(
                        life_network, safety_mode=safety_mode, enable_safety=enable_safety
                    )
                    print(f"✨ 层级动态变化系统已启用 (模式: {safety_mode}, 安全: {enable_safety})")
                else:
                    train_obj._layer_coordinator = None
                    train_obj._safety_manager = None
            
            # 执行层级动态变化协调
            if hasattr(train_obj, '_layer_coordinator') and train_obj._layer_coordinator is not None:
                # 计算验证损失（简化为训练损失）
                val_loss = loss
                
                # 收集训练指标
                training_metrics = {
                    'step_time_ms': stats.ms,
                    'throughput_per_s': getattr(stats, 'throughput', 0.0),
                    'max_cuda_mem_bytes': int(stats.max_cuda_mem)
                }
                
                # 执行协调步骤
                coord_result = train_obj._layer_coordinator.step(
                    current_step=global_step,
                    train_loss=loss,
                    val_loss=val_loss,
                    metrics=training_metrics,
                    optimizer=optimizer
                )
                
                # 处理协调结果
                if coord_result.get('network_changes', False):
                    print(f"🔄 Step {global_step}: 网络结构发生变化")
                    for action in coord_result.get('actions_taken', []):
                        print(f"    {action}")
                
                # 记录警告和错误
                if coord_result.get('warnings'):
                    for warning in coord_result['warnings']:
                        print(f"⚠️ 层级动态变化警告: {warning}")
                
                if not coord_result.get('validation_passed', True):
                    print(f"❌ 层级动态变化验证失败")

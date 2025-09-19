# 📚 生命神经网络深度调整功能 API 文档

> **版本**: v2.1  
> **更新日期**: 2025年1月  
> **模块**: `life_NN.utils.surgery.enhanced_depth_adjustment`
> **说明**: 本文档描述LNN技术的深度调整功能组件，非独立技术

---

## 📋 API 概览

LNN技术的深度调整功能模块提供了5个核心类和多个便捷函数：

```python
from life_NN.utils.surgery.enhanced_depth_adjustment import (
    EnhancedLayerHealthEvaluator,    # 多维度层级健康评估器
    AdaptiveLayerInsertion,          # 智能层级插入策略
    ProgressiveDepthAdjustment,      # 渐进式深度调整
    TaskComplexityAnalyzer,          # 任务复杂度分析器  
    EnhancedDepthCoordinator,        # 增强深度调整协调器
    AdjustmentPhase,                 # 调整阶段枚举
    TaskComplexity                   # 任务复杂度枚举
)

# 便捷函数
from life_NN.utils.surgery import create_enhanced_depth_coordinator
```

---

## 🎯 核心类详解

### 1. EnhancedDepthCoordinator

LNN深度调整功能的主协调器，统一管理所有功能组件。

#### 构造函数

```python
EnhancedDepthCoordinator(
    network: LifeSequential,                    # 生命神经网络
    task_info: Optional[Dict[str, Any]] = None, # 任务信息
    initial_performance: Optional[Dict[str, float]] = None, # 初始性能
    enable_auto_adaptation: bool = True         # 是否启用自动适应
)
```

**参数说明**:
- `network`: LifeSequential实例，要进行深度调整的网络
- `task_info`: 任务信息字典，包含：
  - `input_shape` (tuple): 输入形状
  - `num_classes` (int): 类别数量
  - `dataset_size` (int): 数据集大小  
  - `data_type` (str): 数据类型 ('image', 'text', 'tabular')
- `initial_performance`: 初始性能字典，包含：
  - `initial_accuracy` (float): 初始准确率
  - `convergence_rate` (float): 收敛速度
  - `baseline_performance` (float): 基线性能
- `enable_auto_adaptation`: 是否启用自动适应功能

#### 核心方法

##### step()

执行一步深度调整协调。

```python
step(
    current_step: int,                           # 当前训练步数
    train_loss: float,                          # 训练损失
    val_loss: Optional[float] = None,           # 验证损失
    metrics: Optional[Dict[str, float]] = None, # 其他指标
    optimizer: Optional[torch.optim.Optimizer] = None # 优化器
) -> Dict[str, Any]
```

**返回值**: 协调结果字典
```python
{
    'step': int,                    # 当前步数
    'actions_taken': List[str],     # 执行的操作列表
    'network_changes': bool,        # 是否发生网络结构变化
    'validation_passed': bool,      # 是否通过验证
    'warnings': List[str],          # 警告信息
    'layer_health_summary': Dict,   # 层级健康摘要
    'adjustment_phase': str         # 当前调整阶段
}
```

##### get_coordinator_status()

获取协调器当前状态。

```python
get_coordinator_status() -> Dict[str, Any]
```

**返回值**:
```python
{
    'current_step': int,            # 当前步数
    'adjustment_phase': str,        # 调整阶段
    'network_depth': int,           # 网络深度
    'total_adjustments': int,       # 总调整次数
    'success_rate': float,          # 成功率
    'complexity_level': str,        # 复杂度等级
    'overall_complexity': float,    # 总体复杂度分数
    'insertion_statistics': Dict,   # 插入统计
    'phase_statistics': Dict        # 阶段统计
}
```

##### get_network_summary()

获取网络摘要信息。

```python
get_network_summary() -> Dict[str, Any]
```

**返回值**:
```python
{
    'depth': int,                   # 总层数
    'life_layers': int,             # 生命层数
    'total_neurons': int,           # 总神经元数
    'adjustment_phase': str         # 调整阶段
}
```

##### reset_coordinator()

重置协调器状态。

```python
reset_coordinator() -> None
```

---

### 2. EnhancedLayerHealthEvaluator

多维度层级健康评估器，从5个维度评估层级状态。

#### 构造函数

```python
EnhancedLayerHealthEvaluator(
    activity_weight: float = 0.3,      # 神经元活跃度权重
    info_flow_weight: float = 0.3,     # 信息传递效率权重
    gradient_weight: float = 0.2,      # 梯度健康权重
    stability_weight: float = 0.1,     # 训练稳定性权重
    generalization_weight: float = 0.1 # 泛化贡献权重
)
```

#### 核心方法

##### evaluate_layer_health()

评估单个层级的健康状况。

```python
evaluate_layer_health(
    layer_idx: int,                              # 层索引
    layer: nn.Module,                           # 神经网络层
    current_performance: Optional[Dict[str, float]] = None # 当前性能
) -> Dict[str, float]
```

**返回值**: 健康指标字典
```python
{
    'activity_health': float,        # 神经元活跃度健康 [0,1]
    'info_flow_health': float,       # 信息传递效率健康 [0,1]
    'gradient_health': float,        # 梯度健康状况 [0,1]
    'stability_health': float,       # 训练稳定性健康 [0,1]
    'generalization_health': float,  # 泛化贡献健康 [0,1]
    'overall_health': float          # 综合健康分数 [0,1]
}
```

##### get_layer_health_trend()

获取层级健康趋势。

```python
get_layer_health_trend(
    layer_idx: int,                    # 层索引
    metric_name: str = 'overall_health' # 指标名称
) -> Optional[float]
```

**返回值**: 趋势值（正值表示改善，负值表示恶化）

---

### 3. AdaptiveLayerInsertion

智能层级插入策略管理器。

#### 构造函数

```python
AdaptiveLayerInsertion()
```

#### 核心方法

##### find_best_insertion_strategy()

寻找最佳的层级插入策略。

```python
find_best_insertion_strategy(
    prev_layer: nn.Module,                      # 前一层
    next_layer: nn.Module,                      # 后一层
    insertion_reasons: List[str],               # 插入原因
    layer_health_scores: Optional[Dict[str, float]] = None # 层级健康分数
) -> Optional[Dict]
```

**插入原因**:
- `'capacity_saturation'`: 容量饱和
- `'gradient_anomaly'`: 梯度异常
- `'overfit_signal'`: 过拟合信号

**返回值**: 插入策略字典
```python
{
    'name': str,                    # 策略名称
    'template': Dict,               # 策略模板
    'score': float                  # 策略得分
}
```

##### get_insertion_statistics()

获取插入统计信息。

```python
get_insertion_statistics() -> Dict[str, Dict]
```

**返回值**:
```python
{
    'strategy_name': {
        'attempts': int,            # 尝试次数
        'reasons': Dict[str, int]   # 各原因的使用次数
    }
}
```

---

### 4. ProgressiveDepthAdjustment

渐进式深度调整策略管理器。

#### 构造函数

```python
ProgressiveDepthAdjustment(
    network,                                    # 神经网络
    initial_phase: AdjustmentPhase = AdjustmentPhase.CONSERVATIVE, # 初始阶段
    enable_auto_progression: bool = True        # 自动阶段升级
)
```

#### 枚举类型

```python
class AdjustmentPhase(Enum):
    CONSERVATIVE = "conservative"    # 保守阶段
    BALANCED = "balanced"           # 平衡阶段
    AGGRESSIVE = "aggressive"       # 激进阶段
```

#### 核心方法

##### update_training_state()

更新训练状态并检查阶段升级。

```python
update_training_state(
    current_step: int,                          # 当前训练步数
    current_performance: float,                 # 当前性能指标
    training_stability: float,                  # 训练稳定性 [0,1]
    additional_metrics: Optional[Dict[str, float]] = None # 额外指标
) -> bool
```

**返回值**: 是否发生了阶段转换

##### get_adjustment_parameters()

获取当前阶段的调整参数。

```python
get_adjustment_parameters() -> Dict[str, Any]
```

**返回值**:
```python
{
    'max_layer_changes_per_epoch': int,     # 每轮最大变化次数
    'layer_change_cooldown': int,           # 层级变化冷却期
    'min_network_depth': int,               # 最小网络深度
    'death_consecutive_periods': int,       # 死亡连续周期数
    'birth_overfit_signal': int,            # 生长过拟合信号
    'insertion_probability': float,         # 插入概率
    'death_threshold_multiplier': float,    # 死亡阈值倍数
    'life_decay_multiplier': float,         # 生命衰减倍数
    'safety_check_intensity': str           # 安全检查强度
}
```

##### force_phase_transition()

强制执行阶段转换。

```python
force_phase_transition(
    target_phase: AdjustmentPhase,  # 目标阶段
    current_step: int              # 当前步数
) -> bool
```

##### should_apply_emergency_brake()

检查是否应该应用紧急制动。

```python
should_apply_emergency_brake() -> bool
```

---

### 5. TaskComplexityAnalyzer

任务复杂度分析器，自动分析任务特征。

#### 构造函数

```python
TaskComplexityAnalyzer()
```

#### 枚举类型

```python
class TaskComplexity(Enum):
    SIMPLE = "simple"       # 简单任务 (复杂度 < 0.3)
    MODERATE = "moderate"   # 中等任务 (复杂度 0.3-0.7)
    COMPLEX = "complex"     # 复杂任务 (复杂度 > 0.7)
```

#### 核心方法

##### analyze_task_complexity()

分析任务复杂度。

```python
analyze_task_complexity(
    dataset_info: Dict[str, Any],               # 数据集信息
    initial_performance: Optional[Dict[str, float]] = None # 初始性能
) -> Dict[str, float]
```

**dataset_info 参数**:
```python
{
    'input_shape': tuple,           # 输入形状
    'num_classes': int,             # 类别数量
    'dataset_size': int,            # 数据集大小
    'data_type': str,               # 数据类型
    'class_distribution': list      # 类别分布（可选）
}
```

**返回值**:
```python
{
    'data_complexity': float,       # 数据复杂度 [0,1]
    'class_complexity': float,      # 类别复杂度 [0,1]
    'performance_complexity': float, # 性能复杂度 [0,1]
    'convergence_complexity': float, # 收敛复杂度 [0,1]
    'overall_complexity': float,    # 综合复杂度 [0,1]
    'complexity_level': str         # 复杂度等级
}
```

##### suggest_initial_architecture()

基于复杂度建议初始架构。

```python
suggest_initial_architecture(
    complexity_indicators: Dict[str, float],    # 复杂度指标
    base_architecture: Optional[Dict[str, Any]] = None # 基础架构配置
) -> Dict[str, Any]
```

**返回值**:
```python
{
    'initial_depth': int,           # 建议初始深度
    'initial_width_multiplier': float, # 宽度调整系数
    'depth_growth_rate': str,       # 深度增长策略
    'layer_dynamics_config': Dict,  # 层级动态配置
    'training_config': Dict         # 训练配置建议
}
```

##### get_complexity_report()

生成复杂度分析报告。

```python
get_complexity_report(
    complexity_indicators: Dict[str, float]  # 复杂度指标
) -> str
```

**返回值**: 格式化的复杂度分析报告

---

## 🛠️ 便捷函数

### create_enhanced_depth_coordinator()

便捷函数，创建增强深度调整协调器。

```python
from life_NN.utils.surgery import create_enhanced_depth_coordinator

create_enhanced_depth_coordinator(
    network,                                    # LifeSequential网络
    task_info: dict = None,                    # 任务信息
    initial_performance: dict = None           # 初始性能
) -> EnhancedDepthCoordinator
```

这是推荐的创建方式，内部会自动调用 `EnhancedDepthCoordinator`。

---

## 📊 使用示例

### 基础使用

```python
import torch
import torch.nn as nn
from life_NN.models.layers import LifeSequential, LifeLinear
from life_NN.utils.surgery import create_enhanced_depth_coordinator

# 创建网络
network = LifeSequential([
    LifeLinear(784, 256, name="fc1"),
    nn.ReLU(),
    LifeLinear(256, 128, name="fc2"),
    nn.ReLU(),
    LifeLinear(128, 10, name="fc3")
])

# 定义任务信息
task_info = {
    'input_shape': (784,),
    'num_classes': 10,
    'dataset_size': 60000,
    'data_type': 'tabular'
}

# 创建协调器
coordinator = create_enhanced_depth_coordinator(network, task_info)

# 训练循环
for step in range(1000):
    # ... 标准训练代码 ...
    
    # 执行深度调整
    if step % 10 == 0:
        result = coordinator.step(
            current_step=step,
            train_loss=train_loss,
            val_loss=val_loss,
            metrics={'accuracy': accuracy, 'val_accuracy': val_accuracy},
            optimizer=optimizer
        )
        
        # 处理结果
        if result['network_changes']:
            print(f"网络结构变化: {result['actions_taken']}")
```

### 高级配置

```python
from life_NN.utils.surgery.enhanced_depth_adjustment import (
    EnhancedDepthCoordinator,
    AdjustmentPhase
)

# 自定义健康评估权重
coordinator = EnhancedDepthCoordinator(
    network=network,
    task_info=task_info,
    enable_auto_adaptation=True
)

# 自定义健康评估器权重
coordinator.health_evaluator = EnhancedLayerHealthEvaluator(
    activity_weight=0.4,      # 增加活跃度权重
    info_flow_weight=0.3,     # 信息流权重
    gradient_weight=0.2,      # 梯度权重
    stability_weight=0.05,    # 减少稳定性权重
    generalization_weight=0.05 # 减少泛化权重
)

# 强制设置调整阶段
coordinator.progressive_adjuster.force_phase_transition(
    AdjustmentPhase.BALANCED, current_step=0
)
```

### 状态监控

```python
# 获取详细状态
status = coordinator.get_coordinator_status()
print(f"调整阶段: {status['adjustment_phase']}")
print(f"复杂度等级: {status['complexity_level']}")
print(f"成功率: {status['success_rate']:.2f}")

# 获取插入统计
for strategy, stats in status['insertion_statistics'].items():
    print(f"{strategy}: {stats['attempts']}次尝试")

# 获取网络摘要
summary = coordinator.get_network_summary()
print(f"网络深度: {summary['depth']}")
print(f"生命层数: {summary['life_layers']}")

# 重置协调器（可选）
coordinator.reset_coordinator()
```

---

## ⚠️ 注意事项

1. **内存管理**: 协调器会维护历史数据，长期训练时建议定期调用 `reset_coordinator()`
2. **步数频率**: 建议每10-20步调用一次 `step()` 方法，太频繁会影响性能
3. **任务信息**: 提供准确的 `task_info` 能显著提升自动分析效果
4. **优化器状态**: 网络结构变化时可能影响优化器，系统会自动处理
5. **GPU兼容性**: 所有组件都支持CUDA，会自动处理设备迁移

---

## 🔧 错误处理

常见错误及解决方案：

```python
try:
    result = coordinator.step(step, train_loss, val_loss, metrics, optimizer)
except Exception as e:
    print(f"深度调整出错: {e}")
    # 可以继续训练，协调器有内部错误恢复机制
```

系统内置了完善的错误处理机制，大多数错误不会中断训练过程。

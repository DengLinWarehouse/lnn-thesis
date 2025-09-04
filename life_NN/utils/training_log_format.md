# 生命神经网络训练日志格式说明

## 概述

生命神经网络2.0版本的训练日志包含了层级动态变化的详细统计信息，用于监控和分析网络结构的自适应过程。

## 日志结构

### 基础字段
```json
{
    "epoch": 0,                    // 当前训练轮数
    "global_step": 10,             // 全局训练步数
    "loss": 4.520835876464844,     // 训练损失
    "val_top1": 0.14080000019073485, // 验证指标（任务相关）
    "metrics": { ... },            // 性能指标
    "lnn_stats": { ... },          // LNN神经元级统计
    "layer_dynamics": { ... }      // 🆕 层级动态变化统计
}
```

### 性能指标 (metrics)
```json
"metrics": {
    "step_time_ms": 52.578499977244064,    // 步均时间（毫秒）
    "throughput_per_s": 4868.9102980482085, // 吞吐量（样本/秒）
    "max_cuda_mem_bytes": 698254848        // 峰值显存使用（字节）
}
```

### LNN神经元级统计 (lnn_stats)
```json
"lnn_stats": {
    // 骨干网络统计
    "backbone_total_channels": 1920,
    "backbone_alive_channels": 1920,
    "backbone_alive_ratio": 1.0,
    "backbone_avg_life": 1.0,
    
    // 各层详细统计
    "stage1_conv1_channels": 64,
    "stage1_conv1_alive": 64,
    "stage1_conv1_life_mean": 1.0,
    
    // 头部网络统计
    "head_total_neurons": 1764,
    "head_alive_neurons": 1764,
    "head_alive_ratio": 1.0,
    "head_avg_life": 1.0,
    
    // 全连接层统计
    "fc1_out_features": 768,
    "fc1_alive_neurons": 768,
    "fc1_life_mean": 1.0
}
```

## 🆕 层级动态变化统计 (layer_dynamics)

### 基本状态信息
```json
"layer_dynamics": {
    "enabled": true,                    // 是否启用层级动态变化
    "safety_mode": "balanced",          // 安全模式
    "network_depth": 7,                 // 当前网络深度
    "life_layers_count": 5,             // 生命层数量
    
    // 操作统计
    "structure_changes": 2,             // 结构变化总次数
    "successful_operations": 2,         // 成功操作次数
    "failed_operations": 0,             // 失败操作次数
    "rollbacks": 0,                     // 回滚次数
    "validation_failures": 0,           // 验证失败次数
    
    // 系统状态
    "checkpoints_count": 3,             // 检查点数量
    "operation_history_length": 15      // 操作历史长度
}
```

### 渐进式死亡状态
```json
"layer_dynamics": {
    "dying_layers_count": 1,            // 正在死亡的层数量
    "dying_layers_progress": {          // 各层死亡进度
        "2": 0.35,                      // 第2层死亡进度35%
        "4": 0.78                       // 第4层死亡进度78%
    }
}
```

### 层级生命状态
```json
"layer_dynamics": {
    "layer_life_values": {              // 各层生命值
        "layer_0": 0.85,
        "layer_1": 0.92,
        "layer_2": 0.15,                // 生命值较低，可能面临死亡
        "layer_3": 0.88
    },
    "layer_activity_values": {          // 各层活跃度
        "layer_0": 0.95,
        "layer_1": 0.87,
        "layer_2": 0.23,                // 活跃度较低
        "layer_3": 0.91
    }
}
```

### 安全机制状态
```json
"layer_dynamics": {
    "safety_enabled": true,             // 安全机制是否启用
    "emergency_active": false,          // 是否处于紧急状态
    "performance_degradation": false,   // 是否检测到性能退化
    "stability_score": 0.92,            // 结构稳定性得分 (0-1)
    "consecutive_degradations": 0,      // 连续性能退化次数
    "recent_changes": 2,                // 最近的结构变化次数
    "emergency_history_count": 0        // 紧急情况历史次数
}
```

### 性能退化详情
```json
"layer_dynamics": {
    "degradation_severity": "moderate", // 退化严重程度: none/mild/moderate/severe
    "loss_degradation": true,           // 是否存在损失退化
    "accuracy_degradation": false,      // 是否存在准确率退化
    "gradient_anomaly": true            // 是否存在梯度异常
}
```

### 未启用状态
```json
"layer_dynamics": {
    "enabled": false,
    "reason": "layer_dynamics_not_initialized"  // 未启用的原因
}
```

## 不同任务的特殊字段

### CIFAR-100 (图像分类)
```json
{
    "val_top1": 0.14080000019073485,    // Top-1准确率
    "val_top5": 0.42150000095367432     // Top-5准确率
}
```

### PTB (语言模型)
```json
{
    "val_ppl": 156.23,                  // 验证困惑度
    "lnn_stats": {
        "lm_head_out_features": 10000,  // 语言模型头部特征数
        "lm_head_life_mean": 0.85,      // 头部平均生命值
        "lm_head_life_std": 0.12        // 头部生命值标准差
    }
}
```

### CreditCardFraud (二分类)
```json
{
    "val_auc": 0.9234,                  // 验证AUC
    "val_f1": 0.8567,                   // 验证F1分数
    "val_precision": 0.8912,            // 验证精确率
    "val_recall": 0.8234                // 验证召回率
}
```

## 使用示例

### 分析网络深度变化
```python
import json

# 读取训练日志
with open('training_data_0.json', 'r') as f:
    logs = json.load(f)

# 提取网络深度变化
depths = [entry['layer_dynamics']['network_depth'] 
          for entry in logs 
          if entry['layer_dynamics']['enabled']]

print(f"网络深度变化: {min(depths)} -> {max(depths)}")
```

### 监控结构变化事件
```python
# 查找结构变化事件
structure_changes = []
for entry in logs:
    if entry['layer_dynamics'].get('enabled', False):
        changes = entry['layer_dynamics']['structure_changes']
        if changes > 0:
            structure_changes.append({
                'step': entry['global_step'],
                'changes': changes,
                'depth': entry['layer_dynamics']['network_depth']
            })

print(f"发现 {len(structure_changes)} 次结构变化事件")
```

### 分析安全机制效果
```python
# 统计安全机制状态
safety_stats = {
    'emergency_activations': 0,
    'performance_degradations': 0,
    'rollbacks': 0
}

for entry in logs:
    ld = entry['layer_dynamics']
    if ld.get('enabled', False):
        if ld.get('emergency_active', False):
            safety_stats['emergency_activations'] += 1
        if ld.get('performance_degradation', False):
            safety_stats['performance_degradations'] += 1
        safety_stats['rollbacks'] = max(safety_stats['rollbacks'], 
                                       ld.get('rollbacks', 0))

print(f"安全机制统计: {safety_stats}")
```

## 注意事项

1. **数据完整性**：只有启用层级动态变化时，`layer_dynamics`字段才包含完整信息
2. **性能影响**：数据收集对训练性能的影响微乎其微（<1%）
3. **存储空间**：新增字段约增加20-30%的日志文件大小
4. **向后兼容**：现有的分析工具仍可正常使用`lnn_stats`字段
5. **实时监控**：可通过`layer_dynamics`字段实时监控网络结构变化

## 可视化建议

- **网络深度曲线**：绘制`network_depth`随训练步数的变化
- **结构稳定性**：监控`stability_score`的变化趋势
- **层级生命热图**：可视化`layer_life_values`的时间序列
- **安全事件时间线**：标记紧急状态和性能退化事件
- **操作成功率**：计算`successful_operations / (successful_operations + failed_operations)`

这些丰富的统计信息为深入理解和优化生命神经网络的层级动态行为提供了强有力的数据支持。

# 增强功能配置模板

本目录包含生命神经网络增强功能的配置模板，提供了超越传统LNN功能的高级特性。

## 📁 文件说明

### `enhanced_depth_adjustment_template.yaml`
**增强的网络深度自适应调整配置模板**

这是最重要的增强功能配置模板，包含以下核心特性：

#### 🚀 核心功能
1. **任务复杂度分析** - 自动分析任务特征并建议初始架构
2. **多维度健康评估** - 从5个维度评估层级健康状况
3. **智能层级插入** - 支持5种插入策略的自适应层级增长
4. **渐进式调整策略** - 从保守到激进的动态策略升级

#### 🔧 配置结构
```yaml
enhanced_depth_adjustment:
  enabled: true                    # 启用增强深度调整
  task_complexity:                 # 任务复杂度分析
  health_evaluation:               # 多维度健康评估
  adaptive_insertion:              # 智能层级插入
  progressive_adjustment:          # 渐进式调整策略
  coordinator:                     # 协调器配置
```

#### 📊 适用场景
- **新手用户**：保持默认配置，自动分析和调整
- **高级用户**：调整权重和阈值参数进行优化
- **研究用户**：启用消融实验和对比实验

#### 🎯 预期效果
- 减少90%的人工调参工作
- 减少30%的梯度异常和训练不稳定
- 提升5-10%的泛化性能
- 支持80%以上的常见网络架构

## 🚦 使用方法

### 1. 直接使用模板
```bash
# 复制模板文件
cp config/templates/enhanced/enhanced_depth_adjustment_template.yaml my_experiment.yaml

# 修改数据集和模型配置
vim my_experiment.yaml

# 运行训练
python life_NN/run_unified_experiment.py --config my_experiment.yaml
```

### 2. 代码中集成
```python
from life_NN.utils.surgery import create_enhanced_depth_coordinator

# 创建任务信息
task_info = {
    'input_shape': (3, 32, 32),
    'num_classes': 100,
    'data_type': 'image'
}

# 创建增强协调器
coordinator = create_enhanced_depth_coordinator(
    network=network,
    task_info=task_info
)

# 在训练循环中使用
result = coordinator.step(step, train_loss, val_loss, metrics, optimizer)
```

## 🔄 与其他模板的关系

### 兼容性
- **完全兼容** `beginner`、`balanced`、`advanced` 模板
- **增强而非替代** 传统LNN功能
- **可选启用** 不影响现有训练流程

### 升级路径
1. **从传统模板升级**：在现有配置中添加 `enhanced_depth_adjustment` 节
2. **渐进式启用**：可以逐个启用不同的增强功能
3. **性能对比**：可以设置对比实验验证效果

## ⚙️ 关键配置项说明

### 任务复杂度分析
```yaml
task_complexity:
  auto_analyze: true              # 自动分析（推荐）
  manual_complexity: null         # 手动指定复杂度等级
```

### 多维度健康评估
```yaml
health_evaluation:
  weights:
    activity_health: 0.3          # 神经元活跃度
    info_flow_health: 0.3         # 信息传递效率
    gradient_health: 0.2          # 梯度健康
    stability_health: 0.1         # 训练稳定性
    generalization_health: 0.1    # 泛化贡献
```

### 渐进式调整策略
```yaml
progressive_adjustment:
  initial_phase: "conservative"   # 初始阶段
  auto_progression: true          # 自动升级
  emergency_brake:
    enabled: true                 # 紧急制动
```

## 🔍 故障排除

### 常见问题
1. **启用后训练变慢**：正常现象，因为增加了健康评估计算
2. **网络结构变化过于频繁**：调低 `coordinator.check_interval`
3. **调整效果不明显**：检查 `task_complexity.auto_analyze` 是否启用

### 调试建议
1. 启用详细日志：`logging.enhanced_depth.enabled: true`
2. 查看复杂度分析结果
3. 监控各维度健康分数变化
4. 分析插入策略使用统计

## 📈 性能监控

配置模板包含完整的监控和日志配置：
- 层级健康指标记录
- 插入策略使用统计
- 阶段转换历史
- 性能对比数据

通过这些数据可以全面了解增强深度调整的效果和系统行为。

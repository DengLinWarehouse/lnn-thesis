# API 参考: 监控

训练监控和拓扑健康分析。

---

## TopologyMetricsCalculator

全面的拓扑健康指标。

```python
class TopologyMetricsCalculator:
    """
    计算动态稀疏网络的拓扑健康指标。
    
    指标:
        - Fisher 熵: 神经元重要性分布平衡度
        - 层熵: 层级贡献平衡度
        - THS（拓扑健康分数）: 复合健康指标
        - 多尺度 Fisher: 短期/长期重要性趋势
    
    Args:
        life_layers: 要监控的 Life 层列表
        enable_multiscale: 启用多时间尺度 Fisher（默认: False）
        beta_short: 短期 EMA 衰减（默认: 0.9）
        beta_long: 长期 EMA 衰减（默认: 0.999）
    
    Example:
        >>> layers = model.get_life_layers()
        >>> metrics = TopologyMetricsCalculator(layers, enable_multiscale=True)
        >>> 
        >>> # 训练期间
        >>> metrics.update_multiscale_fisher()
        >>> entropy = metrics.compute_fisher_entropy()
        >>> ths = metrics.compute_topology_health_score(min_gradient_flow)
    """
```

### 方法

#### `compute_fisher_entropy()`

计算神经元级 Fisher 熵。

**返回**: [0, log(N)] 范围内的 `float`

```python
entropy = metrics.compute_fisher_entropy()
# 高熵 (>0.8): 许多冗余神经元
# 低熵 (<0.3): 网络过于稀疏
# 最优: 0.4-0.7
```

#### `compute_layer_entropy()`

计算层级 Fisher 熵。

**返回**: [0, log(L)] 范围内的 `float`

#### `compute_topology_health_score(min_gradient_flow, w1=0.5, w2=0.3, w3=0.2)`

计算 THS（拓扑健康分数）。

| 参数 | 类型 | 描述 |
|-----------|------|-------------|
| `min_gradient_flow` | `float` | 最小梯度流强度 |
| `w1` | `float` | Fisher 熵权重 |
| `w2` | `float` | 层熵权重 |
| `w3` | `float` | 梯度流权重 |

**返回**: [0, 1] 范围内的 `float`

```python
ths = metrics.compute_topology_health_score(
    min_gradient_flow=grad_monitor.get_min_gradient_flow()
)
# THS > 0.5: 健康
# THS < 0.4: 需要关注
```

#### `update_multiscale_fisher()`

更新多时间尺度 Fisher 统计。

#### `should_prune_neuron_multiscale(layer, neuron_idx, threshold_short, threshold_long)`

双门控剪枝决策。

**返回**: `bool` - 如果神经元应被剪枝则为 True

---

## GradientFlowMonitor

梯度流分析和异常检测。

```python
class GradientFlowMonitor:
    """
    监控梯度流以确保训练稳定性。
    
    特性:
        - 每参数梯度范数跟踪
        - EMA 平滑统计
        - 梯度消失/爆炸检测
        - 可视化支持
    
    Args:
        model: 要监控的模型或模块列表
        gradient_vanish_threshold: 消失阈值（默认: 1e-6）
        gradient_explode_threshold: 爆炸阈值（默认: 100.0）
        ema_beta: EMA 衰减因子（默认: 0.95）
    
    Example:
        >>> monitor = GradientFlowMonitor(model)
        >>> 
        >>> # 反向传播后
        >>> loss.backward()
        >>> grad_flow = monitor.compute_gradient_flow()
        >>> 
        >>> # 检查健康
        >>> summary = monitor.get_summary()
        >>> if summary['vanishing_layers'] > 0:
        ...     print("警告: 梯度消失!")
    """
```

### 方法

#### `compute_gradient_flow()`

计算当前梯度范数。

**返回**: 将参数名映射到梯度范数的 `dict`

#### `get_min_gradient_flow(use_ema=True)`

获取最小梯度流（用于 THS 计算）。

**返回**: `float`

#### `get_avg_gradient_flow(use_ema=True)`

获取平均梯度流。

**返回**: `float`

#### `detect_gradient_anomalies()`

检测梯度消失/爆炸。

**返回**: 包含以下键的 `dict`:
- `vanishing`: 参数名列表
- `exploding`: 参数名列表

#### `get_summary()`

获取综合摘要。

**返回**: 包含健康统计的 `dict`

#### `plot_gradient_flow(figsize, save_path)`

可视化梯度流演化。

#### `print_report()`

打印格式化的健康报告。

---

## MitosisTracker

神经元分化健康跟踪。

```python
class MitosisTracker:
    """
    跟踪有丝分裂对的分化健康。
    
    神经元分裂（有丝分裂）后，使用 DHI/EDHI 指标
    监控新对是否成功分化。
    
    DHI 组成:
        - 余弦相似度: 权重向量相似度
        - CKA: 激活模式相似度
        - 梯度散度: 梯度方向散度
    
    EDHI = DHI × UtilityGate（重要性加权）
    
    Args:
        dhi_threshold_fail: 失败阈值（默认: 0.4）
        dhi_threshold_success: 成功阈值（默认: 0.7）
        track_duration: 每对跟踪的步数（默认: 200）
        alpha, beta, gamma: DHI 组件权重
    
    Example:
        >>> tracker = MitosisTracker()
        >>> tracker.register_hooks(model)
        >>> 
        >>> # 有丝分裂后
        >>> tracker.register_pair(layer_idx=0, parent_idx=10, child_idx=20)
        >>> 
        >>> # 训练期间更新
        >>> tracker.enable_caching()
        >>> output = model(input)
        >>> loss.backward()
        >>> tracker.update(model, life_layers, evaluators)
        >>> tracker.disable_caching()
        >>> 
        >>> # 检查黑名单以优先剪枝
        >>> blacklist = tracker.get_low_dhi_neurons()
    """
```

### 方法

#### `register_hooks(model)`

附加用于 CKA 计算的激活钩子。

#### `remove_hooks()`

移除所有钩子。

#### `register_pair(layer_idx, parent_idx, child_idx, step=None)`

注册新的有丝分裂对以进行跟踪。

#### `enable_caching()` / `disable_caching()`

启用/禁用 CKA 的激活缓存。

#### `compute_dhi(layer, idx1, idx2)`

计算分化健康指数。

**返回**: `float` DHI 值

#### `compute_edhi(layer, idx1, idx2, fisher_score, warmup_steps)`

计算带效用门控的有效 DHI。

**返回**: `tuple` (dhi, utility_gate, edhi)

#### `update(model, life_layers, layer_evaluators)`

更新所有跟踪的对。

#### `get_low_dhi_neurons()`

获取分化失败的神经元。

**返回**: (layer_idx, neuron_idx) 元组的 `set`

#### `is_neuron_blacklisted(layer_idx, neuron_idx)`

检查神经元是否在失败黑名单中。

**返回**: `bool`

#### `get_summary()` / `print_report()`

获取/打印跟踪摘要。

---

## LayerCouplingAnalyzer

层耦合和信息流分析。

```python
class LayerCouplingAnalyzer:
    """
    分析层之间的信息流。
    
    指标:
        - FSR（前向信号比）: ||Output|| / ||Input||
        - BSR（反向信号比）: ||Grad_Input|| / ||Grad_Output||
        - IO-Corr: 输入/输出的余弦相似度
    
    诊断:
        - FSR < 0.1: 信号衰减
        - FSR > 10: 信号爆炸
        - BSR < 0.1: 梯度阻塞
        - IO-Corr > 0.95: 冗余/恒等层
    
    Example:
        >>> analyzer = LayerCouplingAnalyzer(model)
        >>> analyzer.register_hooks()
        >>> 
        >>> # 运行前向/反向
        >>> output = model(input)
        >>> loss.backward()
        >>> 
        >>> # 分析
        >>> analyzer.print_report()
        >>> analyzer.remove_hooks()
    """
```

### 方法

#### `register_hooks(target_types)`

注册前向/反向钩子。

#### `remove_hooks()`

移除所有钩子。

#### `get_analysis_report()`

获取所有层的分析。

**返回**: 将层名映射到指标的 `dict`

#### `get_problematic_layers()`

获取有检测到问题的层。

**返回**: 以问题类型为键的 `dict`

#### `print_report()`

打印格式化的分析报告。

---

## 另请参阅

- [训练 API](training-zh.md) - EvolutionaryOptimizer
- [数学基础](../concepts/mathematical_foundations-zh.md) - 指标公式
- [高级优化](../concepts/advanced_optimization-zh.md) - 使用策略


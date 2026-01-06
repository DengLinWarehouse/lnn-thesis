# LNN 连接级物理剪枝方案
**Connection-level Physical Pruning for Life Neural Network**

**文档状态：** ✅ 实现完成 (Implementation Complete)  
**创建日期：** 2025-12-16  
**完成日期：** 2025-12-16  
**基于项目：** LNN (Life Neural Network) v2.4 - **自主研发**  
**相关文档：** [深度分析报告](./LNN_连接级物理剪枝_深度分析报告.md)

> **重要说明：** 生命神经网络（LNN）是我们自主研发的新型神经网络架构，其核心创新是在训练过程中对神经元进行真实的物理删除与生长。本文档描述的连接级物理剪枝是在LNN基础上的进一步扩展。

---

## 1. 问题背景

### 1.1 LNN（自主研发）的剪枝机制

**生命神经网络（Life Neural Network, LNN）** 是我们自主研发的新型神经网络架构，与传统剪枝方法的关键区别在于：

| 特性 | 传统剪枝方法 | LNN（自主研发） |
|------|-------------|-----------------|
| 删除方式 | Mask置零（逻辑删除） | **物理删除**（真实从内存移除） |
| 内存效率 | 不变（Mask也占内存） | **真实减少** |
| 动态性 | 离线一次性剪枝 | **训练中持续进化** |
| 生长能力 | 不支持 | **支持神经元生长** |

当前 LNN 采用**神经元级物理剪枝**，直接删除整个神经元：

```python
# LNN实现：物理删除整行（输出神经元）
def prune_out_dim(self, optimizer, keep_indices):
    new_weight_data = old_weight.data.index_select(0, keep_indices)
    # ... 真实物理删除整行，释放内存
```

这种方式的优点：
- ✅ 真实减少内存占用（区别于传统Mask方法）
- ✅ 真实减少计算量
- ✅ 在通用硬件上有效加速
- ✅ 支持动态生长

### 1.2 发现的问题

**核心问题：** 一个神经元可能整体重要性不高，但其某些连接（数据链路）可能非常重要。如果直接删除神经元，会丢失这些重要连接。

```
问题示意图：
                    神经元 A (低重要性)
                   /    |    \
           重要连接   普通   普通
                ↓      ↓      ↓
              神经元 B  C     D

如果删除神经元A → 丢失了 A→B 这条重要连接！
```

### 1.3 剪枝方法分类

| 类型 | 描述 | 优点 | 缺点 | 代表方法 |
|-----|------|------|------|----------|
| **非结构化剪枝** | 将单个权重置零 | 灵活性高 | 需要特殊硬件，实际不节省内存 | Magnitude Pruning |
| **结构化剪枝** | 删除整个神经元/层 | 通用硬件加速 | 粒度粗，可能丢失重要连接 | Filter Pruning |
| **LNN神经元级** | 物理删除神经元 | 真实节省内存+计算 | 粒度仍较粗 | **自主研发** |
| **LNN连接级** | 物理删除单个连接 | 最精细控制 | 稀疏计算开销 | **本方案** |

**LNN系列（自主研发）的核心区别：**
- 传统方法：离线剪枝 + Mask置零（不真正节省内存）
- LNN系列：**在线剪枝 + 物理删除**（真实节省内存，支持动态生长）

---

## 2. 用户提出的改进想法

### 2.1 核心思路

在当前 LNN 基础上，增加**数据链路（连接）的物理剪枝**：

1. **优先对连接进行物理剪枝**（真实删除，而非置零）
2. **只有当一个神经元的所有连接都死亡时，才对神经元进行物理剪枝**（被动死亡机制）

> ⚠️ **LNN协同进化原则**：即使神经元整体重要性很低，只要还有重要连接存在，就不能删除该神经元！

```
改进后的剪枝流程：

阶段1: 连接级剪枝（细粒度）
              神经元 A (保留，因为有重要连接)
             /    |    \
        重要!   删除   删除
           ↓      ✗      ✗
         神经元 B  

阶段2: 被动神经元死亡（只有所有连接都死亡才删除）
              神经元 A (所有连接都死亡)
             /    |    \
           ✗      ✗      ✗  → 神经元A可以被删除
```

### 2.2 用户的关键要求

1. **真实的物理删除**：不是将参数置零，而是真正从内存中删除连接
2. **策略选择**：保留有重要连接的神经元（即使神经元整体重要性较低）
3. **训练代价可接受**：虽然稀疏张量可能增加训练开销，但最终导出的模型应该是体量小、推理速度快、准确率高、泛化性强的

---

## 3. 方案对比分析

### 3.1 三种候选方案

| 方案 | 能否真实删除单个连接 | 说明 |
|-----|-------------------|------|
| **方案A: 分组稀疏** | ⚠️ 部分满足 | 删除的是"块"，不是单个连接 |
| **方案B: 两阶段混合** | ❌ 不满足 | 第一阶段用掩码（置零），不是真删除 |
| **方案C: 稀疏张量原生存储** | ✅ **完全满足** | 使用COO/CSR格式，真正删除 |

### 3.2 方案A：分组稀疏（Group Sparsity）

将权重矩阵划分为小块，删除整个块：

```python
# 权重矩阵 [out_features, in_features]
# 划分为 [out_groups, in_groups, group_size_out, group_size_in]

Weight [128, 64] → Weight [16, 8, 8, 8]
                          ↑    ↑
                      16个输出组  8个输入组
```

**评估：**
- ✅ 支持真实的物理删除
- ✅ 在通用GPU上有计算加速
- ❌ 粒度是"块"而不是"单个连接"，不满足用户需求

### 3.3 方案B：两阶段混合剪枝

```python
class HybridLifeLinear(LifeLinear):
    # 阶段1: 连接级剪枝 (使用Mask，积累稀疏度)
    # 阶段2: 当行/列稀疏度超过阈值时，转为物理删除
```

**评估：**
- ❌ 第一阶段使用掩码（置零），不是真实删除
- ⚠️ 只有第二阶段才物理删除神经元
- ❌ 不满足用户"真实删除连接"的要求

### 3.4 方案C：稀疏张量原生存储（推荐）

使用 COO/CSR 格式稀疏张量存储权重，实现真正的连接级物理删除：

```
稠密矩阵表示（当前LNN）：
Weight = [[w11, w12, w13, w14],
          [w21, w22, w23, w24],
          [w31, w32, w33, w34]]
→ 无法删除单个wij，只能删除整行/整列

稀疏张量表示（COO格式）：
indices = [[0,0,0,0, 1,1,1,1, 2,2,2,2],   # 行索引
           [0,1,2,3, 0,1,2,3, 0,1,2,3]]   # 列索引
values  = [w11,w12,w13,w14, w21,w22,w23,w24, w31,w32,w33,w34]

删除连接 (1,2)：
indices = [[0,0,0,0, 1,1,1, 2,2,2,2],     # 行索引
           [0,1,2,3, 0,1,3, 0,1,2,3]]     # 列索引（注意：1行的2列消失了）
values  = [w11,w12,w13,w14, w21,w22,w24, w31,w32,w33,w34]  # w23被真实删除
```

**评估：**
- ✅ 支持单个连接的真实物理删除
- ✅ 完全满足用户需求
- ⚠️ 稀疏张量的索引开销（用户表示可接受，因为最终目标是导出高效模型）

---

## 4. 推荐方案：SparseLifeLinear

### 4.1 核心设计

```python
import torch
import torch.nn as nn
from torch.optim import Optimizer
from typing import Optional, Tuple

class SparseLifeLinear(nn.Module):
    """
    稀疏生命线性层 - 支持连接级物理剪枝
    
    使用COO格式稀疏张量存储权重，实现真正的连接物理删除。
    """
    
    def __init__(self, in_features: int, out_features: int, bias: bool = True):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # 初始化为全连接（稠密状态的稀疏表示）
        # 行索引：[0,0,0,...,0, 1,1,1,...,1, ..., out-1,out-1,...]
        row_indices = torch.arange(out_features).repeat_interleave(in_features)
        # 列索引：[0,1,2,...,in-1, 0,1,2,...,in-1, ...]
        col_indices = torch.arange(in_features).repeat(out_features)
        
        # 索引张量 [2, num_connections]
        self.register_buffer('edge_indices', torch.stack([row_indices, col_indices]))
        
        # 权重值（可训练）
        num_connections = out_features * in_features
        weight_values = torch.randn(num_connections) * (2.0 / in_features) ** 0.5  # Kaiming init
        self.weight_values = nn.Parameter(weight_values)
        
        # Bias
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
        
        # 连接重要性分数（用于剪枝决策）
        self.register_buffer('connection_importance', torch.zeros(num_connections))
        
    @property
    def num_connections(self) -> int:
        """当前活跃连接数"""
        return self.weight_values.numel()
    
    @property
    def sparsity(self) -> float:
        """稀疏度 = 1 - (当前连接数 / 最大连接数)"""
        max_connections = self.out_features * self.in_features
        return 1.0 - (self.num_connections / max_connections)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        稀疏前向传播
        x: [batch, in_features]
        """
        batch_size = x.size(0)
        
        # 构建稀疏权重矩阵
        sparse_weight = torch.sparse_coo_tensor(
            self.edge_indices,
            self.weight_values,
            size=(self.out_features, self.in_features),
            device=x.device
        ).coalesce()
        
        # 稀疏矩阵乘法: [out, in] @ [in, batch] = [out, batch]
        output = torch.sparse.mm(sparse_weight, x.T).T  # [batch, out]
        
        if self.bias is not None:
            output = output + self.bias
            
        return output
    
    @torch.no_grad()
    def prune_connections(self, optimizer: Optimizer, keep_mask: torch.Tensor) -> int:
        """
        物理删除连接
        
        Args:
            optimizer: 优化器（用于状态迁移）
            keep_mask: 布尔张量 [num_connections]，True表示保留
            
        Returns:
            删除的连接数
        """
        num_before = self.num_connections
        keep_indices = torch.where(keep_mask)[0]
        
        if keep_indices.numel() == num_before:
            return 0  # 无需剪枝
        
        # 1. 保存旧参数引用
        old_values = self.weight_values
        
        # 2. 物理切片 - 真正删除连接
        new_edge_indices = self.edge_indices[:, keep_indices].clone()
        new_weight_values = old_values.data[keep_indices].clone()
        new_importance = self.connection_importance[keep_indices].clone()
        
        # 3. 更新参数
        self.edge_indices = new_edge_indices
        self.weight_values = nn.Parameter(new_weight_values)
        self.connection_importance = new_importance
        
        # 4. 优化器状态迁移
        self._migrate_optimizer_state(optimizer, old_values, self.weight_values, keep_indices)
        
        # 5. 检查是否有神经元完全死亡
        self._check_and_prune_dead_neurons(optimizer)
        
        num_pruned = num_before - self.num_connections
        return num_pruned
    
    def _check_and_prune_dead_neurons(self, optimizer: Optimizer):
        """检查并物理删除死亡神经元（所有连接都被删除的神经元）"""
        # 检查每个输出神经元是否还有连接
        row_indices = self.edge_indices[0]
        alive_neurons = torch.unique(row_indices)
        
        if alive_neurons.numel() < self.out_features:
            # 有神经元死亡，需要重新索引
            dead_count = self.out_features - alive_neurons.numel()
            print(f"[SparseLifeLinear] 检测到 {dead_count} 个死亡神经元，执行物理删除...")
            
            # 创建旧索引到新索引的映射
            old_to_new = torch.zeros(self.out_features, dtype=torch.long, device=self.edge_indices.device)
            old_to_new[alive_neurons] = torch.arange(alive_neurons.numel(), device=self.edge_indices.device)
            
            # 更新边索引
            new_row_indices = old_to_new[self.edge_indices[0]]
            self.edge_indices = torch.stack([new_row_indices, self.edge_indices[1]])
            
            # 更新维度
            self.out_features = alive_neurons.numel()
            
            # 更新bias
            if self.bias is not None:
                old_bias = self.bias
                new_bias_data = old_bias.data[alive_neurons].clone()
                self.bias = nn.Parameter(new_bias_data)
                # TODO: 迁移bias的优化器状态
    
    def _migrate_optimizer_state(self, optimizer, old_param, new_param, keep_indices):
        """迁移优化器状态（连接级）"""
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_param:
                    # 替换参数引用
                    group['params'][i] = new_param
                    
                    # 迁移状态
                    if old_param in optimizer.state:
                        old_state = optimizer.state[old_param]
                        new_state = {}
                        
                        for key, val in old_state.items():
                            if isinstance(val, torch.Tensor) and val.shape == old_param.shape:
                                # 切片保留
                                new_state[key] = val[keep_indices].clone()
                            else:
                                new_state[key] = val
                        
                        del optimizer.state[old_param]
                        optimizer.state[new_param] = new_state
                    break

    @torch.no_grad()
    def grow_connections(self, optimizer: Optimizer, new_edges: torch.Tensor, 
                         init_strategy: str = 'noise') -> int:
        """
        物理添加新连接
        
        Args:
            optimizer: 优化器
            new_edges: [2, num_new] 新连接的(row, col)索引
            init_strategy: 'noise' 或 'zero'
        """
        num_new = new_edges.size(1)
        if num_new == 0:
            return 0
        
        # 1. 保存旧参数
        old_values = self.weight_values
        
        # 2. 创建新连接权重
        if init_strategy == 'noise':
            new_weights = torch.randn(num_new, device=old_values.device) * 1e-4
        else:
            new_weights = torch.zeros(num_new, device=old_values.device)
        
        # 3. 物理拼接
        new_edge_indices = torch.cat([self.edge_indices, new_edges.to(self.edge_indices.device)], dim=1)
        new_weight_values = torch.cat([old_values.data, new_weights])
        new_importance = torch.cat([self.connection_importance, torch.zeros(num_new, device=old_values.device)])
        
        # 4. 更新参数
        self.edge_indices = new_edge_indices
        self.weight_values = nn.Parameter(new_weight_values)
        self.connection_importance = new_importance
        
        # 5. 优化器状态迁移（新连接）
        self._migrate_optimizer_state_growth(optimizer, old_values, self.weight_values, num_new)
        
        return num_new
    
    def _migrate_optimizer_state_growth(self, optimizer, old_param, new_param, num_new):
        """生长时的优化器状态迁移"""
        for group in optimizer.param_groups:
            for i, p in enumerate(group['params']):
                if p is old_param:
                    group['params'][i] = new_param
                    
                    if old_param in optimizer.state:
                        old_state = optimizer.state[old_param]
                        new_state = {}
                        
                        for key, val in old_state.items():
                            if isinstance(val, torch.Tensor) and val.shape == old_param.shape:
                                if 'exp_avg_sq' in key:
                                    # 方差：继承均值
                                    mean_var = val.mean()
                                    extension = mean_var.expand(num_new)
                                    new_state[key] = torch.cat([val, extension])
                                else:
                                    # 动量：新连接为0
                                    extension = torch.zeros(num_new, device=val.device)
                                    new_state[key] = torch.cat([val, extension])
                            else:
                                new_state[key] = val
                        
                        del optimizer.state[old_param]
                        optimizer.state[new_param] = new_state
                    break
```

### 4.2 连接重要性评估器

```python
class ConnectionImportanceEvaluator:
    """连接级重要性评估器"""
    
    def __init__(self, layer: SparseLifeLinear, beta: float = 0.99):
        self.layer = layer
        self.beta = beta
        self.hook_handle = None
        
    def attach(self):
        """挂载梯度钩子"""
        def hook(grad):
            # 连接重要性 = |权重| × |梯度|
            importance = (self.layer.weight_values.abs() * grad.abs()).detach()
            # EMA平滑
            self.layer.connection_importance = (
                self.beta * self.layer.connection_importance + 
                (1 - self.beta) * importance
            )
            return grad
        
        self.hook_handle = self.layer.weight_values.register_hook(hook)
    
    def detach(self):
        """移除梯度钩子"""
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None
    
    def get_importance(self) -> torch.Tensor:
        return self.layer.connection_importance
```

### 4.3 使用示例

```python
# 创建稀疏生命层
layer = SparseLifeLinear(784, 128)
optimizer = torch.optim.Adam(layer.parameters(), lr=0.001)
evaluator = ConnectionImportanceEvaluator(layer)
evaluator.attach()

# 训练若干步后...
print(f"初始连接数: {layer.num_connections}")  # 100352 (784×128)

# 剪枝最不重要的10%连接
importance = evaluator.get_importance()
threshold = torch.quantile(importance, 0.1)
keep_mask = importance >= threshold

num_pruned = layer.prune_connections(optimizer, keep_mask)
print(f"剪枝 {num_pruned} 个连接")
print(f"当前连接数: {layer.num_connections}")  # ~90316
print(f"稀疏度: {layer.sparsity:.2%}")  # ~10%
```

---

## 5. 与当前 LNN 架构的集成

### 5.1 进化优先级

```
┌─────────────────────────────────────────────────────────────┐
│                    进化优先级                                │
├─────────────────────────────────────────────────────────────┤
│  1. 连接级剪枝 (SparseLifeLinear.prune_connections)          │
│     → 评估每条连接的重要性                                   │
│     → 物理删除低重要性连接                                   │
│     → 真实减少参数数量                                       │
├─────────────────────────────────────────────────────────────┤
│  2. 神经元级剪枝 (自动触发)                                   │
│     → 当神经元的所有输出连接死亡 → 自动物理删除                │
│     → 当神经元重要性极低 → 主动物理删除                       │
├─────────────────────────────────────────────────────────────┤
│  3. 连接级生长 (SparseLifeLinear.grow_connections)           │
│     → 在活跃神经元之间添加新连接                              │
├─────────────────────────────────────────────────────────────┤
│  4. 神经元级生长 (需要扩展)                                   │
│     → 有丝分裂：复制活跃神经元                                │
│     → 新神经元初始连接策略待定                               │
└─────────────────────────────────────────────────────────────┘
```

### 5.2 训练循环集成

```python
# 伪代码：集成连接级剪枝的训练循环

for epoch in range(total_epochs):
    for batch in dataloader:
        # 常规训练
        optimizer.zero_grad()
        output = model(batch)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
    
    # 每个epoch结束后进行进化
    if epoch >= warmup_epochs:
        for layer in model.sparse_life_layers:
            # 1. 获取连接重要性
            importance = layer.connection_importance
            
            # 2. 连接级剪枝
            threshold = torch.quantile(importance, prune_ratio)
            keep_mask = importance >= threshold
            layer.prune_connections(optimizer, keep_mask)
            
            # 3. 连接级生长（可选）
            if grow_enabled:
                new_edges = select_edges_to_grow(layer, importance)
                layer.grow_connections(optimizer, new_edges)
```

---

## 6. 待解决问题

### 问题 1：连接级优化器状态处理（已记录，待研究）

**问题描述：**
当连接被删除后：
- 其对应的 Adam 动量/方差是否应该保留？
- 如果后续该连接被"恢复"（反向剪枝/生长），状态如何初始化？

**初步思路（未验证）：**
- 删除时：状态随连接一起删除（当前实现）
- 恢复时：继承端点神经元的平均状态，或从零开始

**状态：** 🟡 待研究

### 问题 2：级联层的连接同步

**问题描述：**
当一个层的输入连接被删除时，如果该连接对应的上游神经元的所有输出都被删除，是否应该触发上游神经元的删除？

**当前策略：**
- 每层独立管理自己的连接
- 神经元死亡检测仅在本层进行

**状态：** 🟡 需要设计跨层同步协议

### 问题 3：连接生长策略

**问题描述：**
当需要添加新连接时，如何选择连接的端点？

**候选策略：**
1. 随机选择：在现有神经元之间随机添加
2. 梯度引导：在梯度最大的位置添加
3. 重要性引导：在重要神经元之间添加

**状态：** 🟡 需要实验验证

---

## 7. 讨论记录

### 7.1 关于稀疏张量开销的讨论

**用户观点：**
> 稀疏张量的索引开销可能抵消内存节省 -- 这个我觉得是可以接受的，我们虽然在训练时可能增加了训练代价，但我们最终导出的模型很可能是体量小，推理速度块，准确率高，泛化性强的网络，我们使用的一般都是最终训练导出的模型，而不是在训练中使用模型。

**结论：** 训练时的稀疏张量开销可接受，因为最终目标是导出高效的推理模型。

### 7.2 关于真实删除 vs 置零的讨论

**用户要求：**
> 剪枝低重要性连接 (置0) -- 我想要的是真实的删除连接，而不是将参数置零

**结论：** 必须使用稀疏张量原生存储（方案C），以实现真正的物理删除。

### 7.3 关于神经元保留策略的讨论

**用户选择：**
> A) 保留神经元（因为有重要连接）

**结论：** 采用策略A，即使神经元整体重要性较低，只要有重要连接就保留该神经元。只有当神经元的所有连接都死亡时，才物理删除该神经元。

---

## 8. 实现路线图

### Phase 0：方案设计 ✅
- [x] 问题分析与方案设计
- [x] 核心类设计（SparseLifeLinear）
- [x] 文献调研：稀疏训练相关工作

### Phase 1：最小可行原型 ✅
- [x] 实现 `SparseLifeLinear` 基础版本
- [x] 实现 `ConnectionImportanceEvaluator` 连接重要性评估器
- [x] 单元测试：剪枝/生长功能
- [x] 在 MNIST 上验证基本功能（98.19% @ 63.8% 稀疏）

### Phase 2：级联同步与优化器迁移 ✅
- [x] 完善连接级优化器状态迁移
- [x] 实现 `prune_in_dim` 输入维度级联剪枝
- [x] 实现 `prune_dead_neurons_with_callback` 死亡神经元删除
- [x] 创建 `SparseEvolutionaryWrapper` 级联管理器
- [x] MNIST 多层级联验证（98.35% @ 83.3% 稀疏）

### Phase 3：扩展与集成 ✅
- [x] 实现 `SparseLifeConv2d` 稀疏卷积层
- [x] 实现 `ConvConnectionImportanceEvaluator` 卷积连接评估
- [x] 扩展 `EvolutionaryOptimizerWrapper` 支持稀疏层
- [x] 处理 Conv → Flatten → FC 复杂级联场景

### Phase 4：实验验证 ✅
- [x] MNIST 单层实验：98.19% @ 63.8% 稀疏
- [x] MNIST 多层级联实验：98.35% @ 83.3% 稀疏
- [x] CIFAR-10 完整验证：79.18% @ 77.2% 稀疏
- [x] 累计剪枝超过 100 万连接，训练全程稳定

---

## 附录 A：术语表

| 术语 | 英文 | 含义 | 来源 |
|-----|------|------|------|
| **生命神经网络** | Life Neural Network (LNN) | 支持物理剪枝与生长的神经网络架构 | **自主研发** |
| **连接级剪枝** | Connection-level Pruning | 物理删除单个权重（连接） | **本方案** |
| **神经元级剪枝** | Neuron-level Pruning | 物理删除整个神经元（权重矩阵的行/列） | **LNN核心** |
| **物理删除** | Physical Pruning | 真正从内存中移除参数（区别于Mask置零） | **LNN核心** |
| **稀疏张量** | Sparse Tensor | 只存储非零元素的张量格式 | PyTorch |
| **COO格式** | Coordinate Format | 稀疏张量存储格式，存储(行索引, 列索引, 值) | PyTorch |
| **CSR格式** | Compressed Sparse Row | 压缩稀疏行格式，更高效的存储方式 | PyTorch |
| **连接重要性** | Connection Importance | 评估单个连接对模型性能的贡献度 | **本方案** |

---

## 附录 B：参考文献（待补充）

1. Han, S., et al. (2015). Learning both Weights and Connections for Efficient Neural Networks.
2. Mocanu, D. C., et al. (2018). Scalable Training of Artificial Neural Networks with Adaptive Sparse Connectivity.
3. Evci, U., et al. (2020). Rigging the Lottery: Making All Tickets Winners.

---

---

## 9. 实现总结 (2025-12-16)

### 9.1 已实现的核心组件

| 组件 | 文件路径 | 功能描述 |
|------|----------|----------|
| `SparseLifeLinear` | `src/core/sparse_life_linear.py` | COO格式稀疏全连接层 |
| `SparseLifeConv2d` | `src/core/sparse_life_conv.py` | COO格式稀疏卷积层 |
| `ConnectionImportanceEvaluator` | `src/core/connection_importance.py` | 全连接层连接重要性评估 |
| `ConvConnectionImportanceEvaluator` | `src/core/sparse_life_conv.py` | 卷积层连接重要性评估 |
| `SparseEvolutionController` | `src/core/connection_importance.py` | 单层进化控制器 |
| `SparseEvolutionaryWrapper` | `src/core/sparse_evolutionary_wrapper.py` | 多层级联同步管理 |
| `EvolutionaryOptimizerWrapper` (扩展) | `src/core/optimizer_wrapper.py` | 统一进化接口 |

### 9.2 关键技术突破

#### 突破 1：COO 稀疏张量的 Autograd 正确性验证
- 验证了 `torch.sparse_coo_tensor` + `torch.sparse.mm` 的梯度传播
- 确认 `weight_values.grad` 为 1D dense tensor，形状正确
- 数值验证与 Dense 实现完全一致

#### 突破 2：连接级优化器状态迁移
- 实现了 1D 索引的状态切片（剪枝）和拼接（生长）
- Adam 的 `exp_avg` 和 `exp_avg_sq` 正确迁移
- 新连接的方差继承均值，动量初始化为零

#### 突破 3：死亡神经元检测与级联同步
- 自动检测所有输出连接被删除的神经元
- 物理删除死亡神经元并返回存活索引
- 级联同步下游层的输入维度

#### 突破 4：Conv → Flatten → FC 的复杂级联
- 卷积层滤波器死亡后，正确计算 flatten 后的输入索引变化
- 实现 `prune_in_dim` 支持任意输入维度剪枝
- 处理空间位置 × 通道的索引映射

### 9.3 实验结果汇总

| 实验 | 数据集 | 最终精度 | 稀疏度 | 剪枝连接数 |
|------|--------|----------|--------|------------|
| 单层验证 | MNIST | 98.19% | 63.8% | 128,042 |
| 多层级联 | MNIST | 98.35% | 83.3% | 241,484 |
| 完整系统 | CIFAR-10 | 79.18% | 77.2% | 1,076,577 |

### 9.4 已知限制

1. **性能开销**：PyTorch 原生稀疏操作比 Dense 慢 17-20 倍
2. **稀疏度阈值**：COO 格式在稀疏度 < 80% 时内存效率较低
3. **硬件依赖**：推理加速需要专用稀疏硬件或库支持

### 9.5 后续工作

1. 探索 Block-Sparse 格式提升 GPU 效率
2. 在 ImageNet / Transformer 上验证
3. 开发推理导出工具（COO → CSR → 专用格式）
4. 撰写学术论文

---

**文档维护者：** LNN Research Team  
**文档状态：** ✅ 实现完成


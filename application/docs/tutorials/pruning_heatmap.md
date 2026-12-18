# 物理剪枝热力图分析教程

> 目标：用定量证据证明 LNN 物理剪枝删除的确是“重复出现的低价值通道/连接”，并定位任何误杀关键特征的情况。

---

## 1. 数据准备

| 数据源 | 路径 | 用途 |
|--------|------|------|
| 类指标 CSV | `experiments/<exp>/analytics/class_metrics.csv` | 计算剪枝前后 precision/recall 差值。 |
| 剪枝事件日志 | `analytics/prune_events.jsonl` | 追踪 passive death、target filters、预览损失变化。 |
| 重要性快照 | `analytics/importance_snapshots/epoch_XXX.json` | 生成层×通道的热力图。 |
| 种子元数据 | `analytics/metadata.json` | 确认多次实验的随机种子。 |
| salvage 对照 | `summary.json.salvage_test` | 验证剪枝是否拉低局部验证损失。 |

运行多次实验（≥3 个随机种子），确保 `experiment.tags` 区分不同种子，例如 `tags: [heatmap, seed42]`。

---

## 2. 重要性热力图

1. 将多个 `importance_snapshots/epoch_XXX.json` 文件读入 Pandas。推荐聚焦于靠后的 epoch（例如 best_epoch±5），以减少早期噪声。
2. 对同名层的 `filter_importance` 做标准化（z-score 或 min-max），然后在通道维度求平均，得到 `(layer, channel)` → importance 的矩阵。
3. 累积多个 trial：  
   ```python
   overlap = (importance_matrix > threshold).mean(axis=0)
   ```
   若 overlap > 0.7 的通道集合恰好与 `prune_events` 中 passive death 的索引重合，即可证明“被删的大多是跨实验一致的弱单元”。

---

## 3. 剪枝事件一致性

`prune_events.jsonl` 每行包含：

```json
{
  "epoch": 54,
  "delta_preview_loss": -0.003,
  "evolution_summary": {
    "target_indices": [12, 47],
    "passive_deaths": 2,
    "pruned_in_target": 1024,
    "pruned_in_non_target": 384
  }
}
```

分析步骤：

1. 将 `target_indices` 与 `passive_deaths` 记录到 DataFrame。
2. 对不同 trial 使用 set 交集/并集计算 Jaccard 指标，判断是否总是清理同一子集。
3. 若某个 target 在多个实验中都触发 `delta_preview_loss ≈ 0` 或 < 0，则可以归类为“稳定可删”。

---

## 4. Salvage + 类别影响

1. 从 `summary.json` 中读取 `salvage_test`：  
   - `mean_delta_loss ≈ 0`、`max_delta_loss < 0.01` 说明剪枝对 preview batch 没有破坏性。  
   - 若 `max_delta_loss` 激增，需回到 `prune_events` 检查对应 epoch。
2. 利用 `class_metrics.csv`：  
   - 以 `preview_post_evolution - preview_pre_evolution` 计算每类 precision/recall 改变。  
   - 为易错类（如 Viral_Pneumonia）绘制线图，若剪枝后仍微升或持平，可佐证“被删的通道贡献低”。

---

## 5. 报告 Checklist

1. **热力图重合度** ≥70%：多次实验的被动死亡索引高度一致。  
2. **ΔLoss 安全窗**：`salvage_test.max_delta_loss < 0.01` 且对应事件 `delta_preview_loss ≤ 0`。  
3. **类别鲁棒性**：`class_metrics` 显示关键类别的 precision/recall 没有系统性下降。  
4. **定向灭活证据**：`prune_events` 中 target filters 的重要性均低于全层均值，并附上箱线图。  
5. **扰动对照**：不同随机种子同层的热力图标准差 < 0.1，可在附录贴出差异热图。

满足以上 5 点，即可在论文/报告中声称“物理剪枝删除的确是无效或冗余神经元/权重”，并给出全套可复现的佐证。

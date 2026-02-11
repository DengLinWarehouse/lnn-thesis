## 数据集、划分与类别映射（必须记录的实验事实）

本工程使用 `torchvision.datasets.ImageFolder` 组织数据。为了保证论文实验可复现，本页强调三条必须记录的“实验事实”：

1) 数据目录结构  
2) 训练/验证（/测试）划分规则  
3) 类别映射 `class_to_idx`

---

## 1. 推荐数据目录结构（ImageFolder）

```
data/
└── input_data/
    ├── COVID/
    ├── NORMAL/
    └── Viral_Pneumonia/
```

对应配置字段：
- `data.data_root`
- `data.num_classes`

---

## 2. 类别映射（class_to_idx）为什么必须记录

`ImageFolder` 的 `class_to_idx` 由**目录名排序**决定。不同机器/不同解压方式/不同大小写都可能改变排序，从而导致：

- 你以为的 “0=COVID” 变成了 “0=NORMAL”
- 训练日志与混淆矩阵的解释全部失效

**建议**：每次实验把 `class_to_idx` 写入实验输出（summary 或单独 json），并在论文数据集小节写明。

---

## 3. 划分策略（train/val）

本工程默认通过配置控制：

- `data.train_ratio`
- `experiment.seed`

建议：
- 划分时使用固定 seed 的随机划分（或固定文件列表）
- 任何改变划分规则的实验，都必须在实验描述与 tags 中标注

---

## 4. 数据增强（augmentation）作为“实验因素”的处理建议

增强策略对医学影像任务影响很大，但也容易造成“实验不可对比”。建议：

1. 先固定增强策略，跑完 Base/Life/Sparse/Unified 主对比
2. 如需做增强消融，把它当作独立实验维度，并明确写入配置快照

对应配置字段：
- `data.augmentation.*`


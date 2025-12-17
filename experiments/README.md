# LNN 实验结果目录

此目录用于存储所有训练实验的输出文件，采用规范化的目录结构。

## 目录结构

```
experiments/
├── README.md                    # 本说明文件
├── cifar_resnet/               # CIFAR-10 ResNet 实验
│   ├── checkpoints/            # 模型检查点
│   │   ├── best_model.pt       # 最佳验证准确率的模型
│   │   └── final_model_*.pt    # 带时间戳的最终模型
│   ├── logs/                   # 训练日志
│   │   └── training_log_*.csv  # 带时间戳的训练日志
│   └── results/                # 可视化结果
│       └── *.png               # 训练曲线、参数演化图等
├── mnist_basic/                # MNIST 基础实验（待创建）
└── ...                         # 其他实验
```

## 文件命名规范

- **时间戳格式**: `YYYYMMDD_HHMMSS`
- **检查点**: `{type}_model_{timestamp}.pt`
- **日志**: `training_log_{timestamp}.csv`
- **图表**: `{metric}_{timestamp}.png`

## 检查点内容

每个 `.pt` 文件包含：

```python
{
    'epoch': int,                    # 保存时的 epoch
    'model_state_dict': dict,        # 模型权重
    'optimizer_state_dict': dict,    # 优化器状态
    'best_acc': float,               # 最佳准确率
    'config': dict,                  # 训练配置
    # ... 其他元数据
}
```

## 加载检查点示例

```python
import torch
from lnn.models import LifeResNet

# 加载检查点
checkpoint = torch.load('experiments/cifar_resnet/checkpoints/best_model.pt')

# 重建模型
config = checkpoint['config']
model = LifeResNet(
    num_classes=config['num_classes'],
    depth=config['depth']
)
model.load_state_dict(checkpoint['model_state_dict'])

print(f"Best Accuracy: {checkpoint['best_acc']:.2f}%")
```

## 清理旧实验

根目录下的以下文件应迁移到此目录：
- `best_resnet_model.pt` → `experiments/cifar_resnet/checkpoints/`
- `resnet_evolution_log.csv` → `experiments/cifar_resnet/logs/`


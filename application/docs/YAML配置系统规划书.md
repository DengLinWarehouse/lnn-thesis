# YAML 配置系统规划书

## LNN 肺炎CT影像识别项目 - 统一配置管理方案

**版本:** v1.1  
**创建日期:** 2026-01-27  
**更新日期:** 2026-01-27  
**状态:** ✅ 已实现

---

## 1. 现状分析

### 1.1 当前配置方式

| 配置方式 | 文件 | 问题 |
|----------|------|------|
| Python字典 | `configs/lnn_config.py` | 修改需编辑代码，无法快速切换配置 |
| argparse参数 | `train_*.py` | 命令行参数过多，难以管理和复现 |
| 硬编码 | 各处散落 | 难以追踪，容易遗漏 |

### 1.2 痛点汇总

```
┌─────────────────────────────────────────────────────────────┐
│ 痛点1：参数修改繁琐                                          │
│   - 每次实验需要修改代码或输入大量命令行参数                   │
│   - 容易出错，难以追溯历史配置                                │
├─────────────────────────────────────────────────────────────┤
│ 痛点2：实验复现困难                                          │
│   - 无法保存完整的实验配置快照                                │
│   - 对比不同实验时难以确定参数差异                            │
├─────────────────────────────────────────────────────────────┤
│ 痛点3：配置分散                                              │
│   - 训练参数、模型参数、进化参数分布在不同文件                 │
│   - 新增功能（如方案A）需要修改多处代码                       │
├─────────────────────────────────────────────────────────────┤
│ 痛点4：批量实验不便                                          │
│   - 超参数搜索需要手动修改配置                                │
│   - 无法通过简单方式运行多组实验                              │
└─────────────────────────────────────────────────────────────┘
```

### 1.3 现有训练脚本参数统计

| 脚本 | 参数数量 | 主要参数类别 |
|------|----------|-------------|
| `train_unified_life_resnet.py` | 10+ | epochs, lr, 剪枝率, 方案A等 |
| `train_life_resnet.py` | 8+ | epochs, lr, 剪枝率等 |
| `train_sparse_life_resnet.py` | 10+ | epochs, lr, 连接剪枝率等 |

---

## 2. 设计目标

### 2.1 核心目标

1. **一文件一实验**：每个实验对应一个YAML配置文件，完整记录所有参数
2. **零代码修改**：切换实验只需切换配置文件，无需修改任何代码
3. **继承与覆盖**：支持配置继承，减少重复定义
4. **命令行覆盖**：支持命令行临时覆盖配置文件中的参数
5. **自动记录**：训练结束后自动保存完整配置快照

### 2.2 功能需求

| 功能 | 优先级 | 说明 |
|------|--------|------|
| YAML配置文件解析 | P0 | 核心功能 |
| 配置继承（_base_） | P0 | 减少重复，支持变体实验 |
| 命令行覆盖 | P0 | 快速调试 |
| 配置验证 | P1 | 防止配置错误 |
| 配置快照保存 | P1 | 实验复现 |
| 配置diff对比 | P2 | 实验对比 |
| 超参数搜索集成 | P2 | 批量实验 |

---

## 3. YAML 配置文件结构设计

### 3.1 目录结构

```
基于ResNet的肺炎CT影像识别/
├── configs/
│   ├── _base_/                          # 基础配置（可继承）
│   │   ├── default.yaml                 # 全局默认配置
│   │   ├── model/
│   │   │   ├── unified_life_resnet50.yaml
│   │   │   ├── life_resnet50.yaml
│   │   │   └── sparse_life_resnet50.yaml
│   │   ├── dataset/
│   │   │   └── covid_ct.yaml
│   │   ├── schedule/
│   │   │   ├── cosine_100e.yaml
│   │   │   └── cosine_50e.yaml
│   │   └── evolution/
│   │       ├── standard.yaml
│   │       └── filter_aware.yaml        # 方案A配置
│   │
│   ├── experiments/                     # 具体实验配置
│   │   ├── unified_baseline.yaml        # 统一进化基线
│   │   ├── unified_filter_aware.yaml    # 方案A实验
│   │   ├── ablation_alpha_0.3.yaml      # 消融实验
│   │   ├── ablation_alpha_0.5.yaml
│   │   └── ablation_alpha_0.7.yaml
│   │
│   └── README.md                        # 配置使用说明
```

### 3.2 基础配置文件示例

#### `_base_/default.yaml` - 全局默认配置

```yaml
# ============================================================
# LNN 训练默认配置
# ============================================================
# 说明：所有实验配置都应继承此文件
# 使用方式：在实验配置中添加 _base_: ['_base_/default.yaml']

# ---------- 实验元信息 ----------
experiment:
  name: null                    # 实验名称（必填）
  description: ""               # 实验描述
  tags: []                      # 标签，用于分类和搜索
  seed: 42                      # 随机种子
  
# ---------- 设备配置 ----------
device:
  type: auto                    # auto | cuda | cpu
  gpu_id: 0                     # GPU编号
  amp: false                    # 混合精度训练
  num_workers: 0                # 数据加载线程数（Windows建议0）

# ---------- 数据配置 ----------
data:
  dataset: covid_ct             # 数据集名称
  data_root: ./data/input_data  # 数据根目录
  num_classes: 3                # 分类数
  batch_size: 32                # 批次大小
  train_ratio: 0.9              # 训练集比例
  input_size: 224               # 输入图像尺寸
  augmentation:
    enabled: true
    random_crop: true
    random_flip: true
    rotation_range: 15
    brightness_range: [0.8, 1.2]
    contrast_range: [0.8, 1.2]

# ---------- 模型配置 ----------
model:
  type: UnifiedLifeResNet50     # 模型类型
  in_channels: 3                # 输入通道数
  pretrained: false             # 是否使用预训练权重
  
# ---------- 训练配置 ----------
training:
  epochs: 100                   # 训练轮数
  
  optimizer:
    type: Adam                  # Adam | SGD | AdamW
    lr: 0.001                   # 学习率
    weight_decay: 0.0001        # 权重衰减
    # Adam专用
    betas: [0.9, 0.999]
    # SGD专用
    momentum: 0.9
    nesterov: true
    
  scheduler:
    type: cosine                # cosine | step | plateau | none
    # cosine专用
    T_max: null                 # 默认等于epochs
    eta_min: 0.00001
    # step专用
    step_size: 30
    gamma: 0.1
    # plateau专用
    patience: 5
    factor: 0.5
    
  warmup:
    enabled: true
    epochs: 5                   # 预热轮数
    
  early_stopping:
    enabled: true
    patience: 15
    min_delta: 0.001
    monitor: val_acc            # val_acc | val_loss
    
# ---------- 进化配置 ----------
evolution:
  enabled: true                 # 是否启用进化
  
  # 进化调度
  scheduler:
    type: adaptive              # adaptive | fixed | none
    exploration_ratio: 0.3      # 探索期占比
    convergence_ratio: 0.5      # 收敛期占比（精调期=1-收敛期）
    
  # 剪枝配置
  pruning:
    connection_ratio: 0.1       # 连接剪枝率
    filter_ratio: 0.0           # Filter主动剪枝率（默认0，依赖被动死亡）
    
  # 生长配置
  growth:
    connection_ratio: 0.05      # 连接生长率
    filter_ratio: 0.05          # Filter生长率
    
  # 被动死亡配置
  passive_death:
    enabled: true               # 是否启用被动死亡
    threshold: 0.0              # 死亡阈值（0=严格模式）
    
  # 🆕 方案A：Filter感知剪枝
  filter_aware:
    enabled: false              # 是否启用
    importance_weight: 0.5      # α参数 (0=纯连接, 1=纯Filter)
    
  # 保护机制
  protection:
    acc_drop_threshold: 0.10    # 准确率下降超过此值暂停进化
    min_filters: 4              # 每层最少保留的Filter数
    evolve_stem: false          # 是否进化stem层
    evolve_fc: false            # 是否进化FC层

# ---------- 输出配置 ----------
output:
  save_dir: ./experiments       # 保存根目录
  save_best: true               # 保存最佳模型
  save_last: true               # 保存最终模型
  save_interval: 10             # 定期保存间隔（轮）
  
  # 日志配置
  logging:
    level: INFO                 # DEBUG | INFO | WARNING | ERROR
    log_interval: 20            # 打印间隔（批次）
    tensorboard: false          # TensorBoard
    wandb: false                # Weights & Biases
    
  # 可视化
  visualization:
    plot_curves: true           # 绘制训练曲线
    plot_sparsity: true         # 绘制稀疏度变化
    save_format: png            # png | pdf | svg
```

#### `_base_/evolution/filter_aware.yaml` - 方案A配置

```yaml
# ============================================================
# 方案A：Filter感知连接剪枝配置
# ============================================================
# 继承此配置以启用方案A

evolution:
  filter_aware:
    enabled: true
    importance_weight: 0.5      # 默认α=0.5
    
  # 方案A下推荐的剪枝配置
  pruning:
    connection_ratio: 0.1       # 保持默认
    filter_ratio: 0.0           # 依赖被动死亡，不主动剪枝
    
  passive_death:
    enabled: true               # 必须启用
    threshold: 0.0              # 严格模式
```

### 3.3 实验配置文件示例

#### `experiments/unified_filter_aware.yaml` - 方案A完整实验

```yaml
# ============================================================
# 实验：统一进化 + Filter感知剪枝（方案A）
# ============================================================
# 用法：python train.py --config configs/experiments/unified_filter_aware.yaml

_base_:
  - ../_base_/default.yaml
  - ../_base_/model/unified_life_resnet50.yaml
  - ../_base_/evolution/filter_aware.yaml

experiment:
  name: unified_filter_aware_alpha05
  description: "统一进化ResNet-50，启用方案A（α=0.5）"
  tags: [unified, filter_aware, alpha_0.5]

training:
  epochs: 100
  optimizer:
    lr: 0.001

evolution:
  filter_aware:
    importance_weight: 0.5      # α参数
```

#### `experiments/ablation_alpha_0.7.yaml` - 消融实验

```yaml
# ============================================================
# 消融实验：α=0.7
# ============================================================
_base_:
  - ./unified_filter_aware.yaml   # 继承方案A基线

experiment:
  name: ablation_alpha_0.7
  description: "消融实验：测试α=0.7的效果"
  tags: [ablation, alpha]

evolution:
  filter_aware:
    importance_weight: 0.7        # 只覆盖α参数
```

---

## 4. 实现方案

### 4.1 核心模块设计

```
src/
├── configs/
│   ├── __init__.py
│   ├── config_loader.py        # 🆕 配置加载器
│   ├── config_validator.py     # 🆕 配置验证器
│   └── config_utils.py         # 🆕 配置工具函数
```

### 4.2 配置加载器核心代码

```python
# config_loader.py
import yaml
from pathlib import Path
from typing import Dict, Any, List, Optional
import copy

class ConfigLoader:
    """
    YAML配置加载器
    
    功能：
    1. 加载YAML配置文件
    2. 支持配置继承（_base_）
    3. 支持命令行覆盖
    4. 配置合并与深度更新
    """
    
    def __init__(self, config_dir: str = "./configs"):
        self.config_dir = Path(config_dir)
        
    def load(self, config_path: str, overrides: Optional[Dict] = None) -> Dict[str, Any]:
        """
        加载配置文件
        
        Args:
            config_path: 配置文件路径（相对于config_dir或绝对路径）
            overrides: 命令行覆盖参数
            
        Returns:
            合并后的配置字典
        """
        config_path = self._resolve_path(config_path)
        config = self._load_with_base(config_path)
        
        if overrides:
            config = self._deep_merge(config, overrides)
            
        return config
    
    def _load_with_base(self, config_path: Path) -> Dict[str, Any]:
        """递归加载基础配置"""
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
        
        # 处理继承
        if '_base_' in config:
            base_paths = config.pop('_base_')
            if isinstance(base_paths, str):
                base_paths = [base_paths]
            
            # 从基类开始合并
            merged = {}
            for base_path in base_paths:
                base_full_path = self._resolve_path(base_path, config_path.parent)
                base_config = self._load_with_base(base_full_path)
                merged = self._deep_merge(merged, base_config)
            
            # 当前配置覆盖基类
            config = self._deep_merge(merged, config)
        
        return config
    
    def _deep_merge(self, base: Dict, override: Dict) -> Dict:
        """深度合并两个字典"""
        result = copy.deepcopy(base)
        for key, value in override.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = self._deep_merge(result[key], value)
            else:
                result[key] = copy.deepcopy(value)
        return result
    
    def _resolve_path(self, path: str, base_dir: Path = None) -> Path:
        """解析配置路径"""
        path = Path(path)
        if path.is_absolute():
            return path
        if base_dir:
            return (base_dir / path).resolve()
        return (self.config_dir / path).resolve()
```

### 4.3 统一训练入口

```python
# train.py - 新的统一训练入口
import argparse
from configs import ConfigLoader, ConfigValidator
from training import Trainer

def parse_overrides(args: List[str]) -> Dict:
    """解析命令行覆盖参数
    
    格式：--set key1.key2=value
    示例：--set training.epochs=50 --set evolution.filter_aware.enabled=true
    """
    overrides = {}
    for arg in args:
        if '=' in arg:
            key, value = arg.split('=', 1)
            keys = key.split('.')
            current = overrides
            for k in keys[:-1]:
                current = current.setdefault(k, {})
            # 类型推断
            current[keys[-1]] = infer_type(value)
    return overrides

def main():
    parser = argparse.ArgumentParser(description='LNN统一训练入口')
    parser.add_argument('--config', '-c', required=True, help='配置文件路径')
    parser.add_argument('--set', '-s', nargs='*', default=[], help='覆盖配置，格式: key.path=value')
    parser.add_argument('--dry-run', action='store_true', help='只打印配置，不执行训练')
    args = parser.parse_args()
    
    # 加载配置
    loader = ConfigLoader()
    overrides = parse_overrides(args.set)
    config = loader.load(args.config, overrides)
    
    # 验证配置
    validator = ConfigValidator()
    validator.validate(config)
    
    if args.dry_run:
        print(yaml.dump(config, allow_unicode=True, default_flow_style=False))
        return
    
    # 执行训练
    trainer = Trainer(config)
    trainer.run()

if __name__ == '__main__':
    main()
```

### 4.4 使用示例

```bash
# 使用配置文件训练
python train.py --config configs/experiments/unified_filter_aware.yaml

# 临时覆盖参数
python train.py --config configs/experiments/unified_filter_aware.yaml \
    --set training.epochs=50 \
    --set evolution.filter_aware.importance_weight=0.7

# 快速消融实验
for alpha in 0.3 0.5 0.7; do
    python train.py --config configs/experiments/unified_filter_aware.yaml \
        --set evolution.filter_aware.importance_weight=$alpha \
        --set experiment.name=ablation_alpha_$alpha
done

# 打印配置（不训练）
python train.py --config configs/experiments/unified_filter_aware.yaml --dry-run
```

---

## 5. 🆕 实验记录与数据分析系统

### 5.1 设计目标

自动记录每次实验的完整信息，支持后续数据分析和问题发现：

```
┌─────────────────────────────────────────────────────────────┐
│                    实验记录系统架构                          │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   训练开始                                                   │
│      ↓                                                      │
│   ┌──────────────────────────────────────────┐              │
│   │  自动记录：                               │              │
│   │  - 完整配置快照 (config.yaml)            │              │
│   │  - 系统环境信息 (environment.json)       │              │
│   │  - Git提交信息 (git_info.json)           │              │
│   └──────────────────────────────────────────┘              │
│      ↓                                                      │
│   训练过程                                                   │
│      ↓                                                      │
│   ┌──────────────────────────────────────────┐              │
│   │  实时记录：                               │              │
│   │  - 每轮指标 (metrics.csv)                │              │
│   │  - 进化统计 (evolution.csv)              │              │
│   │  - 稀疏度变化 (sparsity.csv)             │              │
│   └──────────────────────────────────────────┘              │
│      ↓                                                      │
│   训练结束                                                   │
│      ↓                                                      │
│   ┌──────────────────────────────────────────┐              │
│   │  汇总报告：                               │              │
│   │  - 实验摘要 (summary.json)               │              │
│   │  - 可视化图表 (plots/)                   │              │
│   │  - 模型检查点 (checkpoints/)             │              │
│   └──────────────────────────────────────────┘              │
│                                                             │
└─────────────────────────────────────────────────────────────┘
```

### 5.2 实验目录结构

```
experiments/
├── experiment_registry.json          # 🆕 实验注册表（全局索引）
│
├── unified_filter_aware_20260127_143052/
│   ├── config.yaml                   # 完整配置快照
│   ├── environment.json              # 运行环境信息
│   ├── git_info.json                 # Git版本信息
│   │
│   ├── logs/
│   │   ├── train.log                 # 训练日志（文本）
│   │   ├── metrics.csv               # 每轮指标
│   │   ├── evolution.csv             # 进化统计
│   │   └── sparsity.csv              # 稀疏度变化
│   │
│   ├── checkpoints/
│   │   ├── best.pth                  # 最佳模型
│   │   ├── last.pth                  # 最终模型
│   │   └── epoch_50.pth              # 定期保存
│   │
│   ├── plots/
│   │   ├── loss_curve.png            # 损失曲线
│   │   ├── accuracy_curve.png        # 准确率曲线
│   │   ├── sparsity_curve.png        # 稀疏度变化
│   │   ├── passive_deaths.png        # 被动死亡统计
│   │   └── lr_schedule.png           # 学习率变化
│   │
│   └── summary.json                  # 实验摘要报告
│
└── ablation_alpha_0.7_20260127_150000/
    └── ...
```

### 5.3 记录内容详细设计

#### 5.3.1 配置快照 (`config.yaml`)

```yaml
# 自动生成，包含所有最终使用的配置（继承+覆盖后）
# 用于实验复现

_meta:
  created_at: "2026-01-27 14:30:52"
  config_source: "configs/experiments/unified_filter_aware.yaml"
  command_line_overrides:
    - "evolution.filter_aware.importance_weight=0.7"

experiment:
  name: unified_filter_aware_alpha07
  # ... 完整配置 ...
```

#### 5.3.2 环境信息 (`environment.json`)

```json
{
  "timestamp": "2026-01-27T14:30:52",
  "system": {
    "platform": "Windows-10-10.0.26200",
    "python_version": "3.10.12",
    "hostname": "DESKTOP-XXX"
  },
  "hardware": {
    "cpu": "Intel Core i7-12700H",
    "gpu": "NVIDIA GeForce RTX 3050 Laptop GPU",
    "gpu_memory": "4096 MB",
    "cuda_version": "12.1",
    "cudnn_version": "8.9.0"
  },
  "packages": {
    "torch": "2.5.1",
    "torchvision": "0.16.0",
    "numpy": "1.24.3",
    "pyyaml": "6.0"
  }
}
```

#### 5.3.3 每轮指标 (`metrics.csv`)

```csv
epoch,train_loss,train_acc,val_loss,val_acc,lr,epoch_time,memory_used
0,1.2345,0.4523,1.1234,0.4821,0.001000,45.23,2048
1,0.9876,0.5678,0.8765,0.6012,0.000995,43.12,2100
2,0.7654,0.6789,0.7123,0.7045,0.000980,44.56,2150
...
```

#### 5.3.4 进化统计 (`evolution.csv`)

```csv
epoch,phase,pruned_connections,grown_connections,passive_deaths,filter_sparsity,connection_sparsity,compression_ratio
0,exploration,23456,11234,0,0.000,0.095,1.10
1,exploration,21345,10567,0,0.000,0.181,1.22
...
6,exploration,19876,9234,5,0.002,0.519,2.08
7,exploration,18234,8765,18,0.005,0.566,2.31
```

#### 5.3.5 实验摘要 (`summary.json`)

```json
{
  "experiment": {
    "name": "unified_filter_aware_alpha07",
    "status": "completed",
    "start_time": "2026-01-27T14:30:52",
    "end_time": "2026-01-27T16:45:23",
    "duration_hours": 2.24
  },
  "results": {
    "best_val_acc": 0.9234,
    "best_epoch": 87,
    "final_val_acc": 0.9189,
    "final_train_acc": 0.9456
  },
  "compression": {
    "initial_params": 23500000,
    "final_params": 2510000,
    "compression_ratio": 9.37,
    "connection_sparsity": 0.846,
    "filter_sparsity": 0.234
  },
  "evolution": {
    "total_passive_deaths": 1393,
    "total_pruned_connections": 20956455,
    "total_grown_connections": 10478228
  },
  "key_hyperparameters": {
    "lr": 0.001,
    "epochs": 100,
    "filter_aware_enabled": true,
    "filter_importance_weight": 0.7
  }
}
```

### 5.4 实验注册表 (`experiment_registry.json`)

全局索引，用于快速查询和对比实验：

```json
{
  "experiments": [
    {
      "id": "exp_001",
      "name": "unified_baseline",
      "path": "unified_baseline_20260127_100000",
      "status": "completed",
      "created_at": "2026-01-27T10:00:00",
      "tags": ["baseline", "unified"],
      "key_metrics": {
        "best_val_acc": 0.8956,
        "compression_ratio": 7.33,
        "filter_sparsity": 0.0
      }
    },
    {
      "id": "exp_002",
      "name": "unified_filter_aware_alpha05",
      "path": "unified_filter_aware_alpha05_20260127_120000",
      "status": "completed",
      "created_at": "2026-01-27T12:00:00",
      "tags": ["filter_aware", "alpha_0.5"],
      "key_metrics": {
        "best_val_acc": 0.9234,
        "compression_ratio": 9.37,
        "filter_sparsity": 0.234
      }
    }
  ],
  "last_updated": "2026-01-27T16:45:23"
}
```

### 5.5 数据分析工具

#### 5.5.1 实验对比脚本

```python
# tools/compare_experiments.py
"""
实验对比工具

用法：
    python tools/compare_experiments.py exp_001 exp_002
    python tools/compare_experiments.py --tag filter_aware
    python tools/compare_experiments.py --best-by val_acc --top 5
"""

def compare_experiments(exp_ids: List[str]) -> pd.DataFrame:
    """对比多个实验的关键指标"""
    registry = load_registry()
    
    results = []
    for exp_id in exp_ids:
        exp = registry.get_experiment(exp_id)
        summary = load_summary(exp['path'])
        results.append({
            'name': exp['name'],
            'val_acc': summary['results']['best_val_acc'],
            'compression': summary['compression']['compression_ratio'],
            'filter_sparsity': summary['compression']['filter_sparsity'],
            'passive_deaths': summary['evolution']['total_passive_deaths'],
            'duration': summary['experiment']['duration_hours'],
        })
    
    df = pd.DataFrame(results)
    print(df.to_markdown())
    return df
```

#### 5.5.2 超参数分析脚本

```python
# tools/analyze_hyperparams.py
"""
超参数影响分析

功能：
1. 分析某个超参数对结果的影响
2. 生成超参数-指标关系图
3. 发现最优超参数组合
"""

def analyze_alpha_effect():
    """分析α参数对被动死亡和准确率的影响"""
    experiments = registry.filter(tags=['ablation', 'alpha'])
    
    data = []
    for exp in experiments:
        summary = load_summary(exp['path'])
        config = load_config(exp['path'])
        data.append({
            'alpha': config['evolution']['filter_aware']['importance_weight'],
            'passive_deaths': summary['evolution']['total_passive_deaths'],
            'val_acc': summary['results']['best_val_acc'],
            'filter_sparsity': summary['compression']['filter_sparsity'],
        })
    
    df = pd.DataFrame(data)
    
    # 绘制关系图
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].plot(df['alpha'], df['passive_deaths'], 'o-')
    axes[0].set_xlabel('α (Filter Importance Weight)')
    axes[0].set_ylabel('Total Passive Deaths')
    
    axes[1].plot(df['alpha'], df['val_acc'], 's-')
    axes[1].set_xlabel('α')
    axes[1].set_ylabel('Best Val Accuracy')
    
    axes[2].plot(df['alpha'], df['filter_sparsity'], '^-')
    axes[2].set_xlabel('α')
    axes[2].set_ylabel('Filter Sparsity')
    
    plt.savefig('analysis/alpha_effect.png')
    return df
```

#### 5.5.3 问题诊断脚本

```python
# tools/diagnose.py
"""
实验问题诊断工具

自动检测常见问题：
1. 过拟合检测（train_acc >> val_acc）
2. 欠拟合检测（准确率长期不提升）
3. 进化异常（被动死亡过多/过少）
4. 梯度问题（loss突变）
"""

def diagnose_experiment(exp_path: str) -> Dict:
    """诊断实验问题"""
    metrics = pd.read_csv(f"{exp_path}/logs/metrics.csv")
    evolution = pd.read_csv(f"{exp_path}/logs/evolution.csv")
    
    issues = []
    
    # 1. 过拟合检测
    final_gap = metrics.iloc[-1]['train_acc'] - metrics.iloc[-1]['val_acc']
    if final_gap > 0.1:
        issues.append({
            'type': 'overfitting',
            'severity': 'warning' if final_gap < 0.2 else 'error',
            'message': f'训练/验证准确率差距过大: {final_gap:.1%}',
            'suggestion': '考虑增加正则化或减少训练轮数'
        })
    
    # 2. 被动死亡检测
    total_deaths = evolution['passive_deaths'].sum()
    if total_deaths == 0:
        issues.append({
            'type': 'no_passive_death',
            'severity': 'info',
            'message': '未触发任何被动死亡',
            'suggestion': '如果启用了方案A，考虑增加α参数'
        })
    elif total_deaths > 2000:
        issues.append({
            'type': 'excessive_death',
            'severity': 'warning',
            'message': f'被动死亡过多: {total_deaths}',
            'suggestion': '可能导致模型容量不足，考虑降低α参数或增加生长率'
        })
    
    # 3. 训练不稳定检测
    loss_std = metrics['train_loss'].diff().std()
    if loss_std > 0.5:
        issues.append({
            'type': 'unstable_training',
            'severity': 'warning',
            'message': f'训练不稳定: loss标准差={loss_std:.3f}',
            'suggestion': '考虑降低学习率或增加warmup轮数'
        })
    
    return {
        'experiment': exp_path,
        'issues': issues,
        'health_score': max(0, 100 - len(issues) * 20)
    }
```

### 5.6 可视化仪表板（可选）

提供一个简单的Web界面来浏览实验结果：

```python
# tools/dashboard.py
"""
实验仪表板（基于Streamlit）

功能：
1. 实验列表浏览
2. 指标曲线可视化
3. 实验对比
4. 配置diff查看

启动：streamlit run tools/dashboard.py
"""

import streamlit as st

def main():
    st.title("LNN 实验仪表板")
    
    # 侧边栏：实验选择
    registry = load_registry()
    exp_names = [exp['name'] for exp in registry['experiments']]
    selected = st.sidebar.multiselect("选择实验", exp_names)
    
    # 主面板：对比视图
    if selected:
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("准确率曲线")
            fig = plot_accuracy_comparison(selected)
            st.pyplot(fig)
        
        with col2:
            st.subheader("稀疏度变化")
            fig = plot_sparsity_comparison(selected)
            st.pyplot(fig)
        
        # 指标对比表
        st.subheader("关键指标对比")
        df = compare_experiments(selected)
        st.dataframe(df)
```

### 5.7 配置文件更新

在 `_base_/default.yaml` 中添加记录配置：

```yaml
# ---------- 实验记录配置 ----------
recording:
  enabled: true                     # 是否启用自动记录
  
  # 记录内容
  save_config: true                 # 保存配置快照
  save_environment: true            # 保存环境信息
  save_git_info: true               # 保存Git信息
  
  # 指标记录
  metrics:
    interval: 1                     # 每N轮记录一次
    include:                        # 记录的指标
      - train_loss
      - train_acc
      - val_loss
      - val_acc
      - lr
      - epoch_time
      - memory_used
  
  # 进化记录
  evolution:
    enabled: true
    include:
      - pruned_connections
      - grown_connections
      - passive_deaths
      - filter_sparsity
      - connection_sparsity
  
  # 可视化
  plots:
    enabled: true
    format: png                     # png | pdf | svg
    dpi: 150
    include:
      - loss_curve
      - accuracy_curve
      - sparsity_curve
      - passive_deaths
      - lr_schedule
  
  # 实验注册
  registry:
    enabled: true
    auto_tag: true                  # 自动添加标签（如filter_aware）
```

---

## 6. 迁移计划

### 6.1 阶段划分

| 阶段 | 内容 | 预计耗时 | 优先级 |
|------|------|----------|--------|
| Phase 1 | 基础框架搭建 | 2-3小时 | P0 |
| Phase 2 | 配置文件编写 | 1-2小时 | P0 |
| Phase 3 | 统一训练入口 | 2-3小时 | P0 |
| **Phase 4** | **🆕 实验记录系统** | **3-4小时** | **P0** |
| **Phase 5** | **🆕 数据分析工具** | **2-3小时** | **P1** |
| Phase 6 | 现有脚本适配 | 1-2小时 | P1 |
| Phase 7 | 文档与测试 | 1小时 | P1 |
| **总计** | | **~15小时** | |

### 5.2 Phase 1 详细任务

1. **创建配置模块结构**
   - `src/configs/config_loader.py`
   - `src/configs/config_validator.py`
   - `src/configs/config_utils.py`

2. **实现核心功能**
   - YAML加载与解析
   - 配置继承（_base_）
   - 深度合并
   - 命令行覆盖

### 5.3 Phase 2 详细任务

1. **创建基础配置**
   - `_base_/default.yaml`
   - `_base_/model/*.yaml`
   - `_base_/evolution/*.yaml`

2. **创建实验配置**
   - 统一进化基线
   - 方案A实验
   - 消融实验模板

### 6.4 Phase 3 详细任务

1. **创建统一训练入口 `train.py`**
2. **实现配置到训练器的映射**
3. **保留命令行快速覆盖能力**

### 6.5 Phase 4 详细任务：实验记录系统 🆕

1. **创建实验记录器模块**
   - `src/utils/experiment_recorder.py` - 核心记录器
   - `src/utils/environment_info.py` - 环境信息收集
   - `src/utils/git_utils.py` - Git信息收集

2. **实现记录功能**
   - 配置快照保存（训练开始时）
   - 环境信息收集（系统、硬件、依赖版本）
   - Git信息收集（commit hash、分支、是否有未提交修改）
   - 每轮指标记录（CSV格式）
   - 进化统计记录（CSV格式）

3. **实现实验注册表**
   - 自动注册新实验
   - 实验索引和查询
   - 状态追踪（running/completed/failed）

4. **实现可视化生成**
   - 训练曲线自动绘制
   - 稀疏度变化图
   - 被动死亡统计图

### 6.6 Phase 5 详细任务：数据分析工具 🆕

1. **创建分析工具目录**
   - `tools/compare_experiments.py` - 实验对比
   - `tools/analyze_hyperparams.py` - 超参数分析
   - `tools/diagnose.py` - 问题诊断
   - `tools/export_results.py` - 结果导出

2. **实现对比功能**
   - 多实验指标对比表格
   - 对比曲线图生成
   - 配置diff展示

3. **实现分析功能**
   - 超参数-指标关系分析
   - 自动问题检测（过拟合、欠拟合、训练不稳定）
   - 最优超参数推荐

4. **（可选）实验仪表板**
   - 基于Streamlit的Web界面
   - 交互式实验浏览
   - 实时指标监控

### 6.7 向后兼容

原有训练脚本保留，添加配置文件加载能力：

```python
# 在原有 train_unified_life_resnet.py 中添加
parser.add_argument('--config', type=str, default=None, help='YAML配置文件')

# 如果指定了配置文件，优先使用配置文件
if args.config:
    config = ConfigLoader().load(args.config)
    # 将config转换为args
    args = merge_config_to_args(args, config)
```

---

## 7. 预期收益

### 7.1 效率提升

| 场景 | 当前方式 | 新方式 | 效率提升 |
|------|----------|--------|----------|
| 修改学习率 | 修改代码或长命令行 | 修改YAML一行 | 5x |
| 运行消融实验 | 手动修改多次 | 循环+--set | 10x |
| 复现实验 | 查找历史命令 | 加载保存的YAML | ∞ |
| 对比实验配置 | 手动比对 | diff两个YAML | 5x |
| **🆕 查看历史实验** | **翻看日志/记忆** | **查询注册表** | **∞** |
| **🆕 对比多实验结果** | **手动整理Excel** | **一条命令生成** | **20x** |
| **🆕 发现训练问题** | **人工分析曲线** | **自动诊断** | **10x** |

### 7.2 可维护性提升

- **配置集中管理**：所有参数在一处定义
- **版本控制友好**：YAML文件易于diff和merge
- **自文档化**：配置文件本身就是实验文档

### 7.3 🆕 数据价值提升

- **完整实验追溯**：任何历史实验都可追溯配置和结果
- **自动问题发现**：过拟合、欠拟合、训练不稳定等问题自动检测
- **超参数洞察**：发现超参数与结果的关系，指导后续实验
- **知识积累**：实验注册表成为项目知识库，避免重复实验

---

## 8. 决策点

请审阅以下关键设计决策：

### 7.1 配置文件格式

- [ ] **YAML**（推荐）：可读性强，支持注释，广泛使用
- [ ] JSON：简单但不支持注释
- [ ] TOML：Python友好但不如YAML流行

### 7.2 继承语法

- [ ] **`_base_`关键字**（推荐）：mmcv/mmdet风格，广泛使用
- [ ] `extends`关键字：更直观但非主流

### 7.3 命令行覆盖语法

- [ ] **`--set key.path=value`**（推荐）：Hydra风格，清晰
- [ ] `--key.path value`：更简洁但可能歧义

### 7.4 实现方案

- [ ] **纯Python实现**（推荐）：轻量，无额外依赖
- [ ] 使用Hydra：功能强大但依赖重
- [ ] 使用OmegaConf：灵活但需要额外学习

---

## 9. 审批

- [x] 同意执行
- [ ] 需要修改（请注明修改点）
- [ ] 暂不执行

**修改意见：** 无

---

## 10. 实现状态（2026-01-27 更新）

### 10.1 已完成模块

| 模块 | 文件 | 状态 | 说明 |
|------|------|------|------|
| 配置加载器 | `configs/config_loader.py` | ✅ 完成 | 支持YAML加载、继承、覆盖 |
| 配置验证器 | `configs/config_validator.py` | ✅ 完成 | 类型检查、范围验证、依赖检查 |
| 配置工具 | `configs/config_utils.py` | ✅ 完成 | 打印、diff、展平、还原等 |
| 默认配置 | `configs/_base_/default.yaml` | ✅ 完成 | 全局默认参数 |
| 模型配置 | `configs/_base_/model/*.yaml` | ✅ 完成 | 3种模型配置 |
| 进化配置 | `configs/_base_/evolution/*.yaml` | ✅ 完成 | 6种进化策略配置 |
| 实验配置 | `configs/experiments/*.yaml` | ✅ 完成 | 5个示例实验 |
| 统一训练入口 | `train.py` | ✅ 完成 | 基于配置的训练脚本 |
| 实验记录器 | `utils/experiment_recorder.py` | ✅ 完成 | 自动记录配置和指标 |
| 实验分析工具 | `tools/analyze_experiments.py` | ✅ 完成 | 对比、报告、敏感性分析 |

### 10.2 文件目录结构

```
src/configs/
├── __init__.py                    # 模块导出
├── config_loader.py               # 配置加载器
├── config_validator.py            # 配置验证器
├── config_utils.py                # 工具函数
├── _base_/
│   ├── default.yaml               # 默认配置
│   ├── model/
│   │   ├── unified_resnet50.yaml
│   │   ├── connection_resnet50.yaml
│   │   └── filter_resnet50.yaml
│   ├── evolution/
│   │   ├── connection_only.yaml
│   │   ├── filter_only.yaml
│   │   ├── unified_baseline.yaml
│   │   ├── filter_aware.yaml      # 方案A
│   │   ├── aggressive.yaml
│   │   └── conservative.yaml
│   └── schedule/
└── experiments/
    ├── unified_filter_aware.yaml  # 方案A实验
    ├── unified_baseline.yaml      # 统一进化基线
    ├── connection_evolution.yaml  # 连接级进化
    ├── alpha_ablation_03.yaml     # α消融实验
    └── alpha_ablation_07.yaml
```

### 10.3 使用方式

```bash
# 使用配置文件训练
python train.py --config configs/experiments/unified_filter_aware.yaml

# 配置文件 + 命令行覆盖
python train.py --config configs/experiments/unified_filter_aware.yaml training.epochs=50

# 验证配置（不实际训练）
python train.py --config configs/experiments/unified_filter_aware.yaml --validate-only

# Dry run（显示配置）
python train.py --config configs/experiments/unified_filter_aware.yaml --dry-run

# 实验分析
python tools/analyze_experiments.py list
python tools/analyze_experiments.py compare exp1 exp2
python tools/analyze_experiments.py report my_experiment
python tools/analyze_experiments.py alpha-analysis
```

### 10.4 验证结果

- [x] 配置加载测试通过
- [x] 配置继承测试通过
- [x] 命令行覆盖测试通过
- [x] 配置验证测试通过
- [x] 训练入口dry-run测试通过

---

*文档结束*


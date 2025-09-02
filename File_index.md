# 生命神经网络项目文件索引

## 项目结构与功能索引

```
LifeNeuralNetwork/                              # 项目根目录 - 生命神经网络与经典神经网络对比实验平台
├── 📁 analyze_logs.py                         # 训练日志分析和可视化工具
│   ├── load_log_data()                         # 加载JSON格式训练日志
│   ├── load_config_from_path()                 # 自动推断并加载配置文件
│   ├── extract_experiment_metadata()           # 提取实验元数据
│   ├── analyze_training_results()              # 分析训练结果和性能指标
│   ├── save_to_historical_csv()                # 保存实验结果到历史CSV文件
│   ├── analyze_and_plot()                      # 生成训练曲线和可视化图表
│   ├── analyze_multiple_experiments()          # 批量分析多个实验
│   └── aggregate_seeds()                       # 聚合多种子实验结果
│
├── 📁 classic_NN/                            # 经典神经网络基线实验模块
│   ├── 📁 configs/                           # 经典NN配置文件目录
│   │   ├── cifar100.yaml                      # CIFAR-100分类任务配置
│   │   ├── creditcardfraud.yaml               # 信用卡欺诈检测配置
│   │   └── ptb.yaml                           # Penn Treebank语言模型配置
│   │
│   ├── 📁 data/                              # 数据加载模块
│   │   └── cifar.py                           # CIFAR数据集加载和预处理
│   │       ├── make_cifar100_loaders()        # 创建CIFAR-100数据加载器
│   │       └── CifarDataset类                 # CIFAR数据集封装类
│   │
│   ├── 📁 experiments/                       # 实验结果存储目录
│   │   ├── 📁 cifar100/                      # CIFAR-100实验结果
│   │   │   ├── checkpoints/                   # 模型检查点存储
│   │   │   └── logs/                          # 训练日志文件
│   │   ├── 📁 credit/                         # 信用卡欺诈检测实验结果
│   │   └── 📁 ptb/                            # Penn Treebank实验结果
│   │
│   ├── 📁 models/                            # 经典神经网络模型定义
│   │   ├── backbones.py                       # 主干网络架构
│   │   │   ├── CnnSmall类                     # 小型CNN主干（CIFAR-100）
│   │   │   ├── TabMLPBackbone类               # 表格数据MLP主干（信用卡）
│   │   │   └── LstmSmall类                    # LSTM主干（PTB语言模型）
│   │   └── heads.py                           # 分类头网络
│   │       └── MLP类                          # 多层感知机分类头
│   │
│   ├── 📁 trainers/                          # 训练器模块
│   │   ├── cifar100.py                        # CIFAR-100训练器
│   │   │   ├── train()                        # 主训练函数
│   │   │   ├── build_model()                  # 构建CIFAR-100模型
│   │   │   └── _validate_model()              # 模型验证函数
│   │   ├── credit.py                          # 信用卡欺诈检测训练器
│   │   │   ├── train()                        # 主训练函数
│   │   │   ├── build_model()                  # 构建信用卡检测模型
│   │   │   ├── _load_credit_data()            # 加载和预处理信用卡数据
│   │   │   ├── _stratified_split()            # 分层抽样数据分割
│   │   │   ├── _standardize_features()        # 特征标准化
│   │   │   └── _compute_class_weights()       # 计算类权重
│   │   └── ptb.py                             # Penn Treebank训练器
│   │       ├── train()                        # 主训练函数
│   │       ├── build_model()                  # 构建PTB语言模型
│   │       ├── _PTBDataset类                  # PTB数据集封装
│   │       └── _load_ptb_tokens()             # 加载PTB词元序列
│   │
│   └── run_experiment.py                      # 经典NN实验启动脚本
│       └── main()                             # 主函数 - 解析参数并启动训练
│
├── 📁 common/                                  # 通用工具模块
│   ├── config.py                              # 配置管理工具
│   │   ├── load_config()                      # 加载YAML配置文件
│   │   ├── validate_config()                  # 验证配置完整性
│   │   ├── set_global_seed()                  # 设置全局随机种子
│   │   ├── get_device()                       # 获取计算设备（CPU/GPU）
│   │   └── ensure_dir()                       # 确保目录存在
│   │
│   ├── metrics.py                             # 评估指标计算
│   │   ├── classification_topk()              # Top-K准确率计算
│   │   ├── binary_cls_metrics()               # 二分类指标（精度/召回/F1）
│   │   ├── perplexity()                       # 困惑度计算（语言模型）
│   │   ├── binary_roc_auc()                   # ROC-AUC计算
│   │   └── binary_pr_auc()                    # PR-AUC计算
│   │
│   └── profiler.py                            # 性能分析工具
│       ├── StepStats类                        # 训练步骤统计信息
│       └── step_timer()                       # 训练步骤计时器
│
├── 📁 dataset/                               # 数据集存储目录
│   ├── 📁 CIFAR-100/                         # CIFAR-100图像分类数据集
│   │   └── cifar-100-python/                 # 原始CIFAR-100数据文件
│   ├── 📁 creditcardfraud/                   # 信用卡欺诈检测数据集
│   │   └── creditcardfraud.csv               # 信用卡交易数据CSV文件
│   └── 📁 PTB/                               # Penn Treebank语言模型数据集
│       ├── train.txt                         # 训练集文本
│       ├── valid.txt                         # 验证集文本
│       └── test.txt                          # 测试集文本
│
├── 📁 historical_data_analysis/                # 历史数据分析模块
│   ├── 📁 classic_NN_experiments/              # 经典NN实验历史数据
│   │   └── cifar100_experiments.csv             # CIFAR-100实验记录
│   ├── 📁 life_NN_experiments/                 # 生命NN实验历史数据
│   │   └── cifar100_experiments.csv             # CIFAR-100实验记录
│   ├── 📁 cleaned/                             # 清理后的历史数据
│   │   ├── all_experiments_cleaned.csv          # 所有实验汇总数据
│   │   ├── cifar100_experiments_cleaned.csv     # CIFAR-100清理数据
│   │   └── life_NN_experiments_all_cleaned.csv  # LNN所有实验数据
│   ├── 📁 examples/                            # 配置示例文件
│   │   ├── history_clean_config.yaml         # 历史数据清理配置
│   │   └── insights_config.yaml              # 数据洞察配置
│   ├── clean_and_merge_history.py            # 历史数据清理和合并工具
│   └── hyperparam_insights.py                # 超参数洞察分析工具
│
├── 📁 life_NN/                              # 生命神经网络（LNN）实验模块
│   ├── 📁 configs/                          # LNN配置文件目录
│   │   ├── cifar100.yaml                     # CIFAR-100分类任务配置（含LNN参数）
│   │   ├── creditcardfraud.yaml              # 信用卡欺诈检测配置（含LNN参数）
│   │   └── ptb.yaml                          # Penn Treebank语言模型配置（含LNN参数）
│   │
│   ├── 📁 data/                             # LNN数据加载模块
│   │   └── cifar.py                          # CIFAR数据集加载（与classic_NN相同）
│   │
│   ├── 📁 experiments/                      # LNN实验结果存储目录
│   │   ├── 📁 cifar100/                     # CIFAR-100实验结果
│   │   │   ├── checkpoints/                  # 模型检查点（支持动态结构）
│   │   │   └── logs/                         # 训练日志（含LNN统计信息）
│   │   ├── 📁 credit/                       # 信用卡欺诈检测实验结果
│   │   └── 📁 ptb/                          # Penn Treebank实验结果
│   │
│   ├── 📁 models/                            # LNN模型定义
│   │   ├── backbones.py                      # LNN主干网络架构
│   │   │   ├── CnnSmall类                    # 小型CNN主干（同classic_NN）
│   │   │   ├── TabMLPBackbone类              # 表格数据MLP主干（同classic_NN）
│   │   │   ├── LstmSmall类                   # LSTM主干（同classic_NN）
│   │   │   └── LifeCnnBackbone类             # 🆕 生命卷积CNN主干（支持动态剪枝）
│   │   │       ├── __init__()                # 4阶段渐进式卷积架构初始化
│   │   │       ├── forward()                 # 前向传播（3→512特征提取）
│   │   │       ├── get_life_stats()          # 获取所有卷积层生命统计
│   │   │       ├── step_all_life()           # 更新所有卷积层生命状态
│   │   │       └── _collect_life_layers()    # 收集管理生命卷积层
│   │   └── life_layers.py                    # LNN核心层实现
│   │       ├── LifeConv2d类                  # 🆕 具有生命机制的2D卷积层
│   │       │   ├── forward()                 # 卷积前向传播（含通道生命值更新）
│   │       │   ├── step_life()               # 通道生命值步进更新
│   │       │   ├── compact_out()             # 压缩输出（移除死亡通道）
│   │       │   ├── shrink_input_inplace()    # 就地收缩输入通道维度
│   │       │   ├── expand_input_inplace()    # 就地扩展输入通道连接
│   │       │   ├── grow_out()                # 输出层增长（添加新通道）
│   │       │   └── _attach_importance_hook() # 注册通道重要性计算hook
│   │       ├── LifeLinear类                  # 具有生命机制的线性层
│   │       │   ├── forward()                 # 前向传播（含生命值更新）
│   │       │   ├── step_life()               # 生命值步进更新
│   │       │   ├── compact_out()             # 网络压缩（移除死亡神经元）
│   │       │   ├── shrink_input_inplace()    # 就地收缩输入维度
│   │       │   ├── expand_input_inplace()    # 就地扩展输入连接
│   │       │   └── grow_out()                # 网络扩展（添加新神经元）
│   │       └── LifeSequential类              # LNN层序列容器（支持混合层）
│   │           ├── forward()                 # 序列前向传播
│   │           ├── step_life()               # 更新所有生命层（Linear+Conv2d）
│   │           ├── compact()                 # 压缩整个网络（支持混合层）
│   │           ├── regrow()                  # 网络重生（支持混合层）
│   │           └── get_lnn_stats()           # 获取网络级LNN统计信息
│   │
│   ├── 📁 trainers/                         # LNN训练器模块
│   │   ├── cifar100.py                       # CIFAR-100 LNN训练器
│   │   │   ├── train()                       # 主训练函数（支持backbone+head生命更新）
│   │   │   ├── build_model_from_cfg()        # 构建LNN模型（支持life_cnn选择）
│   │   │   ├── _build_dynamic_head_from_cfg() # 构建动态LNN分类头
│   │   │   └── _validate_model()             # LNN模型验证
│   │   ├── credit.py                         # 信用卡欺诈LNN训练器
│   │   │   ├── train()                       # 主训练函数（含LNN机制）
│   │   │   ├── build_model()                 # 构建LNN检测模型
│   │   │   └── _load_credit_data()           # 数据加载（同classic_NN）
│   │   └── ptb.py                            # Penn Treebank LNN训练器
│   │       ├── train()                       # 主训练函数（含LNN机制）
│   │       ├── build_model()                 # 构建LNN语言模型
│   │       └── _load_ptb_tokens()            # PTB数据加载（同classic_NN）
│   │
│   ├── 📁 utils/                            # LNN专用工具
│   │   └── surgery_utils.py                  # 网络手术工具函数（支持混合层）
│   │       ├── find_next_life_indices()      # 为生命层建立连接映射（Linear+Conv2d）
│   │       ├── capture_optimizer_snapshot()  # 捕获优化器状态快照
│   │       ├── rebuild_adam_with_state()     # 重建Adam优化器状态
│   │       ├── surgery_step()                # 统一手术操作（支持混合层）
│   │       └── migrate_optimizer_state()     # 优化器状态迁移
│   │
│   └── run_experiment.py                     # LNN实验启动脚本
│       └── main()                            # 主函数 - 解析参数并启动LNN训练
│
├── 📁 reference_materials/                  # 参考资料目录
│   ├── 📁 BriLLM0.5/                        # 类脑大语言模型参考实现
│   │   ├── brain.yaml                        # 大脑模型配置
│   │   ├── model.py                          # 模型定义
│   │   ├── train.py                          # 训练脚本
│   │   ├── infer_en.py                       # 英文推理脚本
│   │   ├── infer_zh.py                       # 中文推理脚本
│   │   └── 词汇表文件...                      # 多语言词汇表和分词器
│   └── 类脑大语言模型 BriLLM.pdf              # 理论文档
│
├── 📄 文档文件 (Documentation)
├── File_index.md                             # 📍本文件 - 项目文件索引
├── life_neural_network.md                    # LNN技术原理和设计文档
├── log.md                                    # 项目开发日志和问题记录
├── prompt.md                                 # 项目提示和说明文档
├── requirements.txt                          # Python依赖包列表
├── 训练模式操作手册.md                        # 训练命令和操作指南
├── 历史数据分析使用指南.md                    # 数据分析工具使用说明
├── 实验设计总结.md                           # 实验设计方法总结
├── YAML参数优化指南.md                       # 配置参数调优指南
├── 技术对比要点.md                           # LNN vs Classic NN技术对比
├── 生命神经网络.txt                          # LNN概念说明
└── 常用命令.txt                              # 常用操作命令集合
```

## 核心技术模块说明

### 🧠 LNN核心技术
- **LifeLinear层**: 实现神经元生命机制，支持动态剪枝和再生
- **LifeConv2d层**: 🆕 实现卷积通道生命机制，支持动态通道剪枝和再生
- **LifeCnnBackbone**: 🆕 生命卷积主干网络，4阶段渐进式特征提取
- **混合生命层支持**: 🆕 同时支持线性层和卷积层的生命机制
- **网络手术**: 定期执行神经元/通道死亡判断和网络结构压缩
- **优化器状态迁移**: 在网络结构变化时保持训练状态连续性

### 📊 数据分析系统
- **多任务指标支持**: 自动识别CIFAR-100(准确率)、PTB(困惑度)、Credit(AUC)
- **历史数据管理**: CSV格式存储，支持增量更新和批量分析
- **可视化生成**: 训练曲线、LNN结构变化图、性能对比图

### 🔧 训练系统
- **统一接口**: LNN和Classic NN使用相同的配置文件格式和训练流程
- **检查点管理**: 支持训练中断恢复，自动保存最佳模型
- **多模式支持**: 从头训练、继续训练、微调等多种训练模式

### 📈 评估体系
- **公平对比**: 确保LNN和Classic NN在相同条件下进行性能对比
- **多维度指标**: 准确率、效率、模型大小、训练时间等全方位评估
- **统计分析**: 多种子实验聚合，均值±标准差统计

## 文件命名约定

- **配置文件**: `<任务名>.yaml` (如 cifar100.yaml)
- **训练器**: `<任务名>.py` (如 cifar100.py)
- **检查点**: `epoch_xxx.pth`, `best_model.pth`, `latest.pth`
- **日志文件**: `training_data_<seed>.json`
- **历史数据**: `<任务名>_experiments.csv`

## 快速导航

| 功能需求 | 文件位置 | 关键函数 |
|---------|---------|---------|
| 开始训练 | `life_NN/run_experiment.py`<br>`classic_NN/run_experiment.py` | `main()` |
| 模型定义 | `life_NN/models/life_layers.py`<br>`life_NN/models/backbones.py`<br>`classic_NN/models/` | `LifeLinear`<br>`LifeConv2d`🆕<br>`LifeCnnBackbone`🆕<br>`CnnSmall` |
| 生命卷积配置 | `life_NN/configs/cifar100.yaml` | `backbone: life_cnn`🆕 |
| 分析结果 | `analyze_logs.py` | `analyze_and_plot()` |
| 调整配置 | `life_NN/configs/`<br>`classic_NN/configs/` | - |
| 查看日志 | `<model>/experiments/<task>/logs/` | - |
| 历史数据 | `historical_data_analysis/` | - |

## 🆕 生命卷积神经网络新功能

### 核心组件
- **LifeConv2d**: 支持动态通道剪枝的卷积层
- **LifeCnnBackbone**: 4阶段生命卷积主干网络
- **混合层支持**: LifeSequential同时管理Linear和Conv2d层

### 配置选项
```yaml
model:
  backbone: life_cnn  # 启用生命卷积网络
  life_cnn_config:
    channels: [64, 128, 256, 512]  # 各阶段通道数
    life_config: {...}  # 生命机制参数
```

### 预期优势
- 🎯 **更适合图像任务**: 卷积结构vs全连接结构
- 📈 **性能提升**: 预期CIFAR-100准确率从35%提升至>50%
- ⚡ **动态优化**: 自适应调整网络复杂度
- 💾 **计算效率**: 死亡通道不参与前向计算

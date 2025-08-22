## 对比实验设计日志

## 新增内容1 时间：初始化
-编辑人 DengLinWarehouse
依据：`life_neural_network.md` 与 `技术对比要点.md`

目录与产物约定：
- 生命神经网络（LNN）：配置与产物存放于 `life_NN/`，按任务分子目录 `experiments/<task>`。
- 经典神经网络（Baseline）：配置与产物存放于 `classic_NN/`，按任务分子目录 `experiments/<task>`。
- 数据集：已由用户提供，路径统一为 `dataset/` 下的各子目录。

本次新增配置：
1) CIFAR-100
   - LNN：`life_NN/configs/cifar100.yaml`
   - Baseline：`classic_NN/configs/cifar100.yaml`
2) PTB（Penn Treebank）
   - LNN：`life_NN/configs/ptb.yaml`
   - Baseline：`classic_NN/configs/ptb.yaml`
3) CreditCardFraud（表格二分类）
   - LNN：`life_NN/configs/creditcardfraud.yaml`
   - Baseline：`classic_NN/configs/creditcardfraud.yaml`

公平性与对齐：
- 种子：统一采用 {0,1,2,3,4}
- 训练配置：优化器/学习率/权重衰减/批大小/增强策略保持一致
- 对齐方式：固定步数（epochs）、固定时间（minutes）两种

LNN 手术节律（建议起点）：
- CIFAR-100：`surgery_interval_steps=200`，再生 `per_layer_fraction=0.05`，`max_new_total=256`
- PTB：`surgery_interval_steps=400`，再生 `per_layer_fraction=0.03`，`max_new_total=128`
- Credit：`surgery_interval_steps=300`，再生 `per_layer_fraction=0.04`，`max_new_total=64`

指标与记录：
- 训练：loss、top1/top5 或 ppl/AUC/F1、步均时间、吞吐、峰值显存、参数量、神经元数量、FLOPs（评估期采样）、手术日志（kill/regrow 数）
- 推理：延迟、吞吐、峰值显存、参数量、FLOPs

后续步骤：
- 根据 runner 解析 YAML 并执行训练；对分布式环境，统一在各 rank 应用相同手术决策
- 收敛后产出报告表（见 `技术对比要点.md` 第 9 节模板），并汇总到 `experiments/<task>/report.md`


## 新增内容2 时间：实现核心训练管线与通用组件
-编辑人 DengLinWarehouse
概述：按功能拆分新增通用组件、LNN 与 Baseline 两套训练管线与模型装配；CIFAR-100 路径可直接运行，PTB/信用卡任务提供训练骨架以便对接数据管线。

新增通用组件：
- `common/config.py`：YAML 读取、全局随机种子、目录创建
- `common/metrics.py`：Top-k、多指标二分类、困惑度
- `common/profiler.py`：训练步计时与峰值显存

LNN 侧：
- `life_NN/models/life_layers.py`：LifeLinear/LifeSequential（与文档一致的精简实现）
- `life_NN/models/backbones.py`：CnnSmall、TabMLPBackbone、LstmSmall
- `life_NN/models/heads.py`：LifeMLP（全部 LifeLinear，最后层可禁手术）
- `life_NN/data/cifar.py`：CIFAR-100 DataLoader
- `life_NN/trainers/cifar100.py`：CIFAR-100 训练器（在线 step_life + 周期 compact+regrow）
- `life_NN/trainers/ptb.py`：PTB 训练骨架（预留数据管线接口）
- `life_NN/trainers/credit.py`：表格任务训练骨架（预留数据管线接口）
- `life_NN/run_experiment.py`：读取 YAML 并按任务分发

Baseline 侧：
- `classic_NN/models/backbones.py`：CNN/TabMLP/LSTM
- `classic_NN/models/heads.py`：纯 MLP
- `classic_NN/data/cifar.py`：CIFAR-100 DataLoader
- `classic_NN/trainers/cifar100.py`：CIFAR-100 基线训练器
- `classic_NN/trainers/ptb.py`、`classic_NN/trainers/credit.py`：训练骨架
- `classic_NN/run_experiment.py`：读取 YAML 并按任务分发

运行方式：
- LNN：`python life_NN/run_experiment.py --config life_NN/configs/cifar100.yaml`
- Baseline：`python classic_NN/run_experiment.py --config classic_NN/configs/cifar100.yaml`
- PTB/信用卡任务同理（真实数据加载请接入各自 DataLoader）

后续补充：
- 完成 PTB 与 Credit 的数据加载器与评测输出；结构手术日志写入 `experiments/<task>/report.md`
- 若需分布式/AMP/compile，按文档降低手术频率并同步决策


## 新增内容3 模型数据形状调整
-编辑人 DengLinWarehouse

概述： 对 `classic_NN` 模块进行了代码风格、结构和可读性优化，吸取了 `life_NN` 调试过程中的经验，旨在提高代码可维护性和预防未来潜在问题。

具体更新：
- `classic_NN/models/backbones.py`: 为 `CnnSmall` 类及其 `__init__` 和 `forward` 方法添加了详细的文档字符串和行内注释，明确了每个操作的输入输出张量形状。
- `classic_NN/trainers/cifar100.py`: 提取了验证逻辑到独立的 `_validate_model` 辅助函数中，提高了 `train` 函数的模块化和可读性。同时，为 `build_model` 和 `train` 函数添加了详细的文档字符串和注释。
- `classic_NN/models/heads.py`: 为 `MLP` 类添加了更全面和清晰的文档字符串，详细解释了其作用和 `layers` 参数的含义。

## 新增内容4 时间：配置GPU加速训练
-编辑人 DengLinWarehouse

概述： 为生命神经网络（LNN）和经典神经网络（Baseline）项目配置了GPU加速训练支持，优化了代码，使其能够自动检测并利用可用的GPU。同时，成功解决了PyTorch在虚拟环境中的GPU安装问题。

具体更新：
- `common/config.py`: 新增了 `get_device()` 函数，用于集中式地判断和返回可用的计算设备（CUDA GPU 或 CPU），实现了设备选择的通用化。
- `life_NN/trainers/cifar100.py`, `life_NN/trainers/credit.py`, `life_NN/trainers/ptb.py`: 修改了这些训练器，使其在模型实例化和数据加载时，将模型和数据自动移动到 `get_device()` 返回的设备上进行计算，从而启用GPU加速训练。
- `classic_NN/trainers/cifar100.py`, `classic_NN/trainers/credit.py`, `classic_NN/trainers/ptb.py`: 类似地，修改了这些经典神经网络的训练器，使其也能自动适应并利用GPU进行训练。
- `life_neural_network.md`: 更新了文档中的 `demo_training_loop()` 示例，以反映在训练循环中使用 `get_device()` 进行GPU配置的实践。
- `环境配置`: 成功指导用户在 `life_nn` 虚拟环境中安装了与系统CUDA 12.3兼容的PyTorch (通过pip安装torch-2.5.1+cu121)，确保了GPU功能的正常启用。
- `运行方式`: 命令行运行方式保持不变，但训练脚本现在会自动检测并利用GPU进行加速。
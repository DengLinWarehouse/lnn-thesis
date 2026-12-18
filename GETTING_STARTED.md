# 从哪里开始

只想理解方案，可以直接读[研发过程](journey/00-motivation.md)或[早期和公开版本映射](journey/history.md)。以下命令根据仓库文件整理。本次归档未执行安装、训练、示例或测试。旧依赖没有在当前环境重新验证。请使用隔离环境，分别处理应用与核心库。

## 先看通用库，使用随机张量

从仓库根目录进入后期抽取的库，使用 Python 3.10 或更新版本。可选用适合自己设备的 PyTorch 安装方式。

```sh
cd afterword/pruning-core
python -m pip install -e ".[dev]"
python examples/minimal_dpp_hybrid_resnet.py
python -m pytest
```

查看[最小示例](afterword/pruning-core/examples/minimal_dpp_hybrid_resnet.py)和[历史验证记录](afterword/pruning-core/VALIDATION.md)。记录末尾的补验针对 CPU。当时的验证范围和本次归档检查分开看。

## 看毕业设计应用

从仓库根目录开始。在另一个 Python 环境中安装依赖。以下测试文件用合成张量检查导入和前向传播，不需要下载原始影像。

```sh
cd application
python -m pip install -r requirements.txt pytest
python -m pytest tests/test_imports_and_forward.py
```

应用的训练入口在 [src/train.py](application/src/train.py)，基线采用 [base_resnet50.yaml](application/src/configs/experiments/base_resnet50.yaml)。要训练，请先准备有权使用的数据并检查划分。类别目录与预处理见[应用说明](application/README.md)。在默认配置和命令行中核实数据路径，优先使用绝对路径。公开版已关闭历史影像下载地址。

以下命令将启动训练，仅在主动准备好数据与预算后使用。从应用根目录运行。

```sh
cd src
python train.py --config configs/experiments/base_resnet50.yaml data.data_root=/absolute/path/to/input_data data.auto_download=false
```

如果要比较两种方法，除了参数量，还应记录相同设备上的端到端耗时、峰值显存、数据划分、随机种子和训练预算。连接数更少时，部分计算路径仍可能构造稠密张量。

## 看演示系统

[演示说明](application/frontend/README.md)里的部分路径沿用旧布局。当前模型文件夹是 `application/frontend/models/`。请仅使用自己训练或可信来源的兼容权重。没有权重时不能完成实际推理。旧后端从自身目录向上推算模块位置，下面特意从应用的 `src` 目录启动，并用 `--app-dir` 指定服务目录。

从仓库根目录打开两个终端。第一个沿用应用 Python 环境。

```sh
cd application/src
python -m pip install -r ../frontend/server/requirements.txt
python -m uvicorn app:app --app-dir ../frontend/server --host 127.0.0.1 --port 8000
```

第二个终端需要 Node.js 和 npm。依赖版本以锁文件为准，历史前端仅建议在隔离的本地环境中查看。

```sh
cd application/frontend
npm ci
npm run dev -- --hostname 127.0.0.1
```

打开 [本机界面](http://127.0.0.1:3000)。不要提交用户影像或将此历史演示作为医疗服务部署。

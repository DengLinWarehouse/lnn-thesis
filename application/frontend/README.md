# 肺炎CT影像识别系统

基于双层动态物理剪枝的 ResNet 肺炎CT影像识别系统，对应论文 **第4章 4.5 演示界面设计**。

## 技术栈

| 层 | 技术 |
|---|---|
| 前端框架 | Next.js 15 (App Router) |
| 语言 | TypeScript |
| 样式 | Tailwind CSS 3 |
| 图表 | Recharts |
| 推理后端 | FastAPI + PyTorch |

## 项目结构

```
frontend/
├── app/                        # Next.js App Router 页面
│   ├── layout.tsx              # 根布局
│   ├── page.tsx                # 主页面（四区布局）
│   ├── globals.css             # 全局样式
│   └── api/predict/            # API 路由（转发到 Python 后端）
│       └── route.ts
├── components/                 # React 组件
│   ├── ImageUpload.tsx         # 输入区：拖拽上传 + 预览
│   ├── ModelSelector.tsx       # 控制区：模型选择 + 预测按钮
│   ├── PredictionResult.tsx    # 结果区：类别、置信度、耗时
│   └── ComparisonPanel.tsx     # 对比展示区：参数量、压缩比、历史记录
├── models/                     # 训练好的模型权重（专用目录）
│   └── 放置说明.txt
├── server/                     # Python 推理后端
│   ├── app.py                  # FastAPI 应用
│   └── requirements.txt
├── package.json
├── tsconfig.json
├── next.config.ts
├── tailwind.config.ts
└── postcss.config.mjs
```

---

## 环境要求

| 依赖 | 最低版本 | 说明 |
|---|---|---|
| **Node.js** | >= 18 | 推荐 20 LTS，用于运行 Next.js 前端 |
| **npm** | >= 9 | 随 Node.js 自带 |
| **Python** | >= 3.9 | 推荐 3.10+，用于运行 FastAPI 推理后端 |
| **PyTorch** | >= 2.0 | CPU 或 CUDA 均可，CUDA 推理更快 |
| **pip** | >= 21 | 用于安装 Python 依赖 |

> Windows 下推荐使用 **PowerShell** 或 **Git Bash** 执行以下命令。

---

## 一、放置模型权重

将训练好的 `.pth` 文件放入 `frontend/models/` 目录，按策略名命名：

```
frontend/models/
├── base.pth           # Base ResNet-50
├── life.pth           # FilterResNet（神经元级物理剪枝）
├── sparse.pth         # SparseLifeResNet（连接级物理剪枝）
├── unified.pth        # UnifiedLifeResNet（双层进化互补）
└── mobilenet.pth      # MobileNetV3-Small（轻量化对照）
```

也支持子目录形式：`models/unified/best_model.pth` 或 `models/unified/best.pth`。

权重文件格式（以下两种均可自动识别）：

```python
# 方式一：带字典包装（推荐，训练脚本默认输出格式）
torch.save({'model_state_dict': model.state_dict(), ...}, 'unified.pth')

# 方式二：纯 state_dict
torch.save(model.state_dict(), 'unified.pth')
```

---

## 二、启动 Python 推理后端

推理后端基于 FastAPI，负责加载模型并执行推理。

### 2.1 安装 Python 依赖

```bash
cd frontend/server
pip install -r requirements.txt
```

`requirements.txt` 包含：

| 包 | 用途 |
|---|---|
| fastapi | Web 框架 |
| uvicorn | ASGI 服务器 |
| python-multipart | 处理文件上传 |
| torch / torchvision | 模型推理 |
| Pillow | 图像读取与预处理 |

> 如果你已有 PyTorch 环境（如 conda 环境），可以跳过 `torch` / `torchvision` 的安装，只装其余包：
> ```bash
> pip install fastapi uvicorn python-multipart Pillow
> ```

### 2.2 启动后端服务

```bash
cd frontend/server
uvicorn app:app --host 127.0.0.1 --port 8000 --reload
```

启动成功后会看到类似输出：

```
推理后端启动，设备: cuda
项目根目录: D:\...\基于ResNet的肺炎CT影像识别
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### 2.3 验证后端

在浏览器访问 http://127.0.0.1:8000/health ，正常应返回：

```json
{"status": "ok", "device": "cuda"}
```

> `--reload` 参数仅用于开发阶段，代码修改后会自动重启。正式使用可去掉。

---

## 三、启动 Next.js 前端

### 3.1 安装 Node.js 依赖

```bash
cd frontend
npm install
```

首次安装约需 30 秒～1 分钟，会生成 `node_modules/` 和 `package-lock.json`。

### 3.2 开发模式启动

```bash
npm run dev
```

启动后终端输出：

```
▲ Next.js 15.x.x
- Local:   http://localhost:3000
```

打开浏览器访问 **http://localhost:3000** 即可使用。

### 3.3 生产模式构建与启动（可选）

如需部署或追求更快的页面加载速度：

```bash
npm run build    # 编译生产版本
npm run start    # 启动生产服务器（默认 http://localhost:3000）
```

---

## 四、完整启动流程（汇总）

```bash
# ① 放置模型权重到 frontend/models/ （参见第一节）

# ② 终端 1：启动推理后端
cd frontend/server
pip install -r requirements.txt        # 首次运行需要
uvicorn app:app --host 127.0.0.1 --port 8000 --reload

# ③ 终端 2：启动前端
cd frontend
npm install                            # 首次运行需要
npm run dev

# ④ 浏览器打开 http://localhost:3000
```

> **注意**：前端和后端需要**同时运行**。前端 API 路由会将推理请求转发到 `http://127.0.0.1:8000`。

---

## 界面功能

与论文中 **图4-4 演示界面设计图** 对应：

1. **输入区**：拖拽或点击上传 CT 图像，支持 JPG / PNG / BMP，上传后实时预览
2. **控制区**：选择推理模型（Base / FilterResNet / SparseLifeResNet / UnifiedLifeResNet / MobileNetV3-Small），点击"开始预测"
3. **结果区**：展示预测类别（正常肺部 / 病毒性肺炎 / 新冠肺炎）、置信度（含各类概率条）和推理耗时
4. **对比展示区**：五种模型参数量柱状图、综合指标表格（参数量 / 准确率 / 压缩比）、历史预测记录

---

## 常见问题

### Q: 点击预测后提示"无法连接推理后端"

确认 Python 后端是否已启动在 `127.0.0.1:8000`。可访问 http://127.0.0.1:8000/health 检查。

### Q: 后端启动报 `ModuleNotFoundError: No module named 'models'`

确认当前工作目录是 `frontend/server`，且项目根目录下的 `src/` 结构完整。后端会自动将 `src/` 加入 `sys.path`。

### Q: 选择某个模型后提示"模型加载失败"

说明 `frontend/models/` 中没有对应的权重文件。请参考第一节放置 `.pth` 文件。

### Q: 没有 GPU，能否使用？

可以。后端会自动检测设备，没有 CUDA 时回退到 CPU 推理，只是速度稍慢。

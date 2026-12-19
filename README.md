# 生命神经网络 · Life Neural Network

**训练结束后，模型还能继续学习吗？如果神经元会生长，也会死去，模型能不能自己决定需要多大？**

我学深度学习时问过老师，既然有些数值已经那么小了，直接删掉不就好了吗？后来，自己的电脑渐渐带不动更大的模型，我又看见一些轻量模型在特定任务上表现得很好。于是我想，能不能让一个网络在需要时长大，在专精一件事时缩小？

我给这个想法起了个很直白的名字，**小容量，大能量**。

这个仓库记录我的本科毕业设计。从一个三层网络的草图开始，我尝试在训练中增删神经元和连接，最终把双层动态物理剪枝用在 ResNet-50 肺炎影像分类实验中。模型能在训练中调整结构。训练结束后能否继续学习新任务，同时记住旧任务，仍是一个开放问题。

**[读我的初衷](journey/00-motivation.md) · [浏览 91 个历史提交](journey/history.md) · [查看代码入口](GETTING_STARTED.md) · [一起讨论](DISCUSSION.md)**

**5 分钟毕业设计手记**　[B 站看完整版](https://www.bilibili.com/video/BV11ZULzbEvr) · [YouTube 英文字幕版](https://www.youtube.com/watch?v=_fkFsVhLXrc) · [从开题到答辩](journey/04-evidence.md)

> **English** · Can a network grow when a task demands more capacity, then shrink as it specializes? This undergraduate project explores dynamic channel and connection pruning in PyTorch. [Start in English](README.en.md) or [share a counterexample](https://github.com/DengLinWarehouse/lnn-thesis/discussions).

## 一个让我改了方案的反例

一层卷积核里，绝大多数连接都被剪掉了，整个卷积核却几乎一个也没少。原因很直观。只要每个卷积核都还留着几条连接，就没有哪个能完整移除。试着放宽条件，另一种问题又出现了。上游一删，下游跟着少了输入，更多卷积核接连跌破阈值。

我最后试了另一条路。先选出少数对任务贡献较小的卷积核，再把更多的剪枝预算集中给它们。[当时的分析、被放弃的方案和修订](application/docs/LNN_统一进化问题诊断与解决方案_v2.md)都留在这里，包括一次把保留率当成剪除率的错误。

## 按研发过程阅读

| 时间 | 当时最想回答的问题 | 从这里进入 |
|---|---|---|
| 2025 年 8 月 | 数值小就可以删吗？删一行，谁要跟着改？ | [课堂上的问题](journey/00-motivation.md) |
| 8–10 月 | 神经元、整层、分支都能生长吗？ | [从三层草图到 64 与 65 的报错](journey/01-origins.md) |
| 11–12 月 | 突触对应什么？训练变慢还值得继续吗？ | [从神经元到单条连接](journey/02-connections.md) |
| 2026 年 1–4 月 | 两种方法分别有效，放在一起怎么更差了？ | [方案 A、A′、长训练崩溃与演示系统](journey/03-application.md) |
| 4–6 月 | 为什么不直接用轻量模型？哪些结论还能核对？ | [论文反馈、实验对照和后续抽取](journey/04-evidence.md) |

## 按代码阅读

| 入口 | 用途 |
|---|---|
| [应用工程](application/README.md) | 毕业阶段的实验入口、分析工具及演示界面 |
| [原始 LNN 实现](application/src/models/lnn/) | 神经元级、连接级与双层机制 |
| [实验配置](application/src/configs/experiments/) | 对照标准 ResNet、三种策略及消融配置 |
| [演示界面](application/frontend/README.md) | Next.js 和 FastAPI。需要自己准备兼容权重 |
| [通用剪枝库](afterword/pruning-core/README.md) | 后期抽出的 Python 包。可从[随机张量示例](afterword/pruning-core/examples/minimal_dpp_hybrid_resnet.py)开始 |
| [历史来源与版本对照](provenance/README.md) | 五套历史、原始分支、删减范围和提交映射 |

## 如何理解这里的结果

最终实验产生的 70 多 GB 原始数据已经由我删除。仓库不提供原始影像、训练权重、论文全文或逐次实验输出。旧文档中的准确率和压缩比来自各自的历史记录，无法用现有文件独立复核全部结果。部分旧文件名沿用 CT 的字样，原始影像模态仍待确认。**仅供算法研究和教学，不用于诊断或临床决策。**

第一父提交串起本次整理的章节，展开历史可查看五条原始研发路线。历史文档反映当时的理解，可能保留旧路径、推测或后来被修正的结论。建议先看[当前使用说明](GETTING_STARTED.md)。

## 来一起想一些大胆的问题

如果允许网络在夜里“睡一觉”，它应该重放旧经验、长出新结构，还是先删掉冗余？如果你认为整个生长机制都没有必要，什么样的对照实验最能说明这一点？

[在 GitHub Discussions 聊想法](https://github.com/DengLinWarehouse/lnn-thesis/discussions) · [提出具体问题](https://github.com/DengLinWarehouse/lnn-thesis/issues) · [参与贡献](CONTRIBUTING.md)

原创内容采用 [Apache-2.0](LICENSE)。原有 MIT 授权与第三方声明见 [NOTICE](NOTICE) 和 [许可范围](LICENSES/README.md)。

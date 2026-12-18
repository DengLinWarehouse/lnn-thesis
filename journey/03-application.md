# 03　两种剪枝各自有效，合起来为什么更差？

2026 年 1 月至 4 月，我把 [DynamicPhysicalSparsity 原型](https://github.com/DengLinWarehouse/lnn-thesis/commit/48c1adc05149c2e7b48c55370cb56769962131fb)里的剪枝和生长机制用到了 ResNet-50 上。任务是对肺炎相关影像做三分类。我想知道，模型能否在学习分类的同时，逐步缩小到适合这个任务的规模。

## 1 月，少了一个通道

我先把实验拆成三组。一组删掉整个卷积核，对应的输出通道也随之消失。一组只删卷积核内部的单条连接，保留其他权重。第三组把两者结合起来，先删连接，等某个卷积核的连接全部消失，再把它整个移除。

[1 月 6 日的问题记录](https://github.com/DengLinWarehouse/lnn-thesis/commit/ceddaca9d91fb7feac8f0f6389b44f6032c5f60b)里有一条报错。第四轮训练中，一个残差块的最后一层卷积只剩 2047 个输出通道，后面的批归一化层还存着 2048 份统计量。即使把两边对齐，残差相加时还要顾及另一条分支。当时提出的办法是让块内各层同步删减，保留块的输出宽度。

更难理解的是能跑完的那组实验。按[当时的三组对照记录](https://github.com/DengLinWarehouse/lnn-thesis/commit/ceddaca9d91fb7feac8f0f6389b44f6032c5f60b)，双层方案的分类表现和压缩程度都落后于单独剪枝。大量连接已经消失，整个卷积核却几乎一个都没少。

## 2 月，先想清楚要比什么

> 这段回顾也参考了同批保存的论文计划。公开历史不含计划原件。下面的链接定位当时的研发版本，表格和答辩问题在这里转述。

我在[一段自述](https://github.com/DengLinWarehouse/lnn-thesis/commit/7aeb39c036b8917252018c63cc7ac0048437db54)里写下了一个问题。

> 要压缩到什么程度才算好？

如果只盯着眼前的三分类任务，模型可能丢掉预训练时学到的通用视觉特征。我考虑过让使用者指定压缩目标，再据此分配探索和微调的轮数。可模型本来就在根据任务调整规模，硬设一个终点会不会干扰这种调整？[实验计划](https://github.com/DengLinWarehouse/lnn-thesis/commit/7aeb39c036b8917252018c63cc7ac0048437db54)里有一张表，打算用 ImageNette 检查压缩后的特征还能保留多少通用分类能力。表里对应的几格一直写着问号。

开题答辩时，老师问了另一个问题。既然最终想要一个小模型，为什么不直接用轻量模型？我把这条[答辩追问写进对照计划](https://github.com/DengLinWarehouse/lnn-thesis/commit/7aeb39c036b8917252018c63cc7ac0048437db54)，列出 MobileNetV2、MobileNetV3-Small 和 EfficientNet-B0，准备在相近参数规模下比较准确率、单张推理时间和显存占用。当时写下的是预期，后来表 5-13 里报告的取舍见[下一章](04-evidence.md)。

## 从方案 A 到 A′，让剪枝集中起来

[最初的分析](https://github.com/DengLinWarehouse/lnn-thesis/commit/7aeb39c036b8917252018c63cc7ac0048437db54)用了一个简化例子。一个接收 256 个输入通道的 3×3 卷积核有 2304 条连接。假设每条连接独立地以一半概率被剪掉，一轮就把它们全部剪光的概率只有 2⁻²³⁰⁴。实际剪枝按重要性排序，连接也有相关性。这个例子说明了一个可能的原因，不能用来估计真实训练中的删除概率。

放宽条件会怎样？[早期记录](https://github.com/DengLinWarehouse/lnn-thesis/commit/ceddaca9d91fb7feac8f0f6389b44f6032c5f60b)里试过只要剩余连接不超过 5% 就移除整个卷积核。第 28 轮还没有卷积核被移除，第 36 轮记录的卷积核稀疏度已达 74.2%。上游少一个输出，下游就少一组输入，更多卷积核跟着跨过阈值。

方案 A 给较弱卷积核里的连接更高的剪除优先级，但每个核仍可能各剩几条连接。2 月 13 日的[方案修订](https://github.com/DengLinWarehouse/lnn-thesis/commit/5a5831275a0b83b27afcd96d1660f4f0eb2e5d59)改用 A′，先选出一小批最弱的卷积核，把更多剪枝预算集中给它们。保留连接清零才移除的规则，同时限制每轮最多能移除多少个核。

同一次[实现检查](https://github.com/DengLinWarehouse/lnn-thesis/commit/5a5831275a0b83b27afcd96d1660f4f0eb2e5d59)还发现，训练入口漏装了收集梯度的钩子，卷积核的重要性分数全停在初始值 1。所有候选者同分，所谓“最弱”就失去了依据。修订文档明确排除了修复前的实验数据。它们能解释我为什么改方案，却证明不了新方案有效。

## 训练拉长以后

[2 月 25 日的长训练记录](https://github.com/DengLinWarehouse/lnn-thesis/commit/54ce9c793fcf25103ede91afcb47c60cd85f3cd9)里，部分试验在前十几轮就达到最佳表现，之后损失变成了 NaN。当时我怀疑集中剪除引发了大量补偿性生长，新长出的卷积核连接稀少，下一轮又容易被剪掉。只看最佳成绩就会漏掉后半段的崩溃。

我给进化过程加了稀疏度上限，精度骤降时暂停结构调整，损失出现非数值时提前终止训练。[下一轮实验手册](https://github.com/DengLinWarehouse/lnn-thesis/commit/71129ab55379edef5a0860bf5025e3693cdafb70)也把定向剪枝强度的搜索区间从 0.70–1.00 调整到 0.65–0.85。这些改动留下了应对失败的方法，长期稳定性仍需要完整训练曲线来判断。

## 3 至 4 月，把实验做成可比较的系统

3 月，一批训练在读图时就全部失败了。[排查记录](https://github.com/DengLinWarehouse/lnn-thesis/commit/5e3c168de5dcd645a36217dc38e74f68ef41155d)追到服务器上缺少数据目录，随后把检查各类别文件、先试一轮再启动整批任务写进了操作步骤。3 月 21 日加入的[演示界面](https://github.com/DengLinWarehouse/lnn-thesis/commit/205997439f524c70820c7ad87eb905e1d1dd0586)把影像上传、模型选择、分类结果、耗时和参数量对照放到了同一页。

4 月 18 日，[标准 ResNet-50 接入统一训练流程](https://github.com/DengLinWarehouse/lnn-thesis/commit/8df1f9457cce5ca2c82208f92abf22e1212ec75d)。第二天又补了[两组对照配置](https://github.com/DengLinWarehouse/lnn-thesis/commit/8b2e96f6d7cdd3cb77c909f4994a13e76640210d)，一组关闭随稀疏度调整进化力度的机制，另一组在结构变化后重置优化器状态。这样就能分别追问，训练的稳定性有多少来自调度，有多少来自保留先前积累的优化器状态。

## 留给读者

- 如果两种方法都能把模型缩到相同参数量，却在同一台设备上有不同的推理延迟，你会怎样重新设计与轻量模型的对照？
- 怎样区分一次准确率回落是结构调整后的短暂波动，还是剪枝和生长已经开始相互放大？你会同时记录哪些量？

[第四章 · 从论文对照到通用化](04-evidence.md)

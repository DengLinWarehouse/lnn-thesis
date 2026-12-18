# 从删掉一个神经元开始

## 2025 年 8 月，中间一层从 3 缩到 2，下一层怎么办？

最早的《生命神经网络.txt》画了一条很短的链，三层分别有 5、3、4 个神经元。假设中间一层死掉一个，下一层还等着接收 3 个输入，少掉的那个位置怎么办？[8 月 20 日的草图](https://github.com/DengLinWarehouse/lnn-thesis/commit/a81f485d2674319bccc3305af13525a741c0337b)留下了三种想法。直接删掉会使前后维度对不上。换成随机分发器可以凑齐输入，但分发器自己也有开销。第三种最值得试，让中间层真的从 3 缩到 2，尽量保住其余神经元已经学到的东西。

同一次提交里的[第一版设计](https://github.com/DengLinWarehouse/lnn-thesis/commit/a81f485d2674319bccc3305af13525a741c0337b)把决定删谁和动手删除分开了。训练时，用激活值和梯度的乘积估计贡献，平滑一段时间再标记候选，先用掩码暂停它的输出。等到约定的训练步，再从这一层的权重矩阵删一行，从下一层删对应的一列。这里已经有个成本问题。[两天后的技术对比](https://github.com/DengLinWarehouse/lnn-thesis/commit/7569de510e81460492677609602c610ea19ceb52)提醒，小模型本来就没多少冗余，反复搬动参数的开销可能超过省下的计算。

很快，问题出在了看不见的那部分。优化器也给每个权重存了一份训练状态。前一层缩了，后一层同时又长了，原先只按一个方向取出的动量就拼不起来。[8 月 28 日的排错记录](https://github.com/DengLinWarehouse/lnn-thesis/commit/e118d2783e10baa4b27ce479952314d3c5525d9b)给出的修复是同时按存活的输入和输出选列、选行，给新长出来的位置补零。能接着训练，取决于新矩阵里的每个位置能否找到它原来的历史。

## 9 月，先弄清楚实验在测什么

[9 月 3 日的对比日志](https://github.com/DengLinWarehouse/lnn-thesis/commit/3830824d9d0f6c0083aa6864d913b6e13ed7ab8d)里，CIFAR-100 上的早期结果很不好看，LNN 为 37.86%，对照模型为 52.38%。但两边的架构和训练条件也有差异。这组数字促使我先统一配置、检查差异。日志后面列出的改善幅度是预期，不能当作修复后的成绩。

还有一次，两个任务的训练损失每轮都是零。[9 月 19 日的修复记录](https://github.com/DengLinWarehouse/lnn-thesis/commit/ec9dcbc4d3824c49806843cc0f08680c9d4f39ed)解释了这些零是怎么来的。训练循环没有收集相应指标，写结果时直接填了 0.0，验证指标却照常更新。修复方案把统计移回训练循环。语言建模任务又有一层区别，它本来就不用这里的准确率。回头看，表格里至少要能分清三件事，测出来是零、漏采了、这个任务根本不算它。

这期间，研究范围还在往外扩。[最初的层生长设想](https://github.com/DengLinWarehouse/lnn-thesis/commit/f48241334df391ddd183cb1e6604baa207dd45db)之后，又有了[用准确率指导调整](https://github.com/DengLinWarehouse/lnn-thesis/commit/2a0b028be5c356cd3d2396262ad31c3d810e94de)和[让网络长出不同拓扑](https://github.com/DengLinWarehouse/lnn-thesis/commit/597602d85e57726366d20adb2f4daf2b83343494)的想法。《生命神经网络技术文档 3.0》[第 16.2 节](https://github.com/DengLinWarehouse/lnn-thesis/commit/f47f8073ee9f99ec1015c38ec26d278a2dbba376)转述了导师对思路深度、实现难度和已有研究利用程度的追问。文档随之把方案放到剪枝、稀疏训练和神经架构搜索中比较，也留下了哪些比较还需要实验来做。

## 10 月，长一个通道，牵动多少地方？

一次卷积层从 64 个通道长到 65 个，紧跟着的批归一化层却只有 64 份均值。[10 月 6 日的日志](https://github.com/DengLinWarehouse/lnn-thesis/commit/6dbadfd84e47a171e4467e771735395f0fe90ced)记下了接连出现的问题。补齐归一化参数后，还有移动平均统计量、主干和分类头的接口，以及同一层被重复更新的问题。三层草图里，删一行只要跟着删一列。到了有分支的网络里，怎么找全所有受影响的层，又保证每层只更新一次？

[8 月的实验设计](https://github.com/DengLinWarehouse/lnn-thesis/commit/8e76b1ab5b679b8daefd01a2c22bb7973b8cb18b)已经提到让网络依次适应多个任务。到 10 月，[技术路线图](https://github.com/DengLinWarehouse/lnn-thesis/commit/6dbadfd84e47a171e4467e771735395f0fe90ced)明确写到部署后继续在线优化结构，[新版文档](https://github.com/DengLinWarehouse/lnn-thesis/commit/2ccd9d1bf4c32fc1a86584514f655857266c0cf1)把分支网络的终身学习列入长期愿景。这个愿景和当时的进展还有距离。[同期集成测试总结](https://github.com/DengLinWarehouse/lnn-thesis/commit/86323dc129d5d6e9d1c87321129551010ca0c1e6)只记录了 15 项功能中的 7 项通过验证，单次训练中能增删结构，也回答不了学完新任务后还能记住多少旧知识。

## 12 月，把问题缩回神经元

另一条验证路线留在了独立的 LNN 仓库里。[12 月 13 日的设计说明](https://github.com/DengLinWarehouse/lnn-thesis/commit/6714c5494464924c546d8a8bc218a41c77de1953)把重点放回神经元级的物理删减与生长，用 Fisher 信息估计重要性，联合调整相邻层和优化器状态。[12 月 17 日保留的两份文档](https://github.com/DengLinWarehouse/lnn-thesis/commit/7c6266d94916ebfb2f1fa7f449b47e730885b776)里，MNIST 的压缩比在 `QUALITY_REPORT.md` 中为 2.16 倍，在 README 中为 3.5 倍。缺少能把两行数字对应到具体实验配置的记录，这里保留差异，暂不选其中一个当结论。

## 留给后续实验的两个问题

- 如果固定总训练时间，把结构调整、参数搬运和状态迁移都计入预算，动态缩小的网络在什么条件下能胜过从头训练的小网络？
- 如果让网络连续学习三个任务，每次调整后都重测旧任务，怎样区分新结构带来的收益和多训练了一段时间带来的收益？

[第二章 · 突触与单条连接](02-connections.md)

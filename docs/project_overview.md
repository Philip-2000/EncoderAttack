# Project Overview

## 项目在做什么

项目围绕一个核心问题展开：

给定一张真实图像及其标签，是否可以只优化生成器侧的输入状态，让生成器输出一张“在 encoder 表征空间中尽量接近真实图像”的图像。

当前实现支持两类生成器路径：

- `DiffusionGenerator`: 直接优化 `start_latents` 和 `prompt_embeds`。
- `GanGenerator`: 直接优化 StyleGAN3 的 `gan_ws`。

当前实现支持两类 encoder：

- `DinoEncoder`
- `PEEncoder`

## 核心运行闭环

主入口在 `EncoderAttack/experiment/experiment.py` 的 `Experiment.run()`，实际执行逻辑落在 `EncoderAttack/attack/attack_process.py`。

整体流程可以概括为：

1. 创建 `ImageNetImageDataset`，加载真实图片和标签。
2. 基于每张真实图片扩展出多个 `SampleData`，形成 `SampleDataset`。
3. 用目标 encoder 对真实图片编码。
4. 如果使用 diffusion，则对真实标签文本也做 embedding。
5. 创建 `AttackResultsBatch` 作为整个实验的结果容器。
6. 根据 generator 类型创建对应的 `RandomStatus`。
7. 初始化随机状态，并从候选中挑选更接近真实特征的初始点。
8. 进入 epoch 循环：
   - generator 前向生成图像
   - encoder 对生成图像编码
   - evaluator 计算指标
   - 使用 `image_embedding_loss` 回传梯度并更新随机状态
   - visualizer 输出统计图
   - attack result 持久化到磁盘

## 目录职责

### `EncoderAttack/`

核心运行时代码。

- `attack/`: 攻击循环与结果对象。
- `data/`: 真实样本对象、样本集、优化状态。
- `encoder/`: 目标表征模型封装。
- `generator/`: 生成器封装，包括 diffusion 和 StyleGAN3。
- `evaluator/`: 评价指标与可视化。
- `experiment/`: 顶层组装入口。

### `spec/`

结构化接口约束。这里不负责实现，只负责定义“哪些对象和字段是项目的稳定边界”。

### `docs/`

面向维护者的架构说明、接口说明和扩展说明。

### `test/`

测试用例。目前已有加载和编码测试；本次补充了针对 `spec/` 的契约测试。

## 关键对象关系

### 数据对象

- `ImageData`: 单张真实图像及标签。
- `SampleData`: 单个优化样本，引用 `ImageData`，并映射到某一组可优化状态。
- `SampleDataset`: 一组 `SampleData`，同时持有 `RandomStatus`。

### 运行对象

- `Encoder`: 把图像映射到特征空间。
- `Generator`: 把可优化状态映射到图像空间。
- `Evaluator`: 计算重建质量、分类器输出和特征距离。
- `Visualizer`: 将指标聚合成图表。
- `AttackProcess`: 串联整个攻击/反演过程。

### 结果对象

- `AttackResult`: 单个样本在单个 epoch 的结果快照。
- `AttackResults`: 单个样本的完整时间序列。
- `AttackResultsBatch`: 整个实验批次的所有样本结果。

## 现阶段的工程边界

当前仓库更接近“实验框架”而不是“稳定 SDK”，因此有几个明显边界：

1. 数据集目前默认绑定 `mini-imagenet`。
2. evaluator 默认依赖外部模型和 LPIPS 权重。
3. `AttackResult` 的持久化格式以 `.pt` 为主。
4. generator 的输出四元组是下游逻辑依赖的稳定接口，不能随意改变字段位置。

这些边界已经在 `spec/interface_contracts.py` 中显式化。
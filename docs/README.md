# EncoderAttack Docs

本文档目录面向当前仓库实现，不是假想设计稿。目标是把项目在做什么、模块如何协作、`spec/` 里定义了哪些稳定接口，压缩成一套可维护的工程文档。

## 文档索引

- `project_overview.md`: 项目目标、运行闭环、目录职责。
- `spec_contracts.md`: `spec/` 中的接口与数据结构约束。
- `extension_guide.md`: 新增 encoder / generator / dataset 时需要满足的契约。

## 一句话总结

`EncoderAttack` 不是传统意义上的分类模型训练工程，而是一个“生成器反演/攻击实验框架”：

1. 从真实图像数据集加载样本。
2. 用目标 encoder 提取真实图像特征。
3. 用 diffusion 或 StyleGAN3 生成候选图像。
4. 通过 encoder 特征距离、LPIPS、分类器结果等指标评价生成图像。
5. 反向更新生成器侧的随机状态，例如 diffusion latent、prompt embedding 或 GAN 的 `w`。

建议先阅读 `project_overview.md`，再看 `spec_contracts.md`。
# Extension Guide

本节描述如何在不破坏现有攻击流程的前提下扩展新模块。

## 新增 Encoder

新增 encoder 时至少满足以下约束：

1. 类名使用 `XxxEncoder`。
2. 提供 `name`、`device`、`encode()`。
3. `encode()` 的输出必须能与真实图像编码做 `mse_loss`。
4. 如果预处理会修改尺寸、范围或维度顺序，应在类内完成，不要把负担推给 `AttackProcess`。

建议同步更新：

- `spec/interface_contracts.py` 的 `SUPPORTED_ENCODERS`
- 本文档
- 对应测试

## 新增 Generator

新增 generator 时最关键的是保持返回值四元组稳定：

1. `images`
2. `image_encodings`
3. `text_embeddings | None`
4. `state`

其中第 4 个位置必须是当前优化状态，因为 `AttackProcess` 会把它记录进 `AttackResult.noise`。

还需要提供：

1. 生成路径对应的 `RandomStatus`
2. 初始化逻辑 `initialize_noise()`
3. 更新逻辑 `update(loss)`

建议同步更新：

- `spec/interface_contracts.py` 中的 generator output spec
- `SUPPORTED_GENERATORS`
- `SUPPORTED_RANDOM_STATUS`
- 新 generator 的 example 与测试

## 新增 Dataset

新增数据源时建议保持下面的最小能力集：

1. 能返回图像与标签。
2. 能构造 `ImageData`。
3. 能和 `SampleDataset` 一起工作。
4. 如果 evaluator 依赖分类标签，则要能提供稳定的 `label_id` 映射。

## 新增 Metric

新增评价指标时：

1. 在 `EvaluateResult.result` 中追加新字段。
2. 在 `spec/interface_contracts.py` 的 `ATTACK_METRIC_KEYS` 中同步登记。
3. 在 `docs/spec_contracts.md` 中描述该字段含义。
4. 视情况补充 visualizer 的聚合展示。

## 推荐扩展顺序

按当前仓库约定，推荐始终使用下面顺序：

1. 先改 `spec/`，明确新增对象或字段。
2. 再改 `docs/`，说明用途与约束。
3. 再补 `test/`，锁定接口边界。
4. 最后再改 `EncoderAttack/` 的实现。
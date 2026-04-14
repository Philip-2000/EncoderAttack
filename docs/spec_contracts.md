# Spec Contracts

`spec/interface_contracts.py` 的目标，是把当前代码里隐式存在的契约显式化，方便后续扩展和重构时对齐。

## 1. 组件级接口

### Encoder contract

任何 encoder 都应满足：

- 提供 `name` 和 `device` 属性。
- 提供 `encode(images, dim_order, data_range, target_dim_order, target_data_range)` 方法。
- 输入可以是单张图像或 batch。
- 输出必须是可用于 `mse_loss` 的张量结构。

### Generator contract

任何 generator 都应满足：

- 提供 `name` 属性。
- 提供 `forward(sample_dataset_slice, encoder, generate_image, encode_image)` 方法。
- 返回值必须是固定四元组：
  1. `images`
  2. `image_encodings`
  3. `text_embeddings | None`
  4. `state`

说明：

- diffusion 路径中，`state` 对应 `start_latents`，`text_embeddings` 对应 `prompt_embeds`。
- GAN 路径中，`state` 对应 `gan_ws`，`text_embeddings` 固定为 `None`。

### Evaluator contract

任何 evaluator 都应满足：

- 提供 `name` 属性。
- 提供 `evaluate(attack_result, sample_dataset)` 方法。
- 负责向 `attack_result.evaluate_result.result` 填充统一 metric key。

### Visualizer contract

任何 visualizer 都应满足：

- 提供 `name` 属性。
- 提供 `visualize(attack_results_batch, epoch_id=-1)` 方法。

## 2. 数据结构级接口

### ImageData

稳定字段：

- `image`: `(H, W, C)`，范围 `[0, 255]`
- `label`
- `image_id`
- `image_encoding`
- `label_text_embedding`

### SampleData

稳定字段：

- `sample_id`
- `image_data`
- `sample_dataset`

派生访问字段：

- `start_latent`
- `prompt_embed`
- `gan_w`
- `image`
- `label`
- `label_id`
- `image_encoding`

### RandomStatus

当前有两种具体实现：

- `DiffusionStatus`
- `GanStatus`

它们的共同职责只有两件事：

1. 保存当前可优化状态。
2. 根据 loss 执行优化器更新。

## 3. 结果 schema

### EvaluateResult

当前稳定 metric key 顺序如下：

1. `gt_label_id`
2. `text_embedding_loss`
3. `text_embedding_closest_label_id`
4. `text_embedding_closest_label_same`
5. `LPIPS`
6. `classifier_result_id`
7. `classifier_result_same`
8. `image_embedding_loss`

后续如果新增指标，建议遵守两条规则：

1. 不删除已有 key。
2. 尽量只追加，不改名不重排。

### AttackResult

单个结果快照应至少包含：

- `epoch_id`
- `noise`
- `image`
- `text_embedding`
- `image_encoding`
- `evaluate_result`

当前主持久化格式为 `torch.save(.pt)`。

### AttackResultsBatch

批量结果对象负责：

- 持有所有样本的时间序列结果。
- 记录 encoder / generator / evaluator 名称。
- 在 epoch 末尾触发持久化与内存释放。

## 4. 默认实验参数

`spec/` 记录了一套与实现对齐的默认参数：

- `encoder_name = DinoEncoder`
- `generator_name = DiffusionGenerator`
- `timesteps = 20`
- `guidance_scale = 7.5`
- `labels_cnt = 32`
- `images_per_label = 4`
- `sample_data_per_image = 8`
- `epochs = 100`
- `initial_rate = 4`
- `batch_size = 64`

注意：CLI 脚本里的默认值和 `Experiment` 默认值不完全一致时，应以实际调用入口为准，必要时再统一。
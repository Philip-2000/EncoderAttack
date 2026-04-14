# AI 操作过程

1. 修改之前，请参考项目的大体结构，确保你对项目的整体架构有清晰的理解：

   - docs/ 包含文档
   - spec/ 包含数据结构定义
   - test/ 包含测试用例
   - EncoderAttack/ 包含核心代码

2. 构思需要扩展怎样的模块来实现预期的功能

3. 先编辑 spec/ 中的数据结构定义，确保数据结构的设计合理且满足需求

4. 根据新的数据结构，编辑 docs/ 中的文档，确保文档与数据结构保持一致

5. 根据刚才编辑的数据结构和文档，编写 test/ 中的测试用例，确保测试覆盖所有新功能和边界情况

6. 最后，编辑 EncoderAttack/ 中的核心代码，确保实现与数据结构和文档一致的功能


# AI 准则

1. 所有新数据结构必须更新：
   - spec/
   - docs/
   - test/

2. Generator 输出必须稳定（字段不可变）

3. 不允许修改 golden tests

4. 新数据源必须：
   - 提供 generator
   - 提供 example + test

## 命名规范（必须遵守）

1. 类名：
   - 使用 PascalCase
   - 必须是名词
   - 示例：DinoEncoder, GanGenerator

2. 函数 / 方法：
   - 使用 snake_case
   - 必须是动词开头
   - 示例：load_data, build_dataset

3. 属性：
   - 使用 snake_case
   - 必须是名词
   - 示例：video_path, question_text

4. 布尔变量：
   - 必须使用 is_/has_/should_ 前缀

5. 文件名：
   - 使用 snake_case
   - 文件名必须表达职责

6. Generator 类：
   - 必须命名为 XxxGenerator

7. Encoder 类：
   - 必须命名为 XxxEncoder

8. 不允许：
   - 使用拼音
   - 使用缩写（除非通用，如 id, url）

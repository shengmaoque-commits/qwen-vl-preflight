# Qwen-VL Preflight · 多图训练数据检查

[English](README.md) · [完整对话报告](examples/chat/report.md) · [逐行结果](examples/chat/rows.csv) · [逐图 token 区间](examples/chat/images.jsonl) · [验证方法](checks/README.md)

**开训前先查清楚，哪一行的第几张图会被截断。**

工具支持 Qwen2.5-VL、Qwen3-VL 的本地静态图片对话。可以在 CPU 上一次比较多组像素上限和序列长度。评测时不联网，无需模型权重或 GPU。

## 一个双图例子

用户输入 `Compare these <image> and <image>.`，助手回答 `Done.`。两张图片都是 1024×1024。采用 Qwen3-VL-2B-Instruct 的模板，假设序列保留前 1536 个 token。

| 每张图的像素上限 | 视觉 token 合计 | 完整长度 | 第二张图的区间 | 结果 |
| ---: | ---: | ---: | :--- | :--- |
| 1,048,576 | 2,048 | 2,070 | `[1035, 2059)` | 第二张图损失 523 个视觉 token |
| 262,144 | 512 | 534 | `[267, 523)` | 整条对话放得下 |

如果保留原分辨率并把序列上限改为 4096，这条示例同样能放下。OCR、小目标等任务需要保留细节，减小像素上限前应另外评估任务质量。

[LLaMA-Factory #6844](https://github.com/hiyouga/LlamaFactory/issues/6844) 有人询问怎样找出超过 cutoff_len 的样本。[Qwen3-VL #558](https://github.com/QwenLM/Qwen3-VL/issues/558) 讨论了多图微调时视觉特征和 token 数量不匹配的问题。截断是可能的原因之一，具体原因需要结合实际训练流程判断。

## 只用图片尺寸排查

使用 Python 3.9+。已安装 Git 可执行以下命令。也可下载源代码，在仓库根目录执行 `python -m pip install .`。

```powershell
python -m pip install git+https://github.com/shengmaoque-commits/qwen-vl-preflight.git
python -m qwen_vl_preflight --demo --out demo-report
```

演示的 5 条记录中故意放了 1 条缺图和 1 条占位符数量错误的样例。初步检查只算视觉 token 和每张图的两个起止标记。`over_minimum` 表示长度下限已经超过限制，`unresolved` 表示还需要完整分词才能判断。

换成自己的数据时，用训练配置中的像素数和序列上限。指定多个值会逐一组合检查。

```powershell
python -m qwen_vl_preflight --data train.jsonl --root data --model qwen3-vl --max-pixels 1048576 262144 --limit 1536 4096 --out preflight-report
```

## 加载本地分词器，定位完整对话的截断位置

在单独的虚拟环境中安装可选依赖，避免影响已有训练环境。`--tokenizer` 指向已下载的可信本地目录，里面要有 tokenizer.json、tokenizer_config.json 和对话模板。优先使用 chat_template.jinja，然后是 chat_template.json，最后是分词器内置模板。参见[仅获取分词器配置的步骤](checks/README.md)。

```powershell
python -m pip install "qwen-vl-preflight[chat] @ git+https://github.com/shengmaoque-commits/qwen-vl-preflight.git"
python -m qwen_vl_preflight --data train.jsonl --root data --model qwen3-vl --tokenizer ./Qwen3-VL-2B-Instruct --max-pixels 1048576 262144 --limit 1536 4096 --out chat-report
```

`--max-pixels` 指单张图片的像素面积上限。`--min-pixels` 在 Qwen3-VL 下默认取 65536，Qwen2.5-VL 下取 3136。请根据实际预处理设置覆盖默认值。`--decode` 会额外尝试解码图片像素，耗时更长。

## 数据格式

`.jsonl` 按物理行逐行读取。`.json` 需要顶层数组，整个文件会读入内存。图片路径相对于 `--root`，默认根目录为标注文件所在目录。只接受根目录内的相对路径，不会访问图片 URL。

```json
{"images":["a.png","b.png"],"messages":[{"role":"user","content":"Compare these <image> and <image>."},{"role":"assistant","content":"Done."}]}
```

也支持 `image` 和 `conversations` 组成的 ShareGPT 记录，以及带本地图片路径的结构化内容块。图片必须出现在用户轮次。纯文本记录、视频、音频、工具调用、多帧图片和需要按 EXIF 旋转的图像不在这个版本的支持范围内。

## 如何读结果

| 状态 | 含义 |
| :--- | :--- |
| invalid | 记录未参与计算。请查看 issue 字段，例如缺图、数量不一致、格式暂不支持 |
| lost_image | 指定图片的所有视觉 token 都被截掉 |
| split_image | 只保留了该图片的部分视觉 token |
| missing_vision_end | 视觉 token 完整，但紧跟的结束标记丢失 |
| tail_cut | 图片部分完整，后续文本或特殊标记被截断 |
| fits | 所选设置下可以容纳整条对话 |

- `rows.csv` 提供从 1 开始的行号、图片序号与检查结果。每条有效记录按参数组合各写一行，错误记录只写一次。
- `images.jsonl` 提供每张图的原始尺寸、缩放尺寸和视觉 token 数。完整对话模式额外输出从 0 开始、左闭右开的图片 token 区间。
- `report.md` 中的 Recovered 统计同一序列限制下，在第一档像素设置时超长、当前能完整放下的行数。这部分已经计入 Fits。
- `summary.json` 记录配置、版本、分词器文件哈希与汇总。报告不写入对话原文、样本 ID、图片路径或图像内容。分享前请检查元数据。
- `--strict` 在存在无效记录或任一设置下超长时写出报告并返回 1。仅出现 unresolved 时不会报错。程序不会删除样本或修改源文件。

**适用范围**为单条对话、不拼接、不增加生成提示、从右侧截断。工具保留文本空白。实际训练器若另行缩放、处理系统消息、逐轮裁剪、打包或掩码，结果可能不同。先和真实训练输入对照几行，再决定如何调整数据。

[28 条序列与 44 个视觉区间的逐例验证结果](checks/reference.json) · [MIT 许可证](LICENSE)。本项目由社区独立维护。

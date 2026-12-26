# VLM Preflight · 多模态训练数据检查

[English](README.md) · [下载交互演示](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.3.0/vlm-preflight-demo.html) · [逐行结果](examples/chat/rows.csv) · [逐图 token 区间](examples/chat/images.jsonl) · [验证方法](checks/README.md)

**在开训前找出缺图、占位符错误、重复样本和对话截断，定位到原始行号和图片序号。**

直接[下载单文件 HTML 演示](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.3.0/vlm-preflight-demo.html)，双击打开即可试用，支持中英文切换。检查自己的数据时在本地运行命令。检查和浏览报告均可离线完成，无需模型权重、GPU 或网页服务器。原有包名和命令继续可用。

![120 条合成样本的本地交互报告](examples/overview.zh-CN.png)

演示包含 120 条合成样本。点击「图片截断」可筛出 25 条记录，点第一行可查看第二张图丢失的视觉 token 数。把像素上限改为 524,288 后，图片截断筛选结果归零。点「重置」可看到仍有 10 条对话丢失尾部内容。

| 模式 | 可检查内容 | 检查真实数据时需要的预算参数 |
| --- | --- | --- |
| 默认或 `generic` | 文件、占位符、角色、回复、重复样本 | 无 |
| `qwen3-vl`、`qwen2.5-vl` | 通用检查、图像长度下界。加 `--tokenizer` 可定位完整对话中的截断位置 | `--max-pixels` 和 `--limit` |
| `llava-1.5` | 通用检查、336 像素裁剪配置下的图像长度下界 | `--limit` |
| `internvl3-hf` | 通用检查、448 像素分块配置下的图像长度下界 | `--limit` |

LLaVA 1.5 按每图 576 个视觉 token 计算。InternVL3-HF 对应 Transformers 4.57.6 的 InternVLProcessor，按 1 至 12 个分块计算，多块时另加缩略图，每块或缩略图 256 个 token，每图另计两个边界标记。两者都未计算对话文本长度。其他预处理配置需要单独验证。

## 直接读取 LLaMA-Factory 和 ms-swift 训练配置

安装[最新版本](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/latest)或按下方说明从源码安装。在平时启动训练的目录中运行对应命令。检查工具无需安装两套训练框架。

```powershell
vlm-preflight --llamafactory train.yaml --out factory-report
vlm-preflight --ms-swift args.json --out swift-report
```

两种入口都接受本地 YAML 或 JSON，可用 `--workdir` 指定训练时的工作目录。配置包含多个数据集时，每次用 `--dataset` 选一个，LLaMA-Factory 填注册名，ms-swift 填配置中的文件路径。

- LLaMA-Factory 读取 `dataset_info.json` 中的本地文件、列名和角色映射，识别 Alpaca、ShareGPT 和纯文本消息的 OpenAI 格式。使用 `media_dir`、`cutoff_len`、`image_min_pixels` 和 `image_max_pixels`。
- ms-swift 支持消息、问答和历史对话、列名映射、`max_length`、`max_pixels` 及 Qwen 的图像 token 上下限。自动补图片标记时会提醒检查图文顺序。
- 报告展示训练策略和逐图缩放过程。使用本地 `--tokenizer` 时，按 HF 模板模拟右截断。实际训练器可能丢弃整行、保护视觉 token 或按轮分配长度。工具不模拟采样、打包和标签掩码。

下载[带合成图片的示例包](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.3.0/vlm-preflight-recipes.zip)，解压进入目录，用上面的命令分别读取 `factory.yaml` 与 `swift.json`。也可直接下载 [LLaMA-Factory 报告](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.3.0/llamafactory-report.html)和 [ms-swift 报告](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.3.0/ms-swift-report.html)，双击打开。

[框架对照结果](checks/training-reference.json)覆盖 26 条对话、42 次图片引用。使用 LLaMA-Factory 0.9.5 和 ms-swift 4.6.2 的实际预处理代码，逐条核对消息、图片顺序、处理后尺寸和视觉 token 数。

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

检查自己的数据时，先运行通用检查，打开 `quality-report/report.html`。每次运行请使用新输出目录。

```powershell
vlm-preflight --data train.jsonl --root data --out quality-report
```

需要预算检查时，按实际模型选用一条命令。像素数和序列上限应与训练配置一致。指定多个值会逐一组合检查。

```powershell
python -m qwen_vl_preflight --data train.jsonl --root data --model qwen3-vl --max-pixels 1048576 262144 --limit 1536 4096 --out preflight-report
vlm-preflight --data train.jsonl --root data --model llava-1.5 --limit 2048 --out llava-report
vlm-preflight --data train.jsonl --root data --model internvl3-hf --limit 2048 --out internvl-report
```

## 加载本地分词器，定位完整对话的截断位置

在单独的虚拟环境中安装可选依赖，避免影响已有训练环境。`--tokenizer` 指向已下载的可信本地目录，里面要有 tokenizer.json、tokenizer_config.json 和对话模板。优先使用 chat_template.jinja，然后是 chat_template.json，最后是分词器内置模板。参见[仅获取分词器配置的步骤](checks/README.md)。

```powershell
python -m pip install "qwen-vl-preflight[chat] @ git+https://github.com/shengmaoque-commits/qwen-vl-preflight.git"
python -m qwen_vl_preflight --data train.jsonl --root data --model qwen3-vl --tokenizer ./Qwen3-VL-2B-Instruct --max-pixels 1048576 262144 --limit 1536 4096 --out chat-report
```

`--max-pixels` 指单张图片的像素面积上限。`--min-pixels` 在 Qwen3-VL 下默认取 65536，Qwen2.5-VL 下取 3136。请根据实际预处理设置覆盖默认值。`--decode` 会额外尝试解码图片像素，耗时更长。

## 数据格式

`.jsonl` 按物理行逐行读取。`.json` 需要顶层数组，整个文件会读入内存。`--data` 模式只接受相对于 `--root` 的图片路径，默认根目录为标注文件所在目录。框架配置模式额外接受位于图片根目录内的本机绝对路径。不会访问图片 URL。

```json
{"images":["a.png","b.png"],"messages":[{"role":"user","content":"Compare these <image> and <image>."},{"role":"assistant","content":"Done."}]}
```

也支持 `image` 和 `conversations` 组成的 ShareGPT 记录，以及带本地图片路径的结构化内容块。图片必须出现在用户轮次。纯文本记录、视频、音频、工具调用、多帧图片和需要按 EXIF 旋转的图像不在这个版本的支持范围内。

## 如何读结果

| 状态 | 含义 |
| :--- | :--- |
| checked | 仅完成数据质量检查，未判断序列长度 |
| over_minimum | 仅图像部分就已经超长 |
| unresolved | 图像部分未超长，仍需加上正文及模板才能判断 |
| invalid | 记录未参与计算。请查看 issue 字段，例如缺图、数量不一致、格式暂不支持 |
| lost_image | 指定图片的所有视觉 token 都被截掉 |
| split_image | 只保留了该图片的部分视觉 token |
| missing_vision_end | 视觉 token 完整，但紧跟的结束标记丢失 |
| tail_cut | 图片部分完整，后续文本或特殊标记被截断 |
| fits | 所选设置下可以容纳整条对话 |

- `report.html` 支持筛选、查看详情和导出所有符合条件的行，包含其他分页。「需要复核」汇总当前预算下无效、超长或有质量提醒的样本，每条只出现一次。浏览器会载入全部诊断信息，大数据集可用 `--no-html` 跳过网页。
- `quality.csv` 每条记录一行。仅对有效记录统计图片数和质量提醒。多项提醒可以同时出现，分别为缺少最终回复、回复只有空白字符、角色顺序异常、同一行重复引用图片路径、重复样本。这些提醒不会单独触发 `--strict` 失败。
- 判重依据为规范化消息和按顺序排列的路径字符串，忽略样本 ID，`duplicate_of` 指向首次出现的行号。不会比较像素或识别改名后的图片。每条不同的有效样本在内存中保留一个摘要索引。
- `rows.csv` 提供从 1 开始的行号、图片序号与检查结果。每条有效记录按参数组合各写一行，错误记录只写一次。
- `images.jsonl` 提供每张图的原始尺寸、缩放尺寸和视觉 token 数。完整对话模式额外输出从 0 开始、左闭右开的图片 token 区间。
- `report.md` 中的 Recovered 统计同一序列限制下，在第一档像素设置时超长、当前能完整放下的行数。这部分已经计入 Fits。
- `summary.json` 记录配置、版本、分词器文件哈希与汇总。报告不写入对话原文、样本 ID、图片路径或图像内容。分享前请检查元数据。
- `--strict` 在存在无效记录或任一设置下超长时写出报告并返回 1。仅出现 unresolved 时不会报错。程序不会删除样本或修改源文件。

**适用范围**为单条对话、不拼接、不增加生成提示、从右侧截断。工具保留文本空白。实际训练器若另行缩放、处理系统消息、逐轮裁剪、打包或掩码，结果可能不同。先和真实训练输入对照几行，再决定如何调整数据。

[28 条序列与 44 个视觉区间的逐例验证结果](checks/reference.json) · [20 个 LLaVA 和 InternVL 视觉预算验证结果](checks/visual-reference.json) · [MIT 许可证](LICENSE)。本项目由社区独立维护。

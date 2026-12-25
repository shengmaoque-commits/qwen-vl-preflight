# Qwen-VL Preflight

[![Tests](https://github.com/shengmaoque-commits/qwen-vl-preflight/actions/workflows/tests.yml/badge.svg)](https://github.com/shengmaoque-commits/qwen-vl-preflight/actions/workflows/tests.yml)
[中文指南](README.zh-CN.md) · [Example report](examples/chat/report.md) · [Row diagnostics](examples/chat/rows.csv) · [Reference checks](checks/README.md)

**Find the row and image that a sequence limit would cut before you start fine-tuning.**

Check local Qwen2.5-VL or Qwen3-VL image chats on CPU. Sweep pixel caps and sequence lengths in one pass. The CLI reads image headers and can optionally use a local tokenizer and chat template. It needs no GPU, model weights or network access.

## What does a cut look like?

Take two 1024 × 1024 images, a user message `Compare these <image> and <image>.` and an assistant reply `Done.` With the Qwen3-VL-2B-Instruct template and a right-truncation limit of **1536**, the second image loses 523 of its 1024 image tokens.

| Pixels per image, cap | Image tokens | Full length | Image 2 span | Outcome |
| ---: | ---: | ---: | :--- | :--- |
| 1,048,576 | 2,048 | 2,070 | `[1035, 2059)` | `split_image` |
| 262,144 | 512 | 534 | `[267, 523)` | `fits` |

The same input with Qwen2.5-VL-3B-Instruct takes 2625 and 681 tokens respectively. Lowering the cap can discard important detail. Compare a longer sequence limit as well, particularly for OCR and small objects.

Questions about [identifying long samples in LLaMA-Factory](https://github.com/hiyouga/LlamaFactory/issues/6844) and [image feature/token mismatches during multi-image training](https://github.com/QwenLM/Qwen3-VL/issues/558) motivated this tool. Truncation is one possible cause. The check models a **single unpadded chat, right truncation, no generation prompt**. It cannot establish the cause of a training crash by itself.

## Quick start

Python 3.9+ and Git. From a source checkout, `python -m pip install .` works too.

```sh
python -m pip install git+https://github.com/shengmaoque-commits/qwen-vl-preflight.git
python -m qwen_vl_preflight --demo --out demo-report
```

The demo uses five disposable local records. One has a missing image and one has a placeholder mismatch by design. With the base installation, the report only uses image tokens plus two vision markers per image. An `unresolved` row can still overflow once text and template tokens are counted.

### Scan a dataset

```sh
qwen-vl-preflight --data train.jsonl --root data --model qwen3-vl --max-pixels 1048576 262144 --limit 1536 4096 --out preflight-report
```

Supply limits from your training configuration. Each image cap is crossed with each sequence limit. Use a new output folder. The first cap acts as the comparison baseline.

### Locate the exact image span with your tokenizer

Install the optional dependencies in a separate environment if your trainer uses a different Transformers version. Use the directory containing the tokenizer and template you train with.

```sh
python -m pip install "qwen-vl-preflight[chat] @ git+https://github.com/shengmaoque-commits/qwen-vl-preflight.git"
qwen-vl-preflight --data train.jsonl --root data --model qwen3-vl --tokenizer ./Qwen3-VL-2B-Instruct --max-pixels 1048576 262144 --limit 1536 4096 --out chat-report
```

Use trusted local files. Include `tokenizer.json`, `tokenizer_config.json` and the model chat template. The tool prefers `chat_template.jinja`, then `chat_template.json`, then the tokenizer's built-in template. A model ID alone is insufficient. To try the two-image example without downloading model weights, see [how to fetch just the tokenizer files](checks/README.md).

## Input formats

JSONL streams one row at a time. A `.json` file must contain an array and is read into memory. All image references must be relative paths inside `--root`, which defaults to the annotation file's parent. Remote URLs and absolute paths are rejected. Paths are resolved locally. The tool does not edit the dataset.

```json
{"images":["a.png","b.png"],"messages":[{"role":"user","content":"Compare these <image> and <image>."},{"role":"assistant","content":"Done."}]}
```

Also supported are ShareGPT `conversations` with `from`/`value` and `image`, and typed content blocks with local image paths.

```json
{"messages":[{"role":"user","content":[{"type":"image","image":"a.png"},{"type":"text","text":"Describe."}]},{"role":"assistant","content":"A tree."}]}
```

Use user-side image placeholders in order. Text spacing is preserved. An optional system turn must come first. This scanner targets still-image chats. Text-only rows, video, audio, tools, nontrivial EXIF orientation and multi-frame images are outside its scope. A flagged row may be valid for another pipeline.

## Read the results

- [report.md](examples/chat/report.md) shows counts per setting. **Recovered** is the subset of Fits that overflowed at the first pixel cap for that same sequence limit.
- [rows.csv](examples/chat/rows.csv) gives 1-based physical JSONL lines or 1-based JSON array positions. Each valid record contributes one row per setting. An invalid record appears once with an issue code.
- [images.jsonl](examples/chat/images.jsonl) records dimensions, resized dimensions and merged token counts per image and cap. Chat mode adds the half-open interval `[pad_start, pad_end)` in zero-based sequence coordinates. Image numbers start at 1.
- [summary.json](examples/chat/summary.json) records settings, versions, tokenizer file digests and totals. Reports omit prompts, labels, sample IDs, paths and pixel data. Review metadata before sharing.

| Status | Interpretation |
| :--- | :--- |
| `invalid` | Inspect the issue code, e.g. `missing_image`, `placeholder_mismatch` or `unsupported_media`. |
| `over_minimum` | Even the image-only lower bound is longer than the limit. |
| `unresolved` | The lower bound fits. Use a tokenizer to check the full chat. |
| `lost_image` | Truncation removes all image tokens of the indicated image. |
| `split_image` | Truncation retains only part of the indicated image. |
| `missing_vision_end` | The last image token fits but its closing marker is lost. |
| `tail_cut` | All image blocks survive but later text or special tokens are lost. |
| `fits` | The full serialized sequence fits under the selected settings. |

The first affected image determines the status. Use `--decode` to check pixel decoding in addition to headers. With `--strict` the command writes the reports and exits 1 for invalid rows or any overflow across the requested settings. Unresolved rows alone do not trigger an error. Bad arguments or an unusable input file exit 2.

## Match your training pipeline

The image grid follows [Transformers 4.57.6 Qwen2VLImageProcessor](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py). For Qwen3-VL the merged stride is 32 pixels, for Qwen2.5-VL it is 28. The `--min-pixels` defaults are 65536 and 3136 respectively, chosen for the two checkpoints used here. Set it explicitly if your training recipe differs. `--max-pixels` always means pixel area per image.

Chat mode locates each image marker before expanding it by its merged patch count. Real trainers may perform their own resizing, insert system messages, pack samples, truncate individual turns or mask labels. This tool does not reproduce those policies, predict memory use or guarantee a sample trains successfully. Compare a few actual trainer inputs before filtering anything.

## Verification and contributions

[Recorded checks](checks/reference.json) compare 28 sequence lengths and 44 image spans to the corresponding Transformers processors. The fixtures use synthetic image sizes with English and Chinese messages. [Reproduction instructions](checks/README.md) cover both the offline tests and full CPU check.

A useful bug report includes a tiny synthetic example, model family, pixel limits, versions and observed token counts. Keep private training data out of public issues.

Independent open-source project. [MIT license](LICENSE).

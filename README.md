# VLM Preflight

[![Tests](https://github.com/shengmaoque-commits/qwen-vl-preflight/actions/workflows/tests.yml/badge.svg)](https://github.com/shengmaoque-commits/qwen-vl-preflight/actions/workflows/tests.yml)
[中文指南](README.zh-CN.md) · [Download the interactive demo](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.4.0/vlm-preflight-demo.html) · [Example rows](examples/chat/rows.csv) · [Reference checks](checks/README.md)

**Find broken images, duplicates and examples that lose every supervised label before fine-tuning.**

Check local JSONL or JSON on CPU. Open the generated `report.html` in a browser, select a budget, inspect a row and export the matching rows as CSV. The scanner and report work offline with no GPU, model weights or web server. The original package and `qwen-vl-preflight` command still work.

[![Offline report showing 25 split images and 8 truncated replies out of 120 synthetic chats](examples/overview.png)](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.4.0/vlm-preflight-demo.html)

**Try it without installation.** Download the [single HTML file](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.4.0/vlm-preflight-demo.html) and open it locally. Select **Split image**, then inspect row 1. Switching the pixel cap to 524,288 clears those 25 split images. Reset the filter to see that 10 sequences still lose their tails. The 120 examples are synthetic.

| Profile | What it checks | Required budget options for real data |
| --- | --- | --- |
| Default or `generic` | Files, placeholders, turn order, missing replies and exact duplicates | None |
| `qwen3-vl`, `qwen2.5-vl` | Quality and visual lower bound. Add a local `--tokenizer` for chat lengths and image spans | `--max-pixels`, `--limit` |
| `llava-1.5` | Quality and visual lower bound for the 336 px CLIP crop | `--limit` |
| `internvl3-hf` | Quality and visual lower bound for the HF 448 px tile profile | `--limit` |

## Scan a LLaMA-Factory or ms-swift training config

Install the [latest release](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/latest) or use the source install below. From the directory where you normally launch training, run the matching command. Neither trainer is required.

```sh
vlm-preflight --llamafactory train.yaml --out factory-report
vlm-preflight --ms-swift args.json --out swift-report
```

Both accept local YAML or JSON. For a mixed LLaMA-Factory recipe, add `--dataset mllm_demo` to select a registered image dataset. For multiple ms-swift inputs, pass one listed path. Set `--workdir` if you launch the scan from another directory. Add `--tokenizer` for a trusted local Qwen template.

The adapters read training settings, align messages and follow the Qwen image resize steps. With `--tokenizer` alone the report simulates right truncation of the local HF chat template. Add `--check-labels` to apply the supported trainer rules below.

[Ready-to-run fixtures](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.4.0/vlm-preflight-recipes.zip) · [Config guide](examples/recipes/README.md) · [LLaMA-Factory report](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.4.0/llamafactory-report.html) · [ms-swift report](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.4.0/ms-swift-report.html)

The [recorded comparison](checks/training-reference.json) covers 26 conversations and 42 image occurrences against LLaMA-Factory 0.9.5 and ms-swift 4.6.2 on synthetic data with two Qwen profiles. The checks cover message alignment, image order, processed dimensions and visual token counts.

## How many labels survive the cutoff?

Install the [chat extra](checks/README.md#chat-mode-without-weights) and point to a trusted local tokenizer. The scanner estimates supervision from the selected training template on CPU. It needs neither trainer nor model weights.

```sh
vlm-preflight --llamafactory train.yaml --tokenizer ./Qwen3-VL-2B-Instruct --check-labels --limit 1024 1150 1163 2048 --out factory-labels
vlm-preflight --ms-swift args.json --tokenizer ./Qwen3-VL-2B-Instruct --check-labels --limit 1024 1150 1163 2048 --out swift-labels
```

Take the first two-image example in the [recipe fixtures](examples/recipes/README.md). At 589,824 pixels per image, Qwen3-VL has 1,139 image tokens and 7 supervised targets in a 1,163-token conversation. With a limit of **1,150**, the encoders keep different parts of the same row.

| Policy | Image tokens kept | Vision starts / ends | Labels kept |
| --- | ---: | ---: | ---: |
| LLaMA-Factory per turn | 1,133 | 2 / 1 | 7 |
| ms-swift delete | Row dropped | — | — |
| ms-swift left | 1,139 | 0 / 0 | 7 |
| [ms-swift right](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.4.0/ms-swift-right-report.html) | 1,139 | 2 / 2 | **0** |

Open the right-truncation report, select 1,150 and inspect row 1. Both images are intact but no supervised targets remain. Change the limit to 1,163 to keep the entire row. The report shows the longest uncut example and the fraction of labels retained across evaluated rows for each setting.

The [384 reference cases](checks/label-reference.json) cover LLaMA-Factory 0.9.5 and ms-swift 4.6.2. The supported profiles use unpacked Qwen3-VL or Qwen2.5-VL Instruct SFT with default assistant supervision. Label counts include supervised end markers and newlines. See [templates, flags and limitations](examples/recipes/README.md#estimate-retained-labels) and [how to reproduce the comparison](checks/README.md#supervision-after-truncation).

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
vlm-preflight --demo --out demo-report
```

Open `demo-report/report.html`. This small CLI demo uses five disposable records, including a missing file and a placeholder mismatch. By default it uses the Qwen3 visual lower bound. An `unresolved` row can still overflow once text and template tokens are counted.

### Scan a dataset

For a model-independent quality check, start here. Each run needs a fresh output directory.

```sh
vlm-preflight --data train.jsonl --root data --out quality-report
```

Choose one of these to also check a sequence budget.

```sh
vlm-preflight --data train.jsonl --root data --model qwen3-vl --max-pixels 1048576 262144 --limit 1536 4096 --out preflight-report
vlm-preflight --data train.jsonl --root data --model llava-1.5 --limit 2048 --out llava-report
vlm-preflight --data train.jsonl --root data --model internvl3-hf --limit 2048 --out internvl-report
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

JSONL streams one row at a time. A `.json` file must contain an array and is read into memory. With `--data`, use paths relative to `--root`, which defaults to the annotation file's parent. Config scans also accept absolute local image paths inside their image root. Remote URLs are rejected. The tool does not edit the dataset.

```json
{"images":["a.png","b.png"],"messages":[{"role":"user","content":"Compare these <image> and <image>."},{"role":"assistant","content":"Done."}]}
```

Also supported are ShareGPT `conversations` with `from`/`value` and `image`, and typed content blocks with local image paths.

```json
{"messages":[{"role":"user","content":[{"type":"image","image":"a.png"},{"type":"text","text":"Describe."}]},{"role":"assistant","content":"A tree."}]}
```

Use user-side image placeholders in order. Text spacing is preserved. An optional system turn must come first. This scanner targets still-image chats. Text-only rows, video, audio, tools, nontrivial EXIF orientation and multi-frame images are outside its scope. A flagged row may be valid for another pipeline.

## Read the results

- `report.html` contains the whole interactive report in English and Chinese. **Review** selects invalid, over-limit or flagged samples once each at the chosen setting. Export includes all matching pages. `--no-html` skips this file for large scans.
- [quality.csv](examples/chat/quality.csv) has one entry per source record. Image counts and flags apply to valid rows only. `missing_reply`, `blank_reply`, `role_order`, `repeated_image` and `duplicate` are advisory and can overlap. A repeated path or a prompt-only example can be intentional.

- [report.md](examples/chat/report.md) shows counts per setting. **Recovered** is the subset of Fits that overflowed at the first pixel cap for that same sequence limit.
- [rows.csv](examples/chat/rows.csv) gives 1-based physical JSONL lines or 1-based JSON array positions. Each valid record contributes one row per setting. An invalid record appears once with an issue code.
- [images.jsonl](examples/chat/images.jsonl) records dimensions, resized dimensions and merged token counts per image and cap. Chat mode adds the half-open interval `[pad_start, pad_end)` in zero-based sequence coordinates. Image numbers start at 1.
- [summary.json](examples/chat/summary.json) records settings, versions, tokenizer file digests and totals. Standard scans use schema 2. Label estimates use schema 3. Reports omit prompts, raw labels, sample IDs, paths and pixel data. Review metadata before sharing.

Duplicate detection compares normalized messages and ordered image path strings exactly. IDs are ignored. The first matching row is recorded in `duplicate_of`. This check does not compare pixels or catch renamed files. JSONL scanning retains an in-memory digest index per distinct valid record. Opening the HTML loads all diagnostics into the browser.

| Status | Interpretation |
| :--- | :--- |
| `checked` | Quality checks completed without a sequence budget. |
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

The [LLaVA 1.5 processor settings](https://huggingface.co/llava-hf/llava-1.5-7b-hf/blob/main/processor_config.json) give 576 visual tokens per image after default feature selection. For [InternVL3-1B-HF](https://huggingface.co/OpenGVLab/InternVL3-1B-hf/blob/main/preprocessor_config.json), the [Transformers 4.57.6 wrapper](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/internvl/processing_internvl.py) enables tiling. The profile uses 1–12 tiles, a thumbnail for multi-tile images, 256 tokens per tile or thumbnail and two markers per image. These profiles measure visual input only and do not cover LLaVA-NeXT or custom preprocessing.

The image grid follows [Transformers 4.57.6 Qwen2VLImageProcessor](https://github.com/huggingface/transformers/blob/v4.57.6/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py). For Qwen3-VL the merged stride is 32 pixels, for Qwen2.5-VL it is 28. The `--min-pixels` defaults are 65536 and 3136 respectively, chosen for the two checkpoints used here. Set it explicitly if your training recipe differs. `--max-pixels` always means pixel area per image.

Chat mode locates each image marker before expanding it by its merged patch count. Custom resizing, system messages, loss masks and packing can change the result. The scanner does not estimate GPU memory or guarantee a successful training run. Compare a few actual trainer inputs before filtering anything.

## Verification and contributions

[Qwen checks](checks/reference.json) compare 28 sequence lengths and 44 image spans to the corresponding Transformers processors. [Visual checks](checks/visual-reference.json) compare 20 LLaVA and InternVL image expansions. [Reproduce the checks and demo](checks/README.md).

A useful bug report includes a tiny synthetic example, model family, pixel limits, versions and observed token counts. Keep private training data out of public issues.

Independent open-source project. [MIT license](LICENSE).

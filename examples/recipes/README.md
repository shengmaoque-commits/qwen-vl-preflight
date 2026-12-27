# Check local SFT recipes

These are scanner inputs with synthetic rows, including deliberate errors. Keep them separate from real training data.

## Try both adapters

Install VLM Preflight 0.3.0 or newer. Run the commands in the directory containing this file. If you checked out the repository, first run `python make_images.py` to generate four solid-color PNGs. The [release ZIP](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.4.0/vlm-preflight-recipes.zip) already includes these images.

```sh
vlm-preflight --llamafactory factory.yaml --out factory-report
vlm-preflight --ms-swift swift.json --out swift-report
```

Open `report.html` in each output directory. With the base install, the image budget alone exceeds 1,024 tokens on the first row. The other rows below the limit require tokenization to determine full chat length.

| Input | Rows | Valid | What to inspect |
| --- | ---: | ---: | --- |
| factory.yaml | 7 | 5 | Row 4 repeats row 3. Row 6 references a missing file. Row 7 references two images but lists only one. |
| swift.json | 7 | 6 | Rows 3, 4 and 7 need extra image tags at the start of the first prompt. Row 6 references a missing file. |

Add `--tokenizer /path/to/Qwen3-VL-2B-Instruct` with the chat extra to locate spans. Both released HTML examples use the Qwen3 local chat template with `--limit 1024 2048 --max-pixels 589824 262144`. Row 2 contains a tiny image that takes 72 visual tokens in the LLaMA-Factory profile and 6 in ms-swift. Inspect the three sizes in the details.

## Point it at an existing recipe

Pass a local YAML or JSON file. The config argument and CLI paths such as `--out` are relative to your current directory. The working directory for paths **inside** the training recipe defaults to the same directory and can be set with `--workdir`. The scanner never launches training, follows Hub IDs, executes scripts, loads plugins or sets environment variables from the config.

- **LLaMA-Factory** resolves the selected name in `dataset_dir/dataset_info.json`, then the local `file_name` under `dataset_dir`. Use `columns.images` plus the mapped text fields. For ShareGPT or OpenAI string messages, specify `columns.messages`. If you supply `tags`, include role, content, user and assistant mappings. Alpaca uses prompt/query, response and optional history. Change `dataset` to `instructions` to try the Alpaca example. The image root defaults to `media_dir` or `dataset_dir`. The adapter uses `cutoff_len`, `image_min_pixels`, `image_max_pixels` and inline `default_system`. See [LLaMA-Factory data preparation](https://llamafactory.readthedocs.io/en/latest/getting_started/data_preparation.html).
- **ms-swift** resolves local dataset paths and image paths under the training working directory. Map custom columns from source names to standard names. Common inputs include messages, conversations, query/response with history and instruction/input/output. Path strings and image objects with a local path and null bytes are supported. An inline `system` is a fallback. The scanner prepends missing image tags and reports `swift_added_tags`. Excess tags remain an error to review. See [dataset formats](https://swift.readthedocs.io/en/latest/Customization/Custom-dataset.html) and [command-line parameters](https://swift.readthedocs.io/en/latest/Instruction/Command-line-parameters.html).
- With several configured inputs, pass `--dataset` and one configured name or exact path per scan. Local JSON arrays and JSONL files are supported. Use `--root` to override the image directory. Absolute local image paths are accepted only within that root. URLs, binary image fields, dataset sampling suffixes, shell commands, preference learning, tools and videos are outside this adapter.
- Use `--model generic` for quality only. Recognized Qwen3-VL and Qwen2.5-VL names enable image budgets. For custom checkpoints, pass `--model` explicitly. When ms-swift has neither `max_length` nor `max_model_len`, provide `--limit`. Explicit limits and pixel caps override the recipe for scenario comparisons. The original configuration values remain in `summary.json` under `settings.recipe`.

## Interpreting a scan

The Qwen profiles first apply the trainer resize step. LLaMA-Factory defaults to 1,024–589,824 pixels before resizing again with the two reference checkpoints' processor bounds. For ms-swift, top-level `max_pixels` is an optional preliminary resize. The Qwen processor then uses `model_kwargs.image_min_token_num` and `image_max_token_num`, defaulting to 4 and 16,384. Legacy `min_pixels` and `max_pixels` inside `model_kwargs` are converted to whole visual tokens when token limits are absent. External environment overrides and custom processors are not read.

This is a scan of the complete selected file before sampling, splitting or packing. The optional chat check applies the supplied HF template and simulates right truncation. **A split image in this simulation does not establish that the trainer actually splits an image.** LLaMA-Factory allocates lengths by turn. ms-swift can discard or trim overlong rows and protect some tokens. Both the CLI and browser CSV include the framework and configured strategy. Compare the trainer's actual inputs before removing data.

## Estimate retained labels

For v0.4.0 and later, install the chat extra and point to a local Qwen3-VL-2B-Instruct tokenizer directory. To reproduce the downloadable reports, run

```sh
vlm-preflight --llamafactory factory.yaml --tokenizer ../Qwen3-VL-2B-Instruct --check-labels --max-pixels 589824 262144 --limit 1024 1150 1163 2048 --out factory-labels
vlm-preflight --ms-swift swift.json --tokenizer ../Qwen3-VL-2B-Instruct --check-labels --max-pixels 589824 262144 --limit 1024 1150 1163 2048 --out swift-labels
```

The ZIP also contains `swift-right.json`, a copy of `swift.json` with `truncation_strategy` set to `right`. Use that file in the second command and choose a fresh output directory to compare. The first two-image row illustrates why image counts alone can miss a problem. At 1,150, the right policy retains both complete images and zero labels. At 1,163, the full prompt and all seven labels fit.

| Framework | Qwen3-VL Instruct | Qwen2.5-VL Instruct | Policy |
| --- | --- | --- | --- |
| LLaMA-Factory 0.9.5 | `qwen3_vl_nothink` | `qwen2_vl` | Allocate space per turn and keep prompt and response prefixes |
| ms-swift 4.6.2 | `qwen3_vl` | `qwen2_5_vl` | Delete the row or retain all image pads and a left or right window of the other tokens |

Use the standard tokenizer for the indicated family. The flag selects the training profile's prompt and reply boundaries, independent of the local HF chat template. The estimate assumes complete alternating user and assistant turns, default assistant-only supervision, no reasoning blocks, and no packing. Custom plugins, altered tokenizers, nonstandard masks, collator changes, resampling and trainer environment overrides are outside the reference.

The supervision mode uses schema 3. Each evaluated row has one of `fits`, `truncated` and `dropped`. The first two contribute retained labels to the total. A dropped row contributes only to the denominator and its retained counts are blank in CSV. Invalid records are excluded. Counts include all non-ignored causal targets after position zero, including any supervised closing tokens. These counts cannot measure answer quality.

| Training flag | Meaning |
| --- | --- |
| `no_labels` | A sequence remains, with no supervised targets. |
| `partial_labels` | Only some supervised targets remain. |
| `incomplete_image` | An image lost pads or a start or end marker. |
| `still_over` | The selected sequence is longer than the limit because of protected image pads. |

Flags can overlap. In `images.jsonl`, each row and pixel cap has one `retention` entry per requested limit in order. Its `images` list follows input image order and gives retained pad counts plus two booleans for the vision markers. The original spans refer to the full input. `summary.json` records the longest uncut sequence and label totals per scenario. Check the model's supported context before increasing a limit.

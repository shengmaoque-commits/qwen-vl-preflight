# Check local SFT recipes

These are scanner inputs with synthetic rows, including deliberate errors. Keep them separate from real training data.

## Try both adapters

Install VLM Preflight 0.3.0 or newer. Run the commands in the directory containing this file. If you checked out the repository, first run `python make_images.py` to generate four solid-color PNGs. The [release ZIP](https://github.com/shengmaoque-commits/qwen-vl-preflight/releases/download/v0.3.0/vlm-preflight-recipes.zip) already includes these images.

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

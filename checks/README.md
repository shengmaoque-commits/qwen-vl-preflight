# Reproduce the checks

Run from a source checkout. The first command installs the base package. The tests and basic demo then work offline.

```sh
python -m pip install .
python -m unittest discover -s tests -v
python -m qwen_vl_preflight --demo --out demo-report
```

## Chat mode without weights

The optional download helper requests five public JSON files per checkpoint from Hugging Face, including the tokenizer and template. It never requests weights. It needs internet access and fresh destination folders.

```sh
python -m pip install ".[chat]"
python checks/fetch_tokenizers.py local --only Qwen3-VL-2B-Instruct
python -m qwen_vl_preflight --demo --tokenizer local/Qwen3-VL-2B-Instruct --out chat-report
```

## Full comparison

Use Python 3.12 in a separate environment. The CPU libraries are only needed to construct the reference processors. The reference supplies a video processor because Transformers requires one during construction. The cases contain still images only.

```sh
python -m pip install ".[chat]"
python checks/fetch_tokenizers.py reference-inputs
python checks/check_chat.py reference-inputs
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cpu
python checks/compare_transformers.py reference-inputs reference-run.json
python checks/compare_profiles.py visual-run.json
```

The helper pins [Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) and [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3). The recorded [reference results](reference.json) include digests for the local input files. No tokenizer files are redistributed.

The reference independently builds typed messages, processes RGB fixtures with Transformers and extracts contiguous image-token runs from the resulting IDs. It compares the full length and every image span at two pixel caps. It also checks cuts immediately before, within and after each span. The offline regression suite reuses the recorded sizes and token counts.

The second comparison uses the HF LLaVA and InternVL processors with a local marker-only tokenizer on ten generated RGB sizes each. It checks the visual token count and total length with image markers against [these cases](visual-reference.json). It does not test full chat tokenization for those two profiles.

## Interactive examples

Build the 120-row showcase with the Qwen3 tokenizer directory from above. It creates all image files in a temporary directory and preserves the individual results and summary in the output folder.

```sh
python checks/showcase.py local/Qwen3-VL-2B-Instruct showcase-report
```

Open `showcase-report/report.html`. To run the browser regression locally, install Chrome and the Playwright Python package, then point the test at the five-row base demo from the first section.

```sh
python -m pip install "playwright>=1.50,<2"
python checks/check_report.py demo-report/report.html
```

## Training config references

The regular test suite runs the [recipe fixtures](../examples/recipes/README.md) against the [per-example measurements](training-reference.json). CI also runs the installed CLI for both configs and exercises their reports in offline Chrome.

To regenerate these numbers, use a fresh Python 3.12 CPU environment. The last package installation loads only the two trainer distributions. The requirements file supplies dependencies for their conversion and image-processing functions. This environment is intended solely for the comparison.

```sh
python -m pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install . -r checks/recipe-dependencies.txt
python -m pip install --no-deps llamafactory==0.9.5 ms-swift==4.6.2
python checks/compare_recipes.py training-run.json
```

The script uses LLaMA-Factory's dataset registry, converters and Qwen plugins. For ms-swift it uses column renaming, in-memory batch preprocessing, template tag insertion and image scaling with qwen-vl-utils. It deliberately avoids writing Swift Arrow caches since the pinned LLaMA-Factory environment uses datasets 4.0.0. The comparison excludes deliberate file and placeholder errors. It checks message text, roles, ordered image references, final dimensions and image token counts for 26 conversations with 42 image occurrences. It does not compare trainer chat templates or post-truncation training labels.

## Supervision after truncation

To reproduce the [label reference](label-reference.json), use the same Python 3.12 CPU environment and the pinned tokenizer directories from the full comparison.

```sh
python checks/compare_labels.py reference-inputs label-run.json
```

The script runs LLaMA-Factory's supervised example encoder and ms-swift's training template encoder on generated RGB images. Each baseline uses a 131,072-token ceiling. It records sequence length, non-ignored labels after position zero and image-pad counts. For each tested limit it also records the numbers of surviving start and end delimiters. Both encoders preserve image-pad order. When delimiters disappear, pads are assigned to images by their original counts in order. Swift's length exception under the delete policy is recorded as a dropped row with null length and labels. No model forward pass, packing, batch collation or training takes place.

The 384 cases cover four synthetic dialogs, two model families, four policies and twelve limits. The first three dialogs are rows 1, 2 and 5 of the pairs example. The fourth has a long reply before the first image. Each array under `after` follows the order of `limits`. The summary describes these deliberately selected cases. It is unsuitable for estimating rates in other datasets.

CI checks the installed scanner against the frozen encoder measurements using only the chat extra. It also exercises the interactive HTML with Chrome. To repeat those checks locally, install Chrome and Playwright, then run

```sh
python checks/check_labels.py reference-inputs
python checks/show_labels.py reference-inputs/Qwen3-VL-2B-Instruct label-reports
python checks/check_report.py demo-report/report.html label-reports/llamafactory/report.html label-reports/ms-swift/report.html label-reports/ms-swift-right/report.html
```

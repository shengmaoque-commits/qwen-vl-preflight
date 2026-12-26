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

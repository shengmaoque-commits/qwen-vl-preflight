# Qwen-VL preflight

5 records / 3 evaluated / 2 invalid

Model family: qwen3-vl. Image minimum: 65536 pixels. Input checks: header.

Image-only lower bound, including two vision markers per image. Unresolved rows still require a tokenizer check.

| Max pixels | Limit | Definitely over | Unresolved |
| ---: | ---: | ---: | ---: |
| 1048576 | 1536 | 1 | 2 |
| 262144 | 1536 | 0 | 3 |

## Invalid rows

- missing_image (1)
- placeholder_mismatch (1)

Row numbers use 1-based physical JSONL lines. Image indexes start at 1.
Inspect [rows.csv](rows.csv) for row numbers and [images.jsonl](images.jsonl) for resized dimensions and any zero-based, half-open image token spans.
These checks do not model packing, trainer-specific masking, or GPU memory.

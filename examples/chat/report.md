# VLM Preflight

5 records / 3 evaluated / 2 invalid

Profile: qwen3-vl. Input checks: header.

Minimum area per image: 65536 pixels.

Local chat template, no generation prompt, one example per sequence, right truncation.

| Max pixels | Limit | Fits | Split image | Lost image | Missing end | Tail cut | Recovered |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1048576 | 1536 | 2 | 1 | 0 | 0 | 0 | 0 |
| 262144 | 1536 | 3 | 0 | 0 | 0 | 0 | 1 |

Recovered counts examples that exceeded the sequence limit at the first cap (1048576 pixels per image) and now fit at the same limit. They are included in Fits.
Tail cut means the image blocks survive but later tokens are lost. The first affected image determines the category.

## Quality checks

Image references in evaluated rows: 4. Multi-image rows: 1. Rows with advisory flags: 0. Flags can overlap.


## Invalid rows

- missing_image (1)
- placeholder_mismatch (1)

Row numbers use 1-based physical JSONL lines. Image indexes start at 1.
See [quality.csv](quality.csv) for flags and the first occurrence of each duplicate.
Inspect [rows.csv](rows.csv) for row numbers and [images.jsonl](images.jsonl) for resized dimensions and any zero-based, half-open image token spans.
These checks do not model packing, trainer-specific masking, or GPU memory.

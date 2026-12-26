# VLM Preflight

5 records / 3 evaluated / 2 invalid

Profile: qwen3-vl. Input checks: header.

Minimum area per image: 65536 pixels.

Image-only lower bound. Merged patches plus two vision markers per image. Unresolved rows still require the full chat to be measured.

| Max pixels | Limit | Definitely over | Unresolved |
| ---: | ---: | ---: | ---: |
| 1048576 | 1536 | 1 | 2 |
| 262144 | 1536 | 0 | 3 |

## Quality checks

Image references in evaluated rows: 4. Multi-image rows: 1. Rows with advisory flags: 0. Flags can overlap.


## Invalid rows

- missing_image (1)
- placeholder_mismatch (1)

Row numbers use 1-based physical JSONL lines. Image indexes start at 1.
See [quality.csv](quality.csv) for flags and the first occurrence of each duplicate.
Inspect [rows.csv](rows.csv) for row numbers and [images.jsonl](images.jsonl) for resized dimensions and any zero-based, half-open image token spans.
These checks do not model packing, trainer-specific masking, or GPU memory.

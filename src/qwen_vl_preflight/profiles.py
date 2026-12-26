"""Visual lower bounds for the specified Transformers 4.57.6 processor settings."""

from .budget import STRIDES, estimate

MODELS = ("generic", *STRIDES, "llava-1.5", "internvl3-hf")
# Stable order matters for exact ties between distinct aspect ratios.
_GRIDS = sorted((x * y, x, y) for x in range(1, 13) for y in range(1, 12 // x + 1))


def internvl_grid(width, height):
    """InternVLProcessor, 1..12 square tiles of 448 pixels, excluding the thumbnail."""
    aspect = width / height
    best = float("inf")
    for area, cols, rows in _GRIDS:
        distance = abs(aspect - cols / rows)
        if distance < best or (distance == best and 2 * width * height > 448**2 * area):
            best = distance
            chosen = (cols, rows)
    return chosen


def measure(sizes, model, minimum, maximum, layout):
    if model in STRIDES:
        return estimate(sizes, STRIDES[model], minimum, maximum, layout)
    images = []
    for index, (width, height) in enumerate(sizes, 1):
        image = {"index": index, "width": width, "height": height, "tokens": None}
        if model == "llava-1.5":
            # Final CLIP crop. The default feature selection excludes the CLS token.
            image.update(resized_width=336, resized_height=336, tokens=(336 // 14) ** 2)
        elif model == "internvl3-hf":
            cols, rows = internvl_grid(width, height)
            tiles = cols * rows
            thumbnail = tiles > 1
            image.update(
                resized_width=cols * 448,
                resized_height=rows * 448,
                tiles=tiles,
                thumbnail=thumbnail,
                tokens=256 * (tiles + int(thumbnail)),
            )
        elif model != "generic":
            raise ValueError("Unknown model profile")
        images.append(image)
    visual = lower = None
    if model != "generic":
        visual = sum(img["tokens"] for img in images)
        lower = visual + (2 * len(images) if model == "internvl3-hf" else 0)
    return {
        "images": images,
        "image_tokens": visual,
        "minimum_length": lower,
        "sequence_length": None,
    }

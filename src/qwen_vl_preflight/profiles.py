"""Visual lower bounds for the specified Transformers 4.57.6 processor settings."""

import math

from .budget import STRIDES, estimate
from .records import Problem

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


def training_size(width, height, minimum, maximum, swift):
    """Size before the Qwen image processor, after the trainer's optional rescale."""
    if maximum is not None and width * height > maximum:
        if swift:
            aspect = width / height
            scaled = math.sqrt(maximum / aspect)
            width, height = int(scaled * aspect), int(scaled)
        else:
            factor = math.sqrt(maximum / (width * height))
            width, height = int(width * factor), int(height * factor)
    if not width or not height:
        raise Problem("invalid_resize")
    if swift:
        return width, height
    if width * height < minimum:
        factor = math.sqrt(minimum / (width * height))
        width, height = int(width * factor), int(height * factor)
    width, height = max(28, width), max(28, height)
    if width > height * 200:
        width = height * 180
    if height > width * 200:
        height = width * 180
    return width, height


def measure(sizes, model, minimum, maximum, layout, *, recipe=None):
    if model in STRIDES:
        if not recipe:
            return estimate(sizes, STRIDES[model], minimum, maximum, layout)
        swift = recipe.framework == "ms-swift"
        prepared = []
        for index, (w, h) in enumerate(sizes, 1):
            try:
                prepared.append(training_size(w, h, minimum, maximum, swift))
            except Problem as exc:
                raise Problem(exc.code, index) from None
        result = estimate(
            prepared,
            STRIDES[model],
            recipe.processor_min,
            recipe.processor_max,
            layout,
            swift=swift,
        )
        for image, original in zip(result["images"], sizes):
            image.update(
                prepared_width=image["width"],
                prepared_height=image["height"],
                width=original[0],
                height=original[1],
            )
        return result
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

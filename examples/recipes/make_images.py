"""Generate the small public fixtures. The missing image is intentional."""

from pathlib import Path

from PIL import Image


def make_images(root):
    target = root / "images"
    target.mkdir()
    for name, size, color in [
        ("a", (1460, 1270), "orange"),
        ("b", (1200, 960), "purple"),
        ("wide", (801, 411), "blue"),
        ("tiny", (19, 21), "red"),
    ]:
        Image.new("RGB", size, color).save(target / (name + ".png"))


if __name__ == "__main__":
    make_images(Path(__file__).resolve().parent)

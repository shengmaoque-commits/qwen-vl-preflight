import tempfile
import unittest
from pathlib import Path

from PIL import Image

from qwen_vl_preflight.records import Problem, image_sizes, normalize


def user(text):
    return {"role": "user", "content": text}


class NormalizeTests(unittest.TestCase):
    def test_sharegpt_preserves_interleaving(self):
        messages, files = normalize(
            {
                "image": ["cat.jpg", "bird.jpg"],
                "conversations": [
                    {"from": "human", "value": "<image> Compare <image>."},
                    {"from": "gpt", "value": "Different."},
                ],
            }
        )
        self.assertEqual(files, ["cat.jpg", "bird.jpg"])
        self.assertEqual([m["role"] for m in messages], ["user", "assistant"])
        self.assertEqual(
            [b["type"] for b in messages[0]["content"]], ["image", "text", "image", "text"]
        )
        self.assertEqual(messages[0]["content"][1]["text"], " Compare ")

    def test_structured_inline_paths(self):
        row = {
            "messages": [
                user(
                    [
                        {"type": "image", "image": "a.jpg"},
                        {"type": "text", "text": "versus"},
                        {"type": "image_url", "image_url": {"url": "b.png"}},
                    ]
                )
            ]
        }
        self.assertEqual(normalize(row)[1], ["a.jpg", "b.png"])

    def test_multiple_turns_with_external_list(self):
        row = {
            "system": "Be brief",
            "messages": [
                user("<image>"),
                {"role": "assistant", "content": "ok"},
                user([{"type": "image"}]),
            ],
            "images": ["first", "second"],
        }
        messages, images = normalize(row)
        self.assertEqual(images, ["first", "second"])
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(len(messages), 4)

    def test_unsupported_or_inconsistent(self):
        cases = [
            ({"messages": [user("<image>")]}, "placeholder_mismatch"),
            ({"messages": [user("text")]}, "no_images"),
            ({"messages": [user("<video>")]}, "unsupported_media"),
            ({"messages": [user("<|image_pad|>")]}, "reserved_token"),
            (
                {"messages": [user([{"type": "image", "image": "a"}])], "images": ["b"]},
                "mixed_image_sources",
            ),
            ({"messages": [{"role": "assistant", "content": "<image>"}]}, "non_user_image"),
            ({"messages": [{"role": [], "content": "text"}]}, "invalid_role"),
            ({"messages": [user("ok")], "conversations": []}, "ambiguous_messages"),
            ({"messages": [user([{"type": "audio"}])]}, "unsupported_media"),
        ]
        for row, code in cases:
            with self.subTest(code=code), self.assertRaisesRegex(Problem, code):
                normalize(row)


class FilesTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve() / "files"
        self.root.mkdir()

    def test_reject_escape_and_network(self):
        (self.root.parent / "outside.png").write_bytes(b"x")
        for name in ("https://example.org/x", "file:///abs", "C:\\other.png", "//host/f", "/tmp/a"):
            with self.subTest(name=name), self.assertRaisesRegex(Problem, "nonlocal_path"):
                image_sizes([name], self.root)
        with self.assertRaisesRegex(Problem, "outside_root"):
            image_sizes(["../outside.png"], self.root)

    def test_unicode_and_missing_second_file(self):
        Image.new("RGB", (120, 80)).save(self.root / "示例.png")
        self.assertEqual(image_sizes(["示例.png"], self.root, True), [(120, 80)])
        with self.assertRaises(Problem) as caught:
            image_sizes(["示例.png", "absent.png"], self.root)
        self.assertEqual((caught.exception.code, caught.exception.image), ("missing_image", 2))

    def test_invalid_image_and_exif(self):
        (self.root / "empty.jpg").write_bytes(b"invalid")
        with self.assertRaisesRegex(Problem, "unreadable"):
            image_sizes(["empty.jpg"], self.root)
        exif = Image.Exif()
        exif[274] = 6
        Image.new("RGB", (160, 90)).save(self.root / "rotate.jpg", exif=exif)
        with self.assertRaisesRegex(Problem, "exif_orientation"):
            image_sizes(["rotate.jpg"], self.root)

    def test_decode_catches_truncated_pixels(self):
        file = self.root / "bad.bmp"
        Image.new("RGB", (80, 100)).save(file)
        file.write_bytes(file.read_bytes()[:200])
        self.assertEqual(image_sizes(["bad.bmp"], self.root), [(80, 100)])
        with self.assertRaisesRegex(Problem, "unreadable"):
            image_sizes(["bad.bmp"], self.root, True)

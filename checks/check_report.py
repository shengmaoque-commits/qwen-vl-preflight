"""Smoke test a generated --demo report with Playwright and an installed Chrome."""

import csv
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def check_supervision(page):
    """Check the two-image example at 1,024 and 1,163 with the Qwen3 tokenizer."""
    assert "最长完整序列 1,163" in page.locator("#note").inner_text()
    policy = page.locator("#policy").inner_text()
    if "分轮" in policy:
        selector, code, labels = "#flag", "incomplete_image", "7"
    elif "右截断" in policy:
        selector, code, labels = "#flag", "no_labels", "0"
    else:
        assert "丢弃" in policy
        selector, code, labels = "#status", "dropped", ""
    page.locator(selector).select_option(code)
    page.locator("#q").fill("1")
    assert page.locator("#shown").inner_text() == "1 / 7"
    with page.expect_download() as event:
        page.locator("#download").click()
    with event.value.path().open(encoding="utf-8", newline="") as stream:
        (result,) = csv.DictReader(stream)
    assert result["kept_labels"] == labels and result["labels"] == "7"
    assert code in result["training_flags"].split("|") or code == result["status"]
    page.locator("tr[data-row='1'] button").click()
    details = page.locator("#details").inner_text()
    assert "右截断模拟" not in details and "标签保留 / 总数" in details
    if labels == "7":
        assert "435 / 567" in details and "✓ / ✗" in details
    elif labels == "0":
        assert "截断后仍超长" in details
    else:
        assert "整行丢弃" in details and "起始 / 结束标记" not in details
    page.keyboard.press("Escape")
    page.locator("#limit").select_option(label="1,163")
    assert page.locator("#download").is_disabled()
    page.locator("#clear").click()
    page.locator("#lang").click()
    assert "7 / 7" in page.locator("tr[data-row='1']").inner_text()
    assert "Fits" in page.locator("tr[data-row='1']").inner_text()


def check(report, *recipes):
    errors = []
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True)
        page = browser.new_page(locale="en-US", offline=True)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.on(
            "request", lambda req: errors.append(req.url) if req.url.startswith("http") else None
        )
        page.goto(report.resolve().as_uri())
        assert page.locator("tr[data-row]").count() == 5
        page.locator("tr[data-row='1'] button").click()
        assert page.locator("dialog").is_visible()
        assert page.locator("#details .image").count() == 2
        page.keyboard.press("Escape")
        page.locator("#status").select_option("over_minimum")
        assert page.locator("#shown").inner_text() == "1 / 5"
        page.locator("#cap").select_option("1")
        assert page.locator("#download").is_disabled()
        page.locator("[data-key='invalid']").click()
        with page.expect_download() as event:
            page.locator("#download").click()
        with event.value.path().open(encoding="utf-8", newline="") as stream:
            results = list(csv.DictReader(stream))
        assert [r["row"] for r in results] == ["3", "4"]
        assert [r["issue"] for r in results] == ["placeholder_mismatch", "missing_image"]
        page.set_viewport_size({"width": 390, "height": 850})
        page.locator("#lang").click()
        assert page.locator("h1").inner_text() == "数据集概览"
        assert page.evaluate("document.body.scrollWidth") <= 390
        page.locator("#q").fill("4")
        assert page.locator("#shown").inner_text() == "1 / 5"
        page.locator("#clear").click()
        assert page.locator("tr[data-row]").count() == 5
        for path in recipes:
            page.goto(path.resolve().as_uri())
            page.locator("#lang").click()
            assert page.locator("#protocol").is_visible()
            assert page.evaluate("document.body.scrollWidth") <= 390
            if "监督标签预估" in page.locator("#meta").inner_text():
                check_supervision(page)
                continue
            page.locator("tr[data-row='2'] button").click()
            assert page.locator("#details .image").count() == 2
            assert "预缩放" in page.locator("#details").inner_text()
            page.keyboard.press("Escape")
            if "ms-swift" in page.locator("#source").inner_text():
                assert "丢弃" in page.locator("#policy").inner_text()
                page.locator("#flag").select_option("swift_added_tags")
                assert page.locator("#shown").inner_text() == "3 / 7"
            else:
                assert "分轮" in page.locator("#policy").inner_text()
                page.locator("#flag").select_option("placeholder_mismatch")
                assert page.locator("#shown").inner_text() == "1 / 7"
        assert not errors, errors
        browser.close()
    print("Offline dashboard, filters, export, mobile and language switch passed.")


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))

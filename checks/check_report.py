"""Smoke test a generated --demo report with Playwright and an installed Chrome."""

import csv
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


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

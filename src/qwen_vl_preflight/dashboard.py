"""Build an offline report from the completed, text-free audit files."""

import csv
import json
from pathlib import Path

WEB = Path(__file__).with_name("web")


def _json(data):
    # A JSON script element still treats an HTML closing tag as markup.
    return (
        json.dumps(data, separators=(",", ":"))
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def _rows(folder, settings):
    """Join sequential result files one record at a time. Do not repeat images per limit."""
    with (
        (folder / "rows.csv").open(encoding="utf-8", newline="") as rows,
        (folder / "quality.csv").open(encoding="utf-8", newline="") as quality,
        (folder / "images.jsonl").open(encoding="utf-8") as details,
    ):
        scenarios = csv.DictReader(rows)
        for item in csv.DictReader(quality):
            for name in ("row", "turns", "images", "duplicate_of"):
                item[name] = int(item[name]) if item[name] else None
            item["flags"] = item["flags"].split("|") if item["flags"] else []
            if item["issue"]:
                invalid = next(scenarios)
                item["image_index"] = int(invalid["image_index"] or 0) or None
            else:
                item["budgets"] = []
                for cap in settings["max_pixels"]:
                    budget = json.loads(next(details))
                    if (budget.pop("row"), budget.pop("max_pixels")) != (item["row"], cap):
                        raise ValueError("Inconsistent image results")
                    budget["outcomes"] = []
                    for limit in settings["limits"]:
                        result = next(scenarios)
                        if int(result["row"]) != item["row"] or result["limit"] != str(limit or ""):
                            raise ValueError("Inconsistent scenario results")
                        budget["outcomes"].append(
                            [result["status"], int(result["image_index"] or 0) or None]
                        )
                    item["budgets"].append(budget)
            yield item


def render_html(folder, data):
    template = (WEB / "report.html").read_text(encoding="utf-8")
    head, tail = template.split("<!--DATA-->")
    with (folder / "report.html").open("w", encoding="utf-8", newline="\n") as out:
        out.write(head.replace("/*CSS*/", (WEB / "report.css").read_text(encoding="utf-8")))
        out.write('{"summary":' + _json(data) + ',"rows":[')
        for i, row in enumerate(_rows(folder, data["settings"])):
            if i:
                out.write(",\n")
            out.write(_json(row))
        out.write("]}")
        out.write(tail.replace("/*JS*/", (WEB / "report.js").read_text(encoding="utf-8")))

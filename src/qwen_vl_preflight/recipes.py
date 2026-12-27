"""Read local SFT recipes without importing trainers, loading plugins or following Hub IDs."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath

import yaml

from .budget import STRIDES
from .supervision import VERSIONS, check_profile


@dataclass
class Recipe:
    framework: str
    source: Path
    root: Path
    formatting: str
    columns: dict
    tags: dict = field(default_factory=dict)
    model: str = "generic"
    limit: int | None = None
    maximum: int | None = None
    minimum: int | None = None
    processor_min: int | None = None
    processor_max: int | None = None
    strategy: str = "turn_budget"
    packing: bool = False
    system: str | None = field(default=None, repr=False)
    label_template: str | None = None

    def metadata(self):
        """Export only controlled enums, booleans and numbers."""
        return {
            **(
                {
                    "label_template": self.label_template,
                    "reference_version": VERSIONS[self.framework],
                }
                if self.label_template
                else {}
            ),
            "name": self.framework,
            "format": self.formatting,
            "training_strategy": self.strategy,
            "packing": self.packing,
            "system_override": bool(self.system),
            "configured_limit": self.limit,
            "configured_max_pixels": self.maximum,
            "configured_min_pixels": self.minimum,
            "processor_min_pixels": self.processor_min,
            "processor_max_pixels": self.processor_max,
            "scope": "full_local_file",
        }


def _read(path):
    if path.suffix.lower() not in (".json", ".yaml", ".yml"):
        raise ValueError("Use a local .json, .yaml or .yml configuration")
    try:
        text = path.read_text(encoding="utf-8-sig")
        data = json.loads(text) if path.suffix.lower() == ".json" else yaml.safe_load(text)
    except (ValueError, yaml.YAMLError, RecursionError):
        raise ValueError("Cannot read configuration as JSON or safe YAML") from None
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected a configuration mapping")
    return data


def _local(root, name):
    if not isinstance(name, str) or not name.strip() or "\0" in name or "${" in name:
        raise ValueError("Expected a resolved local path")
    if (
        name.startswith(("//", "\\\\"))
        or "://" in name
        or ":" in name[len(PureWindowsPath(name).drive) :]
    ):
        raise ValueError("Remote paths and dataset identifiers are unsupported")
    return (root / name).resolve()


def _mapping(value, label, names=True):
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"Expected a JSON object for {label}") from None
    if not isinstance(value, dict) or not all(isinstance(k, str) for k in value):
        raise ValueError(f"Expected a mapping for {label}")
    if names and any(not isinstance(v, str) or not v for v in value.values()):
        raise ValueError(f"Expected non-empty names in {label}")
    return value


def _positive(value, key):
    if isinstance(value, str) and value.isascii() and value.isdigit():
        value = int(value)
    if type(value) is not int or value < 1:
        raise ValueError(f"Expected a positive integer for {key}")
    return value


def _select(configured, chosen, *, factory):
    if isinstance(configured, str):
        configured = configured.split(",") if factory else [configured]
    if (
        not isinstance(configured, list)
        or not configured
        or any(not isinstance(s, str) or not s.strip() for s in configured)
    ):
        raise ValueError("A local training dataset is required")
    options = [s.strip() for s in configured]
    if chosen is not None:
        if chosen not in options:
            raise ValueError("--dataset must match an entry in the configured dataset list")
        return chosen
    if len(options) != 1:
        raise ValueError("Multiple datasets configured. Select one with --dataset")
    return options[0]


def _factory(cfg, workdir, root, selected):
    if cfg.get("stage", "sft") != "sft":
        raise ValueError("Only supervised fine-tuning (stage: sft) is supported")
    folder = _local(workdir, cfg.get("dataset_dir", "data"))
    registry = _read(folder / "dataset_info.json")
    key = _select(cfg.get("dataset"), selected, factory=True)
    item = registry.get(key)
    if (
        not isinstance(item, dict)
        or not item.get("file_name")
        or any(
            k in item
            for k in ("hf_hub_url", "ms_hub_url", "om_hub_url", "script_url", "cloud_file_name")
        )
    ):
        raise ValueError("Select a local file_name entry in dataset_info.json")
    columns = _mapping(item.get("columns", {}), "columns")
    if item.get("ranking") or any(k in columns for k in ("kto_tag", "chosen", "rejected")):
        raise ValueError("Preference datasets are unsupported")
    fmt = item.get("formatting", "alpaca")
    if fmt not in ("alpaca", "sharegpt", "openai"):
        raise ValueError("Expected alpaca, sharegpt or openai formatting")
    if "images" not in columns:
        raise ValueError("This image dataset needs a columns.images mapping")
    tags = {
        "role_tag": "from",
        "content_tag": "value",
        "user_tag": "human",
        "assistant_tag": "gpt",
        "system_tag": "system",
    }
    if "tags" in item:
        tags = _mapping(item["tags"], "tags")
    if fmt != "alpaca":
        if "messages" not in columns or not all(
            tags.get(k) for k in ("role_tag", "content_tag", "user_tag", "assistant_tag")
        ):
            raise ValueError(
                "Check columns.messages and the role, content, user and assistant tags"
            )
        if len({tags["user_tag"], tags["assistant_tag"], tags.get("system_tag")}) != 3:
            raise ValueError("Use distinct role tags")
    elif "response" not in columns or not ("prompt" in columns or "query" in columns):
        raise ValueError("Alpaca needs prompt or query plus response in columns")
    media = root or (_local(workdir, cfg["media_dir"]) if cfg.get("media_dir") else folder)
    return Recipe(
        "llamafactory",
        _local(folder, item["file_name"]),
        media,
        fmt,
        columns,
        tags,
        limit=_positive(cfg.get("cutoff_len", 2048), "cutoff_len"),
        minimum=_positive(cfg.get("image_min_pixels", 1024), "image_min_pixels"),
        maximum=_positive(cfg.get("image_max_pixels", 589824), "image_max_pixels"),
    )


def _swift(cfg, workdir, root, selected):
    key = _select(cfg.get("dataset"), selected, factory=False)
    if cfg.get("task_type", "causal_lm") != "causal_lm" or cfg.get("rlhf_type"):
        raise ValueError("Only causal language modeling SFT datasets are supported")
    strategy = cfg.get("truncation_strategy") or "delete"
    if strategy not in ("delete", "left", "right"):
        raise ValueError("Only delete, left and right are supported for image chats")
    columns = _mapping(cfg.get("columns") or {}, "columns")
    if len(set(columns.values())) != len(columns):
        raise ValueError("Ambiguous ms-swift column mapping")
    maximum = cfg.get("max_pixels")
    limit = cfg.get("max_length")
    if limit is None:
        limit = cfg.get("max_model_len")
    return Recipe(
        "ms-swift",
        _local(workdir, key),
        root or workdir,
        "auto",
        columns,
        limit=_positive(limit, "max_length") if limit is not None else None,
        maximum=_positive(maximum, "max_pixels") if maximum is not None else None,
        strategy=strategy,
    )


def _family(cfg):
    # Model IDs and template names are hints only. They never trigger a download.
    for key in ("model_type", "model_name_or_path", "model", "template"):
        name = cfg.get(key)
        if not isinstance(name, str):
            continue
        normalized = re.sub(r"[-_.]", "", name.lower().replace("\\", "/").split("/")[-1])
        if normalized.startswith("qwen3vl"):
            return "qwen3-vl"
        if normalized.startswith("qwen25vl"):
            return "qwen2.5-vl"
    return "generic"


def _swift_processor(cfg, stride):
    opts = _mapping(cfg.get("model_kwargs") or {}, "model_kwargs", names=False)
    values = {k.upper(): v for k, v in opts.items()}
    if "SPATIAL_MERGE_SIZE" in values and str(values["SPATIAL_MERGE_SIZE"]) != "2":
        raise ValueError("Only Qwen spatial_merge_size=2 is supported")

    def area(prefix, fallback):
        tokens = "IMAGE_" + prefix + "_TOKEN_NUM"
        pixels = prefix + "_PIXELS"
        if tokens in values:
            count = _positive(values[tokens], tokens)
        elif pixels in values:
            count = _positive(values[pixels], pixels) // (stride**2)
        else:
            count = fallback
        return _positive(count, tokens) * stride**2

    return area("MIN", 4), area("MAX", 16384)


def load_recipe(args):
    workdir = (args.workdir or Path.cwd()).resolve()
    cfg = _read(args.llamafactory or args.ms_swift)
    loader = _factory if args.llamafactory else _swift
    recipe = loader(cfg, workdir, args.root, args.dataset)
    if recipe.source.suffix.lower() not in (".json", ".jsonl") or not recipe.source.is_file():
        raise ValueError(
            "Select one existing local .json or .jsonl file. Check --workdir and the dataset entry"
        )
    recipe.model = args.model or _family(cfg)
    system = cfg.get("default_system" if args.llamafactory else "system")
    if system is not None:
        if not isinstance(system, str) or (args.ms_swift and system.endswith(".txt")):
            raise ValueError("Only inline text is supported as the default system prompt")
        recipe.system = system
    packing = cfg.get("packing")
    if packing is not None and not isinstance(packing, bool):
        raise ValueError("Expected a boolean for packing")
    recipe.packing = bool(packing)
    if getattr(args, "check_labels", False):
        recipe.label_template = check_profile(cfg, recipe)
    if recipe.model in STRIDES:
        if recipe.framework == "llamafactory":
            # Checkpoint defaults are separate from LLaMA-Factory's initial resize.
            recipe.processor_min, recipe.processor_max = (
                (65536, 16777216) if recipe.model == "qwen3-vl" else (3136, 12845056)
            )
        else:
            recipe.processor_min, recipe.processor_max = _swift_processor(
                cfg, STRIDES[recipe.model]
            )
        if recipe.processor_min > recipe.processor_max:
            raise ValueError("Processor minimum exceeds maximum")
    return recipe

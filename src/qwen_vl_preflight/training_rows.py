"""Convert selected local image SFT formats to the scanner's message format."""

import json

from .records import Problem, normalize


def _history(items):
    turns = []
    if items is None:
        return turns
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except ValueError:
            raise Problem("invalid_history") from None
    if not isinstance(items, list):
        raise Problem("invalid_history")
    for pair in items:
        if (
            not isinstance(pair, list)
            or len(pair) != 2
            or not all(isinstance(v, str) for v in pair)
        ):
            raise Problem("invalid_history")
        turns.extend(
            [{"role": "user", "content": pair[0]}, {"role": "assistant", "content": pair[1]}]
        )
    return turns


def _qa(history, instruction, query, reply):
    turns = _history(history)
    parts = [s for s in (instruction, query) if s is not None and s != ""]
    if not all(isinstance(s, str) for s in parts):
        raise Problem("invalid_text")
    turns.append({"role": "user", "content": "\n".join(parts)})
    if reply is not None:
        if not isinstance(reply, str):
            raise Problem("invalid_text")
        turns.append({"role": "assistant", "content": reply})
    return turns


def _turns(items, role_key, text_key, roles):
    if not isinstance(items, list) or not items:
        raise Problem("missing_messages")
    result = []
    for item in items:
        if not isinstance(item, dict) or item.get("tool_calls"):
            raise Problem("unsupported_turn")
        role = item.get(role_key)
        if not isinstance(role, str) or role not in roles:
            raise Problem("invalid_role")
        result.append({"role": roles[role], "content": item.get(text_key)})
    return result


def _check_media(row):
    if any(row.get(key) for key in ("tools", "functions", "objects")):
        raise Problem("unsupported_tools")
    if any(row.get(key) for key in ("video", "videos", "audio", "audios")):
        raise Problem("unsupported_media")
    if any(
        row.get(key) is not None
        for key in ("rejected_response", "rejected_messages", "rejected_images")
    ):
        raise Problem("unsupported_preference")


def _factory(row, formatting, columns, tags):
    def col(key):
        if not columns.get(key):
            return None
        if columns[key] not in row:
            raise Problem("missing_column")
        return row[columns[key]]

    data = {key: col(key) for key in ("images", "videos", "audios", "tools")}
    _check_media(data)
    if formatting == "alpaca":
        messages = _qa(col("history"), col("prompt"), col("query"), col("response"))
    else:
        roles = {tags["user_tag"]: "user", tags["assistant_tag"]: "assistant"}
        if tags.get("system_tag"):
            roles[tags["system_tag"]] = "system"
        messages = _turns(col("messages"), tags["role_tag"], tags["content_tag"], roles)
    if messages[0]["role"] != "system":
        data["system"] = col("system")
    # The SFT converter drops incomplete or wrongly ordered ShareGPT conversations.
    dialog = messages[1:] if messages[0]["role"] == "system" else messages
    if (
        not dialog
        or len(dialog) % 2
        or any(turn["role"] != ("user", "assistant")[i % 2] for i, turn in enumerate(dialog))
    ):
        raise Problem("invalid_sft_dialog")
    if any(not isinstance(turn["content"], str) for turn in messages):
        raise Problem("invalid_content")
    data["messages"] = messages
    return data


def _first(row, names):
    present = [row[k] for k in names if k in row and row[k] is not None]
    if len(present) > 1:
        raise Problem("ambiguous_columns")
    return present[0] if present else None


def _swift_messages(row):
    turns = _first(row, ("messages", "conversation", "conversations"))
    if turns is None:
        reply = _first(
            row,
            (
                "response",
                "answer",
                "output",
                "targets",
                "target",
                "answer_key",
                "answers",
                "solution",
                "text",
                "completion",
                "content",
            ),
        )
        if "instruction" in row and "input" in row:
            return _qa(row.get("history"), row["instruction"], row["input"], reply)
        query = _first(row, ("query", "prompt", "input", "instruction", "question", "problem"))
        return _qa(row.get("history"), None, query, reply)
    if isinstance(turns, str):
        try:
            turns = json.loads(turns)
        except ValueError:
            raise Problem("invalid_content") from None
    if not isinstance(turns, list) or not turns or not isinstance(turns[0], dict):
        raise Problem("missing_messages")
    if "user" in turns[0] or "human" in turns[0]:
        pairs = []
        for turn in turns:
            if not isinstance(turn, dict):
                raise Problem("invalid_history")
            pairs.append(
                [_first(turn, ("user", "human")), _first(turn, ("assistant", "gpt", "bot"))]
            )
        return _history(pairs)
    roles = {
        "user": "user",
        "human": "user",
        "system": "system",
        "gpt": "assistant",
        "bot": "assistant",
        "assistant": "assistant",
    }
    return _turns(
        turns,
        "role" if "role" in turns[0] else "from",
        "content" if "content" in turns[0] else "value",
        roles,
    )


def _swift(row, columns):
    mapped = {}
    for key, value in row.items():
        target = columns.get(key, key)
        if target in mapped:
            raise Problem("ambiguous_columns")
        mapped[target] = value
    _check_media(mapped)
    messages = _swift_messages(mapped)
    data = {"messages": messages}
    if messages[0]["role"] != "system":
        data["system"] = _first(mapped, ("system", "system_prompt"))
    images = _first(mapped, ("images", "image"))
    flags = []
    if images is not None:
        if isinstance(images, (dict, str)):
            images = [images]
        if not isinstance(images, list):
            raise Problem("invalid_image_list")
        paths = []
        for item in images:
            if isinstance(item, dict):
                if item.get("bytes") is not None:
                    raise Problem("unsupported_media")
                item = item.get("path")
            paths.append(item)
        data["images"] = paths
        if all(isinstance(turn["content"], str) for turn in messages):
            missing = len(paths) - sum(t["content"].count("<image>") for t in messages)
            if missing > 0:
                first = next((t for t in messages if t["role"] != "system"), None)
                if not first or first["role"] != "user":
                    raise Problem("invalid_sft_dialog")
                # Swift prepends missing tags, even for a partially tagged conversation.
                first["content"] = "<image>" * missing + first["content"]
                flags.append("swift_added_tags")
    return data, flags


def training_row(row, recipe):
    if isinstance(row, Problem):
        raise row
    if not isinstance(row, dict):
        raise Problem("invalid_record")
    if recipe.framework == "llamafactory":
        adapted = _factory(row, recipe.formatting, recipe.columns, recipe.tags)
        flags = []
    else:
        adapted, flags = _swift(row, recipe.columns)
    if recipe.system and adapted["messages"][0]["role"] != "system" and not adapted.get("system"):
        adapted["system"] = recipe.system
    messages, paths = normalize(adapted)
    return messages, paths, flags

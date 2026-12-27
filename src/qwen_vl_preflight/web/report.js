"use strict";
const $ = (id) => document.getElementById(id);
const { summary, rows } = JSON.parse($("data").textContent);
const cfg = summary.settings;
const quality = cfg.mode === "quality";
const training = cfg.mode === "supervision";
const chat = cfg.mode === "chat" || training;
const captions = {
  supervision: ["SFT label estimate", "监督标签预估"],
  labels: ["Labels kept / total", "标签保留 / 总数"],
  longest: ["Longest uncut input", "最长完整序列"],
  retained: ["After cutoff", "截断后"],
  delimiters: ["Start / end markers", "起始 / 结束标记"],
  dropped: ["Dropped", "整行丢弃"],
  truncated: ["Truncated", "已截断"],
  no_labels: ["No labels left", "监督标签归零"],
  partial_labels: ["Partial labels", "监督标签减少"],
  incomplete_image: ["Incomplete image block", "图像块不完整"],
  still_over: ["Still over limit", "截断后仍超长"],
  unsupported_template_tag: ["Unsupported template tag", "暂不支持该模板标记"],
  scope_supervision: [
    "Estimated with the reference trainer rules. Counts include supervised reply delimiters.",
    "按参考版本的训练规则预估，标签数包含参与监督的回复结束标记和换行。",
  ],
  p_supervision: [
    "At {n} tokens, review retained labels and both image markers. Dropped rows have no output sequence.",
    "当前上限为 {n}。请复核保留的监督标签和图像边界标记，整行丢弃时没有输出序列。",
  ],
  advice_dropped: [
    "This row exceeds the limit and would be skipped. Try increasing the limit or lowering the pixel cap.",
    "样本超长，预计会被跳过。可尝试提高序列上限或降低单图像素上限。",
  ],
  advice_no_labels: [
    "No causal targets survive. Increase the limit or reduce the prompt or image budget.",
    "截断后没有可用于计算损失的标签。可提高序列上限、缩短提示词或减少图像 token。",
  ],
  advice_partial_labels: [
    "Some response targets are lost. Check whether the final reply is still supervised.",
    "部分回复标签丢失，请检查最后一轮回复是否仍然参与训练。",
  ],
  advice_incomplete_image: [
    "Check the visual tokens and delimiters below. A missing marker can break image alignment.",
    "请检查下方的视觉 token 和起止标记。边界标记丢失可能影响图文对齐。",
  ],
  advice_still_over: [
    "Protected image tokens alone exceed the limit. Reduce the image budget or increase the length.",
    "受保护的图像 token 已经超长。可降低图像预算或提高序列上限。",
  ],
  swift_added_tags: ["Implicit image tags", "自动补图像标记"],
  advice_swift_added_tags: [
    "ms-swift prepends missing image tags to the first prompt. Check which image goes with which question.",
    "ms-swift 会将缺少的图片标记补在首条提问前。请确认图片与提问仍然一一对应。",
  ],
  missing_column: ["Missing mapped column", "映射列缺失"],
  invalid_history: ["Invalid history", "历史对话格式错误"],
  ambiguous_columns: ["Ambiguous columns", "列名冲突"],
  invalid_sft_dialog: ["Invalid SFT dialog", "训练对话不完整或顺序错误"],
  unsupported_preference: ["Preference example", "暂不支持偏好数据"],
  invalid_resize: ["Invalid resize", "缩放尺寸无效"],
  turn_budget: ["Per-turn length allocation", "分轮分配长度"],
  delete: ["Drop overlong rows", "丢弃超长样本"],
  left: ["Left truncation", "左截断"],
  right: ["Right truncation", "右截断"],
  training: ["Trainer", "训练策略"],
  packing: ["Packing enabled", "已配置样本打包"],
  scope_recipe: [
    "All rows in one local file, before sampling and packing.",
    "检查单个本地文件中的全部样本，未模拟采样和打包。",
  ],
  scope_chat: [
    "Lengths use the local HF chat template. Cuts simulate a right-side limit. The trainer may retain different tokens.",
    "按本地 HF 模板计算长度，截断位置为右截断模拟。训练器实际保留的 token 可能不同。",
  ],
  area: ["Processor pixel range", "处理器像素范围"],
  stages: ["Original → pre-resize → processor", "原图 → 预缩放 → 处理器"],
  precap: ["Resize cap", "预缩放上限"],
  simulation: ["Right-truncation simulation", "右截断模拟"],
  risk_delete: [
    "Rows at risk of being dropped at this limit: {n}.",
    "当前上限下，有 {n} 条样本可能被丢弃。",
  ],
  risk_left: [
    "Check {n} overlong samples against the trainer's left truncation.",
    "请按训练器的左截断规则复核 {n} 条超长样本。",
  ],
  risk_right: [
    "Check how the trainer preserves image tokens in {n} overlong samples.",
    "请复核训练器如何保留 {n} 条超长样本中的视觉 token。",
  ],
  risk_turn_budget: [
    "Check per-turn allocation for {n} overlong samples.",
    "请按分轮预算复核 {n} 条超长样本。",
  ],
  offline: ["Local report", "本地报告"],
  lang: ["中文", "English"],
  title: ["Dataset overview", "数据集概览"],
  demo: ["Demo", "示例"],
  download: ["Export filtered CSV", "导出筛选结果 CSV"],
  chat: ["Full chat", "完整对话"],
  lower_bound: ["Image lower bound", "图像长度下界"],
  quality: ["Quality only", "仅检查质量"],
  header: ["Image headers", "图像头检查"],
  decode: ["Full decode", "完整解码"],
  total: ["Total samples", "样本总数"],
  images: ["Images", "图片数"],
  times: ["image references", "次图片引用"],
  multi: ["Multi-image", "多图样本"],
  invalid: ["Invalid", "无效样本"],
  warnings: ["Quality flags", "质量提醒"],
  overflow: ["Over limit", "超出上限"],
  distribution: ["Sample outcomes", "样本状态分布"],
  cap: ["Max pixels", "像素上限"],
  limit: ["Limit", "序列上限"],
  common: ["Top issues", "常见问题"],
  samples: ["Sample inspector", "样本明细"],
  reset: ["Reset", "重置"],
  status: ["All outcomes", "全部状态"],
  flag: ["All issues", "全部问题"],
  q: ["Row number", "输入行号"],
  row: ["Row", "行号"],
  turns: ["Turns", "消息数"],
  visual: ["Visual tokens", "视觉 token"],
  tokens: ["Length", "序列长度"],
  min: ["Min. length", "长度下界"],
  outcome: ["Outcome", "检查结果"],
  reason: ["Issue", "问题"],
  show: ["View", "查看"],
  prev: ["Previous", "上一页"],
  next: ["Next", "下一页"],
  close: ["Close", "关闭"],
  help: ["Review", "需要复核"],
  lines: ["1-based JSONL line numbers", "JSONL 原文件行号，从 1 开始"],
  indexes: ["1-based JSON positions", "JSON 数组位置，从 1 开始"],
  privacy: [
    "This file omits messages, IDs, image paths and pixels.",
    "本报告不含对话原文、样本 ID、图片路径或像素内容。",
  ],
  empty: ["No matching samples", "没有匹配的样本"],
  none: ["No issues detected in these checks.", "本次检查未发现问题。"],
  generic: ["Generic", "通用"],
  checked: ["Checked", "已检查"],
  fits: ["Fits", "长度合适"],
  lost_image: ["Lost image", "整图丢失"],
  split_image: ["Split image", "图片截断"],
  missing_vision_end: ["Missing end marker", "结束标记丢失"],
  tail_cut: ["Tail cut", "尾部截断"],
  over_minimum: ["Definitely over", "确定超长"],
  unresolved: ["Unresolved", "待确认"],
  missing_image: ["Missing image", "图片缺失"],
  placeholder_mismatch: ["Placeholder mismatch", "占位符不匹配"],
  duplicate: ["Duplicate sample", "重复样本"],
  missing_reply: ["Missing final reply", "缺少最终回复"],
  blank_reply: ["Blank reply", "空白回复"],
  role_order: ["Unexpected role order", "角色顺序异常"],
  repeated_image: ["Repeated image path", "同一图片多次引用"],
  invalid_json: ["Invalid JSON", "JSON 格式错误"],
  nonlocal_path: ["Non-local path", "非本地相对路径"],
  outside_root: ["Outside root", "超出根目录"],
  missing_messages: ["Missing messages", "缺少消息"],
  unreadable_image: ["Unreadable image", "图片无法读取"],
  unsupported_media: ["Unsupported media", "不支持的媒体"],
  no_images: ["No images", "缺少图片"],
  empty_turn: ["Empty turn", "消息为空"],
  exif_orientation: ["EXIF rotation", "EXIF 方向异常"],
  invalid_role: ["Invalid role", "角色错误"],
  invalid_record: ["Invalid record", "记录格式错误"],
  invalid_image_path: ["Invalid image path", "图片路径有误"],
  multi_frame_image: ["Multi-frame image", "多帧图片"],
  p_quality: [
    "Only format, file and conversation checks were run. Sequence length was not measured.",
    "仅检查格式、文件与对话质量，未测量序列长度。",
  ],
  p_lower_bound: [
    "The lower bound excludes text. Unresolved samples can still exceed the limit.",
    "下界不含正文。待确认的样本仍可能在加入文本后超长。",
  ],
  p_chat: [
    "Right truncation keeps the first {n} tokens. Select a row to inspect individual image spans.",
    "右截断保留前 {n} 个 token。点击样本可查看逐图 token 区间。",
  ],
  restored_h: [
    "{n} samples that exceeded the limit at the first pixel cap now fit.",
    "首个像素上限下超长的样本中，有 {n} 条现在能放下。",
  ],
  duplicate_of: ["First occurrence", "首次出现于"],
  img: ["Image", "图片"],
  lost: ["visual tokens removed", "个视觉 token 被截断"],
  kept: ["All visual tokens retained", "视觉 token 均保留"],
  span: ["Token span", "区间"],
  thumb: ["including thumbnail", "含缩略图"],
  tiles: ["tiles", "分块"],
  advice_invalid: [
    "Check the source row and the indicated image position before retrying.",
    "请检查原始行和对应的图片位置，再重新运行。",
  ],
  advice_missing_image: [
    "Check the relative filename under your image root. Use --root if the files live elsewhere.",
    "核对根目录下的相对文件名。图片存放在其他目录时请指定 --root。",
  ],
  advice_placeholder_mismatch: [
    "Match every user-side <image> to a file, in order.",
    "按顺序让用户消息中的每个 <image> 对应一张图片。",
  ],
  advice_duplicate: [
    "Check whether this identical example should receive extra training weight.",
    "核对是否有意重复样本来提高其训练权重。",
  ],
  advice_split_image: [
    "The limit falls inside an image. Try a longer sequence or a smaller image cap and check task quality.",
    "上限落在图像区间内。可比较更长的序列或更小的像素上限，并复核图像细节。",
  ],
  advice_lost_image: [
    "Truncation drops an entire image. Check the budget and the order of image blocks.",
    "截断丢弃了整张图片，请检查预算和图像顺序。",
  ],
  advice_tail_cut: [
    "Images survive, but later tokens are cut. Inspect the training labels.",
    "图片保留完整，后续 token 被截断。请检查训练标签。",
  ],
  advice_missing_vision_end: [
    "The closing image marker is cut. Increase the limit and recheck the answer.",
    "图像结束标记被截断，请提高上限并检查回复是否完整。",
  ],
  advice_fits: [
    "The serialized chat fits under this limit before packing or trainer-specific transforms.",
    "在打包和训练器自定义处理前，完整对话没有超过上限。",
  ],
  advice_over_minimum: [
    "The visual input alone exceeds this limit. Review image sizes or the sequence limit.",
    "仅视觉输入已超长，请复核图片大小或序列上限。",
  ],
  advice_missing_reply: [
    "A training example usually ends with an assistant response. Prompt-only evaluation may be intentional.",
    "训练样本通常应以助手回复结尾。用于评测的提问样本可能有意省略回复。",
  ],
  advice_role_order: [
    "Check that user and assistant turns alternate after any system message.",
    "检查系统消息之后的用户与助手消息是否交替出现。",
  ],
  advice_blank_reply: [
    "An assistant message contains only whitespace. Check the labels.",
    "助手回复仅有空白字符，请检查标签。",
  ],
  advice_repeated_image: [
    "A path occurs more than once in this sample. Verify the image order.",
    "本条样本多次引用同一路径，请核对图片顺序。",
  ],
};
const paths = {
  search: "M17 17l4 4M18 10.5a7.5 7.5 0 1 1-15 0 7.5 7.5 0 0 1 15 0",
  total: "m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5",
  lock: "M5 10h14v11H5zM8 10V7a4 4 0 1 1 8 0v3M12 14v3",
  globe: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M2 12h20M12 2c-6 6-6 14 0 20 6-6 6-14 0-20",
  download: "M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5",
  overflow: "M4 6h9M4 12h6M4 18h9M17 3v18m-4-12 3 3-3 3m7-9h1m-1 12h1",
  warnings: "m2 20 10-17 10 17zM12 10v4m0 3v.1",
  invalid: "M22 12a10 10 0 1 1-20 0 10 10 0 0 1 20 0M9 9l6 6m0-6-6 6",
  multi: "M3 3h15v14H3zM7 21h15V7M3 15l6-6 3 3 2-2 4 4M13 7h.1",
  left: "m15 6-6 6 6 6",
  right: "m9 6 6 6-6 6",
  close: "M6 6l12 12m0-12L6 18",
};
const palette = {
  dropped: ["#be5b99", "#fdebf6", "#902b6c"],
  total: ["#6553e2", "#eeebff", "#5141c9"],
  fits: ["#18a789", "#def7ed", "#076851"],
  warnings: ["#d79014", "#fff4dd", "#885809"],
  invalid: ["#e25a6b", "#ffeaed", "#b43147"],
  overflow: ["#ed8147", "#fff0e6", "#ad470e"],
  tail_cut: ["#9363d5", "#f3ebff", "#6631a1"],
  lost_image: ["#be5b99", "#fdebf6", "#902b6c"],
  unresolved: ["#7090cc", "#ecf2ff", "#395a96"],
};
const colors = (key) =>
  palette[key] ||
  palette[{ checked: "fits", multi: "fits", missing_vision_end: "warnings" }[key] || "overflow"];
const setTone = (el, key) =>
  ["--tone", "--tint", "--text"].forEach((name, n) => el.style.setProperty(name, colors(key)[n]));
const fmt = (value) => (value == null ? "–" : value.toLocaleString("en-US"));
const ratio = (part, base = summary.records) =>
  ((part * 100) / base).toFixed(1).replace(/\.0$/, "") + "%";
const icon = (name) =>
  '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' + paths[name] + '"/></svg>';
let zh = navigator.language.toLowerCase().startsWith("zh");
const t = (key, n) =>
  captions[key]?.[zh ? 1 : 0].replace("{n}", fmt(n)) ?? key.replaceAll("_", " ");
const model = () =>
  ({
    "qwen3-vl": "Qwen3-VL",
    "qwen2.5-vl": "Qwen2.5-VL",
    "llava-1.5": "LLaVA 1.5",
    "internvl3-hf": "InternVL3 HF",
  })[cfg.model] || t("generic");
function node(tag, cls = "", label) {
  const el = document.createElement(tag);
  if (cls) el.className = cls;
  if (label != null) el.textContent = label;
  return el;
}
function btn(cls, action, label) {
  const el = node("button", cls, label);
  el.onclick = action;
  return el;
}
function opts(el, entries) {
  const before = el.value;
  el.replaceChildren(...entries.map(([v, label]) => new Option(label, v)));
  if (entries.some(([k]) => String(k) === before)) el.value = before;
}
function outcome(key) {
  const el = node("span", "outcome");
  setTone(el, key);
  el.append(node("span", "dot"), t(key));
  el.title = key;
  return el;
}
function track(key, percent) {
  const el = node("span", "track"),
    fill = node("span");
  setTone(el, key);
  fill.style.width = Math.min(100, percent) + "%";
  el.append(fill);
  return el;
}
const isOver = (k) =>
  [
    "tail_cut",
    "missing_vision_end",
    "lost_image",
    "split_image",
    "over_minimum",
    "dropped",
    "truncated",
  ].includes(k);
const issues = { ...summary.problems, ...summary.quality.flags };
const ranked = Object.keys(issues).sort((a, b) => issues[b] - issues[a]);
let current,
  counts,
  results = [],
  page = 0;
const pageSize = 20;
function read(row) {
  const budget = row.budgets?.[$("cap").selectedIndex];
  const [status, index] = budget?.outcomes[$("limit").selectedIndex] || [
    "invalid",
    row.image_index,
  ];
  const retained = budget?.retention?.[$("limit").selectedIndex];
  return { budget, status, index, retained };
}
function filterBy(status = "", flag = "") {
  $("status").value = status;
  $("flag").value = flag;
  $("q").value = "";
  filter();
}
function filter() {
  const status = $("status").value,
    flag = $("flag").value,
    search = $("q").value.trim();
  results = rows.filter((r) => {
    if (search && r.row !== Number(search)) return false;
    const { status: actual, retained } = read(r);
    if (
      flag === "warnings"
        ? !r.flags.length
        : flag && flag !== r.issue && !r.flags.includes(flag) && !retained?.flags.includes(flag)
    )
      return false;
    if (status === "multi") return r.images > 1;
    if (status === "help") return r.issue || r.flags.length || isOver(actual);
    return status === "overflow" ? isOver(actual) : !status || status === actual;
  });
  page = 0;
  document
    .querySelectorAll(".metric")
    .forEach((el) =>
      el.setAttribute(
        "aria-pressed",
        !search && el.dataset.key !== "total" && el.dataset.key === (flag || status),
      ),
    );
  table();
}
function overview() {
  current =
    summary.scenarios[$("cap").selectedIndex * cfg.limits.length + $("limit").selectedIndex];
  const { recovered, ...outcomes } = current.counts;
  counts = { ...outcomes, invalid: summary.invalid };
  const overflow = Object.keys(counts)
    .filter(isOver)
    .reduce((n, k) => n + counts[k], 0);
  $("metrics").replaceChildren();
  const metrics = [
    ["total", summary.records, fmt(summary.quality.image_references) + " " + t("times")],
    quality ? ["multi", summary.quality.multi_image_rows] : ["overflow", overflow],
    ["invalid", summary.invalid],
    ["warnings", summary.quality.flagged_rows],
  ];
  for (const [k, n, extra] of metrics) {
    const card = btn("metric", () =>
      k === "warnings" ? filterBy("", k) : filterBy(k === "total" ? "" : k),
    );
    card.dataset.key = k;
    setTone(card, k);
    const pic = node("i");
    pic.innerHTML = icon(k);
    const value = node("strong", "", fmt(n));
    value.append(node("small", "", extra || ratio(n)));
    card.append(t(k), pic, value);
    $("metrics").append(card);
  }
  $("bar").replaceChildren();
  $("legend").replaceChildren();
  for (const [k, n] of Object.entries(counts)) {
    if (!n) continue;
    const key = btn("key", () => filterBy(k));
    setTone(key, k);
    key.append(node("span", "dot"), t(k), node("b", "", fmt(n)), node("small", "", ratio(n)));
    $("legend").append(key);
    const part = btn("", () => filterBy(k));
    setTone(part, k);
    part.title = t(k) + " · " + fmt(n);
    part.setAttribute("aria-label", part.title);
    part.style.flex = String(n);
    $("bar").append(part);
  }
  $("note").textContent = recovered
    ? t("restored_h", recovered)
    : t("p_" + cfg.mode, current.limit);
  if (training && summary.valid) {
    const { kept_labels, labels, longest } = current.supervision;
    $("note").textContent =
      t("labels") +
      " " +
      fmt(kept_labels) +
      " / " +
      fmt(labels) +
      " (" +
      ratio(kept_labels, labels) +
      ") · " +
      t("longest") +
      " " +
      fmt(longest);
  }
  if (cfg.recipe && overflow && !training) {
    $("note").prepend(t("risk_" + cfg.recipe.training_strategy, overflow) + " ");
  }
  const top = { ...issues };
  for (const [key, n] of Object.entries(current.training_flags || {})) if (n) top[key] = n;
  for (const [k, n] of Object.entries(counts)) if (n && isOver(k)) top[k] = n;
  const order = Object.keys(top).sort((a, b) => top[b] - top[a]);
  $("issue-count").textContent = order.length > 5 ? "Top 5 / " + order.length : "";
  $("ranking").replaceChildren();
  if (!order.length) $("ranking").append(node("p", "muted", t("none")));
  for (const k of order.slice(0, 5)) {
    const el = btn("rank", () => (isOver(k) ? filterBy(k) : filterBy("", k)));
    const style = isOver(k) ? k : summary.problems[k] ? "invalid" : "warnings";
    el.title = t(k);
    el.append(
      node("span", "label", t(k)),
      track(style, (100 * top[k]) / top[order[0]]),
      node("b", "", fmt(top[k])),
    );
    $("ranking").append(el);
  }
  filter();
}
function table() {
  const total = results.length,
    pages = Math.max(1, Math.ceil(total / pageSize));
  $("shown").textContent = fmt(total) + " / " + fmt(summary.records);
  $("download").disabled = !total;
  $("page").textContent = fmt(page + 1) + " / " + fmt(pages);
  $("prev").disabled = !page;
  $("next").disabled = page + 1 >= pages;
  const body = $("body");
  body.replaceChildren();
  if (!total) {
    const tr = node("tr"),
      td = node("td", "empty", t("empty"));
    td.colSpan = $("columns").children.length;
    tr.append(td);
    body.append(tr);
  }
  for (const r of results.slice(page * pageSize, (page + 1) * pageSize)) {
    const { budget: b, status, retained } = read(r);
    const tr = node("tr");
    tr.dataset.row = r.row;
    tr.onclick = () => inspect(r);
    const first = node("td"),
      link = node("button", "", "#" + r.row);
    link.setAttribute("aria-label", t("show") + " #" + r.row);
    first.append(link);
    tr.append(first, node("td", "", fmt(r.images)), node("td", "", fmt(r.turns)));
    if (!quality) {
      const length = training ? b?.labels : (b?.sequence_length ?? b?.minimum_length);
      const td = node("td"),
        line = node(
          "span",
          "line",
          training && b ? fmt(retained.kept_labels) + " / " + fmt(length) : fmt(length),
        );
      if (length && !training) line.append(track(status, (100 * length) / current.limit));
      td.append(line);
      tr.append(node("td", "", fmt(b?.image_tokens)), td);
    }
    const state = node("td");
    state.append(outcome(status));
    const flags = [...(retained?.flags || []), ...r.flags];
    const reason = node(
      "td",
      "muted",
      r.issue
        ? t(r.issue)
        : flags.length
          ? t(flags[0]) + (flags.length > 1 ? " +" + (flags.length - 1) : "")
          : "–",
    );
    const arrow = node("td");
    arrow.innerHTML = "<i>" + icon("right") + "</i>";
    tr.append(state, reason, arrow);
    body.append(tr);
  }
}
function inspect(r) {
  const { budget: b, status, index, retained } = read(r);
  const box = $("details");
  $("detail-title").textContent = t("row") + " #" + r.row;
  box.replaceChildren(outcome(status));
  if (cfg.recipe && chat && !training && isOver(status)) {
    box.append(" · " + t("simulation"));
    box.append(node("p", "muted", t("training") + " · " + t(cfg.recipe.training_strategy)));
  }
  if (index) box.append("  ·  " + t("img") + " " + index);
  if (r.issue) box.append(node("p", "", t(r.issue) + "  ·  " + r.issue));
  const help = ["advice_" + r.issue, "advice_" + status, "p_" + cfg.mode].find((k) => captions[k]);
  box.append(node("div", "advice", t(help, current.limit)));
  for (const key of [...(retained?.flags || []), ...r.flags]) {
    const label = node("strong", "", t(key));
    if (key === "duplicate") label.append("  ·  " + t("duplicate_of") + " #" + r.duplicate_of);
    box.append(label, node("div", "advice", t("advice_" + key)));
  }
  if (b) {
    box.append(
      node("p", "", t("images") + " " + fmt(r.images) + "  ·  " + t("turns") + " " + fmt(r.turns)),
    );
    if (!quality)
      box.append(
        node(
          "p",
          "",
          t(chat ? "tokens" : "min") +
            "  " +
            fmt(b.sequence_length ?? b.minimum_length) +
            " / " +
            fmt(current.limit) +
            "  ·  " +
            t("visual") +
            " " +
            fmt(b.image_tokens),
        ),
      );
    if (retained) {
      box.append(
        node("strong", "", t("labels") + "  " + fmt(retained.kept_labels) + " / " + fmt(b.labels)),
      );
      if (retained.kept_length != null)
        box.append(
          node(
            "p",
            "",
            t("retained") +
              " · " +
              t("tokens") +
              " " +
              fmt(retained.kept_length) +
              " · " +
              t("visual") +
              " " +
              fmt(retained.kept_image_tokens),
          ),
        );
    }
    for (const im of b.images) {
      const card = node("div", "image");
      const heading = node("div", "between");
      heading.append(
        node("strong", "", t("img") + " " + im.index),
        node("span", "", quality ? "" : fmt(im.tokens) + " tokens"),
      );
      card.append(heading);
      let size = im.width + " × " + im.height;
      if (im.prepared_width) {
        card.append(node("div", "muted", t("stages")));
        size += " → " + im.prepared_width + " × " + im.prepared_height;
      }
      if (im.resized_width) size += " → " + im.resized_width + " × " + im.resized_height;
      if (im.tiles)
        size +=
          " · " +
          (im.tiles + Number(im.thumbnail)) +
          " " +
          t("tiles") +
          (im.thumbnail ? " (" + t("thumb") + ")" : "");
      card.append(node("div", "muted", size));
      const after = retained?.images[im.index - 1];
      if (after) {
        const intact = after.start && after.end && after.kept === im.tokens;
        card.append(track(intact ? "fits" : "overflow", (100 * after.kept) / im.tokens));
        card.append(
          node(
            "div",
            "",
            t("retained") +
              " " +
              fmt(after.kept) +
              " / " +
              fmt(im.tokens) +
              " · " +
              t("delimiters") +
              " " +
              (after.start ? "✓" : "✗") +
              " / " +
              (after.end ? "✓" : "✗"),
          ),
        );
      } else if (chat && !training) {
        const lost = Math.max(0, Math.min(im.tokens, im.pad_end - current.limit));
        card.append(track(lost ? "overflow" : "fits", 100 * (1 - lost / im.tokens)));
        card.append(
          node(
            "div",
            "",
            t("span") +
              " [" +
              im.pad_start +
              ", " +
              im.pad_end +
              ")  ·  " +
              (lost ? fmt(lost) + " " + t("lost") : t("kept")),
          ),
        );
      }
      box.append(card);
    }
  }
  $("dialog").showModal();
  $("dialog").scrollTop = 0;
}
function download() {
  const lines = [
    "row,model,max_pixels,limit,status,issue,flags,duplicate_of,image_index,images,turns,image_tokens,minimum_length,sequence_length" +
      (cfg.recipe ? ",framework,training_strategy" : "") +
      (training ? ",labels,kept_labels,kept_length,kept_image_tokens,training_flags" : ""),
  ];
  // Fields contain only counts and internal codes. Never include input strings.
  for (const r of results) {
    const { budget: b, status, index, retained } = read(r);
    lines.push(
      [
        r.row,
        cfg.model,
        current.max_pixels,
        current.limit,
        status,
        r.issue,
        r.flags.join("|"),
        r.duplicate_of,
        index,
        r.images,
        r.turns,
        b?.image_tokens,
        b?.minimum_length,
        b?.sequence_length,
        ...(cfg.recipe ? [cfg.recipe.name, cfg.recipe.training_strategy] : []),
        ...(training
          ? [
              b?.labels,
              retained?.kept_labels,
              retained?.kept_length,
              retained?.kept_image_tokens,
              retained?.flags.join("|"),
            ]
          : []),
      ].join(","),
    );
  }
  const url = URL.createObjectURL(
    new Blob([lines.join("\r\n") + "\r\n"], { type: "text/csv;charset=utf-8" }),
  );
  const a = node("a");
  a.href = url;
  a.download = "vlm-preflight-rows.csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
function refresh() {
  document.documentElement.lang = zh ? "zh-CN" : "en";
  document.title = t("title") + " · VLM Preflight";
  document.querySelectorAll("[data-t]").forEach((el) => (el.textContent = t(el.dataset.t)));
  $("meta").replaceChildren(
    ...[model(), t(cfg.mode), t(cfg.image_check)].map((s) => node("span", "", s)),
  );
  for (const key of ["q", "status", "flag", "prev", "next", "close", "cap", "limit"])
    $(key).setAttribute("aria-label", t(key));
  $("q").placeholder = t("q");
  if (cfg.recipe) {
    const r = cfg.recipe;
    $("protocol").hidden = false;
    const name = r.name === "llamafactory" ? "LLaMA-Factory" : "ms-swift";
    $("source").textContent =
      name +
      (training ? " " + r.reference_version + " · " + r.label_template : "") +
      " · " +
      r.format;
    $("policy").textContent = [t("training"), t(r.training_strategy), r.packing ? t("packing") : ""]
      .filter(Boolean)
      .join(" · ");
    const scope = [t("scope_recipe")];
    if (chat) scope.push(t(training ? "scope_supervision" : "scope_chat"));
    if (r.processor_min_pixels) {
      scope.push(
        t("area") + " " + fmt(r.processor_min_pixels) + " – " + fmt(r.processor_max_pixels),
      );
      $("cap-box").querySelector("span").textContent = t("precap");
    }
    $("scope").textContent = scope.join(" ");
  }
  $("numbering").textContent = t(cfg.numbering.includes("JSONL") ? "lines" : "indexes");
  const states = [
    "help",
    quality ? "multi" : "overflow",
    "invalid",
    ...Object.keys(summary.scenarios[0].counts).filter((k) => k !== "recovered"),
  ];
  opts($("status"), [["", t("status")], ...states.map((k) => [k, t(k)])]);
  const flags = [...Object.keys(summary.scenarios[0].training_flags || {}), ...ranked];
  opts($("flag"), [["", t("flag")], ["warnings", t("warnings")], ...flags.map((k) => [k, t(k)])]);
  const cols = [
    "row",
    "images",
    "turns",
    ...(quality ? [] : ["visual", training ? "labels" : chat ? "tokens" : "min"]),
    "outcome",
    "reason",
  ];
  $("columns").replaceChildren(...cols.map((k) => node("th", "", t(k))), node("th"));
  overview();
}
document.querySelectorAll("[data-icon]").forEach((el) => (el.innerHTML = icon(el.dataset.icon)));
document.querySelector("table").classList.toggle("quality", quality);
$("version").textContent = cfg.version === "source" ? "source" : "v" + cfg.version;
$("demo").hidden = !cfg.demo;
opts(
  $("cap"),
  cfg.max_pixels.map((n, i) => [i, fmt(n)]),
);
opts(
  $("limit"),
  cfg.limits.map((n, i) => [i, fmt(n)]),
);
$("cap-box").hidden = cfg.max_pixels[0] === null;
$("limit-box").hidden = quality;
$("settings").hidden = quality;
$("cap").onchange = $("limit").onchange = overview;
$("status").onchange = $("flag").onchange = $("q").oninput = filter;
$("prev").onclick = () => {
  page--;
  table();
};
$("next").onclick = () => {
  page++;
  table();
};
$("clear").onclick = () => filterBy();
$("close").onclick = () => $("dialog").close();
$("lang").onclick = () => {
  zh = !zh;
  refresh();
};
$("download").onclick = download;
refresh();

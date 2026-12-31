"""Human-readable index of immutable decision and milestone records."""
from html import escape
from math import isfinite
from statistics import mean, median


def _show(value, percent=False):
    if isinstance(value, (int, float)) and isfinite(value):
        return format(value, ".4%" if percent else ".5f")
    return "未测"


def append_round(out, number, row, *, milestone=False):
    kind = "milestone" if milestone else "decision"
    title = "累计复测" if milestone else "第"
    status = ("异常" if "fatal" in row else "正式晋级" if row.get("accepted")
              else "暂存待复测" if row.get("temporary") else "局部有效" if row.get("local")
              else "未晋级")
    if row.get("functional") and row.get("accepted"):
        status = "功能阶段通过"
    lines = [f"## {title} {number} {'轮' if not milestone else ''} · {status} "
             f"[原始记录]({kind}-{number}.json)"]

    def add(label, value):
        if value is not None and value != "":
            lines.append(f"- {label}　{escape(' '.join(str(value).split()))}")

    add("目标", row.get("goal", {}).get("text"))
    add("功能验收", row.get("functional"))
    add("KV 复用", row.get("kv"))
    add("版本", f"{row['parent']} → {row['candidate']}")
    if milestone:
        add("累计候选", " → ".join(row["chain"]))
    else:
        direction = row["direction"]
        ev = direction.get("evidence") or {}
        add("优化点", f"{direction['name']} · {ev.get('name') or ev.get('site', '')} "
            f"{ev.get('kind', '')}={_show(ev.get('value'))}")
        add("决策", f"{direction.get('role', '')} · Profile {row['profile']} · "
            f"预估 {_show(direction.get('predicted_us'))} µs · ROI {_show(direction.get('roi'))}")
        for key, label in (("why", "选择原因"), ("mechanism", "假设"), ("alternative", "其他解释"),
                           ("falsify", "证伪条件")):
            add(label, direction.get(key))
        add("修改说明", row.get("why"))
        add("改动层", ", ".join(row.get("changed_layers", [])))
        add("候选文件", row["path"])
        add("组合来源", ", ".join(row.get("combines") or []))
    for key, pair in row.items():
        if key.endswith("_outputs") and isinstance(pair, list) and len(pair) == 2:
            add(key, "输出摘要一致" if pair[0] == pair[1] else "输出摘要不一致")
    measured = False
    for key in ("floor", "exploration_floor", "screen_floor", "holdout_floor"):
        if key in row:
            add(key, _show(row[key], True))
    for stage in ("initial_screen", "screen", "confirm", "validation", "holdout"):
        data = row.get(stage) or {}
        for case in data.get("cases") or [data]:
            gain = case.get("gain", case.get("worst_case_gain"))
            if gain is None:
                continue
            measured = True
            ci = case.get("paired_ci95") or case.get("ci95") or []
            interval = ", ".join(_show(x, True) for x in ci) or "未测"
            before, after = case.get("baseline_ms"), case.get("candidate_ms")
            if case.get("metric") and isinstance(case.get("ms"), list) and len(case["ms"]) == 2:
                before, after = (mean(map(median, arm)) for arm in case["ms"])
            label = case.get("case", case.get("metric", ""))
            add(stage, f"{label} {_show(before)} → "
                f"{_show(after)} ms · 收益 {_show(gain, True)} · "
                f"95% CI [{interval}] · P95 增长 {_show(case.get('p95_growth'), True)}")
    if not measured:
        add("端到端效果", "无可用测量")
    if row.get("local"):
        add("局部收益", _show(row["local"].get("gain"), True))
    add("结论", f"{row.get('stage', '')} · {row.get('fatal', row.get('lesson', ''))}")
    add("归因", row.get("feedback", {}).get("cause"))
    add("后续", row.get("next"))
    add("耗时", f"更新 {_show((row.get('update') or {}).get('seconds'))} s · "
        f"试验 {_show(row.get('trial_seconds'))} s · 含编辑 {_show(row.get('cost_s'))} s")
    with (out / "rounds.md").open("a", encoding="utf-8") as stream:
        if not stream.tell():
            stream.write("# 优化记录（正收益表示改善，轮号与 decision 文件一致）\n\n")
        stream.write("\n".join(lines) + "\n\n")

"""Dependency-free serving report. Keep measured, warmup and replay populations separate."""
from collections import Counter, defaultdict
from html import escape
import csv
import gzip
from importlib.resources import files
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median
from .latency import delivery_metrics


def read_events(path):
    path = Path(path)
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf8") as f:
        return [json.loads(s) for s in f if s.strip()]


def _p95(xs):
    return sorted(xs)[ceil(.95*len(xs))-1]


def _mean(rows, keys):
    return {k: mean(r[k] for r in rows) for k in keys}


def _cell(value):
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, (tuple, list, dict)):
        value = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")):
        return "'" + value
    return value


def _export(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf8") as f:
        fields = dict.fromkeys(k for r in rows for k in r)
        writer = csv.DictWriter(f, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _cell(v) for k, v in row.items()})


def _request(t, r):
    start, end = t["begin"], t["end"]
    times = (start, r["begin"], *(x[0] for x in r["chunks"]), r["ready"], r["first"],
             *(x[0] for x in r["packets"]), r["last"], end)
    if not all(map(isfinite, times)) or list(times) != sorted(times) or end <= start:
        raise ValueError("invalid time order")
    if (type(r["slot"]) is not int or type(r["errors"]) is not int or r["errors"] < 0
            or r["length"] <= 0 or not 0 <= r["hit"] <= r["length"]
            or sum(v for _, v in r["chunks"]) != r["length"]-r["hit"]
            or any(v < 0 for _, v in r["chunks"])
            or r["tokens"] < 1 or any(v <= 0 for _, v in r["packets"])
            or 1+sum(v for _, v in r["packets"]) != r["tokens"]
            or r["last"] != (r["packets"][-1][0] if r["packets"] else r["first"])):
        raise ValueError("inconsistent prefix, output or packet counts")
    if r.get("output_digest") and r.get("reference_digest"):
        if (r["output_digest"] != r["reference_digest"]) != bool(r["errors"]):
            raise ValueError("output digest and reported errors disagree")
    request = dict(slot=r["slot"], length=r["length"], hits=r["hit"], tokens=r["tokens"],
                errors=r["errors"], sequence=r.get("sequence", r["slot"]),
                wait_ms=r["begin"]-start, prefill_ms=r["ready"]-r["begin"],
                join_ms=r["first"]-r["ready"], ttft_ms=r["first"]-start,
                decode_ms=r["last"]-r["first"], last_ms=r["last"]-start,
                chunks=[[ts-start, n] for ts,n in r["chunks"]],
                packets=[[ts-start, n] for ts,n in r["packets"]],
                input_digest=r.get("input_digest"), output_digest=r.get("output_digest"),
                reference_digest=r.get("reference_digest"))
    for k in ("draft_width","kept","decode_rounds"):
        if k in r:
            request[k] = r[k]
    request.update(delivery_metrics([request]))
    return request


def _batch(t):
    if type(t["serial"]) is not int or type(t["rep"]) is not int:
        raise ValueError("expected numeric batch id and repetition")
    rows = [_request(t,r) for r in t["rows"]]
    if not rows or [r["slot"] for r in rows] != list(range(len(rows))):
        raise ValueError("missing or unordered request slot")
    arm = t.get("arm") or t.get("kind") or t["variant"]
    n = sum(r["tokens"] for r in rows)
    decode = sum(r["decode_ms"] for r in rows)
    span = max(r["last_ms"] for r in rows)-min(r["ttft_ms"] for r in rows)
    prefill = sum(r["prefill_ms"] for r in rows)
    new = sum(r["length"]-r["hits"] for r in rows)
    base = dict(serial=t["serial"], phase=t["phase"], rep=t["rep"], case=str(t["case"]),
                batch=len(rows), arm=arm, plan=t.get("plan",""), variant=t.get("variant",""),
                begin=t["begin"], end=t["end"], bad_ranks=t.get("bad_ranks",0),
                bad_states=t.get("bad_states",0), state_diff=t.get("state_diff") or
                dict.fromkeys(t.get("local_diff", []), True),
                captured=t.get("captured",0))
    return dict(**base, rows=rows, ttft_ms=mean(r["ttft_ms"] for r in rows),
                prefill_ms=prefill, prefill_tps=new*1000/prefill if prefill else None,
                tpot_ms=decode/(n-len(rows)) if n>len(rows) else None,
                decode_tps=(n-len(rows))*1000/span if span and n>len(rows) else None,
                e2e_tps=n*1000/(t["end"]-t["begin"]), elapsed_ms=t["end"]-t["begin"],
                tokens=n, errors=sum(r["errors"] for r in rows))


def summarize(events, *, baseline=None):
    """Align each submission at t=0. Average corresponding slots, never timestamps across jobs."""
    groups, identities, seen = defaultdict(list), {}, set()
    trials, setup, replay = [], [], []
    declared = {}
    for e in events:
        name = e["event"]
        if name in ("timeline_setup", "pages_setup"):
            declared[e.get("kind", "*")] = e["repeats"]
        if name in ("prefix_install", "pages_end", "pages_setup", "timeline_setup",
                    "loaded", "ready", "graphs_ready", "vmm"):
            setup.append(e)
        if name == "page_replay":
            replay.append(e)
        if name != "timeline":
            continue
        t = _batch(e)
        if t["serial"] in seen:
            raise ValueError("duplicate batch id")
        seen.add(t["serial"])
        trials.append(t)
        if t["phase"] != "measure":
            continue
        if t["captured"]:
            raise ValueError("capture in a formal repetition")
        key = (t["case"], t["batch"])
        signature = [(r["length"],r["hits"],r["sequence"],r["tokens"],r["input_digest"],r["reference_digest"])
                     for r in t["rows"]]
        if identities.setdefault(key, signature) != signature:
            raise ValueError("input, cache, output length or reference drift within comparison")
        groups[key+(t["arm"],)].append(t)
    if not groups:
        raise ValueError("no formal samples")
    if events[-1]["event"] in ("pages_complete", "timeline_complete"):
        if events[-1]["trials"] != len(trials):
            raise ValueError("missing request records")
    results, slot_means = [], []
    for (case, b, arm), samples in groups.items():
        count = len(samples)
        expected = declared.get(arm,declared.get("*",count))
        if sorted(x["rep"] for x in samples) != list(range(1,expected+1)):
            raise ValueError(f"missing or duplicate repetition in {case} B{b} {arm}")
        if len({(t["plan"],t["variant"]) for t in samples}) != 1:
            raise ValueError("plan changed within a set of repetitions")
        slots = []
        for slot in range(b):
            rs = [t["rows"][slot] for t in samples]
            row = dict(case=case, batch=b, arm=arm, slot=slot, length=rs[0]["length"],
                       hits=rs[0]["hits"], samples=count, errors=sum(r["errors"] for r in rs),
                       **_mean(rs, ("wait_ms","prefill_ms","join_ms","ttft_ms","decode_ms","last_ms")))
            row.update(delivery_metrics(rs))
            slot_means.append(row)
            slots.append(row)
        rs = [r for t in samples for r in t["rows"]]
        stats = dict(case=case, batch=b, arm=arm, reps=count, slots=slots,
                     hit_rate=sum(r["hits"] for r in rs)/sum(r["length"] for r in rs),
                     min_hit=min(r["hits"]/r["length"] for r in rs),
                     tokens=sum(r["tokens"] for r in rs), errors=sum(t["errors"] for t in samples),
                     bad_batches=sum(bool(t["errors"] or t["bad_ranks"] or t["bad_states"]
                                          or t["state_diff"])
                                     for t in samples),
                     p95_ms=_p95([r["ttft_ms"] for r in rs]))
        for field in ("ttft_ms","tpot_ms","prefill_ms","prefill_tps","decode_tps","e2e_tps","elapsed_ms"):
            values = [x[field] for x in samples]
            stats[field] = mean(values) if None not in values else None
            stats["median_"+field] = median(values) if None not in values else None
        stats.update(delivery_metrics(rs))
        results.append(stats)
    base = baseline or results[0]["arm"]
    refs = {(r["case"],r["batch"]):r for r in results if r["arm"]==base}
    for r in results:
        ref = refs.get((r["case"],r["batch"]))
        if ref is None or r["reps"] != ref["reps"]:
            raise ValueError("comparable baseline missing or repetition counts differ")
        for k in ("ttft_ms","tpot_ms","e2e_tps"):
            r[k+"_gain"] = ((r[k]/ref[k]-1)*(1 if k=="e2e_tps" else -1)
                            if ref[k] and r[k] is not None else None)
    return dict(baseline=base, trials=trials, setup=setup, replay=replay, matrix=results,
                slots=slot_means, requests=sum(t["batch"] for t in trials))


def _md(value):
    return escape(str(value)).replace("|", "&#124;").replace("\n", " ").replace("\r", " ")


def _markdown(data):
    def fmt(v):
        return "—" if v is None else f"{v:.4f}"

    def coverage(run):
        counts = Counter()
        for t in run["trials"]:
            counts[t["phase"]] += t["batch"]
        return "、".join(f"{_md(k)} {v} 条" for k,v in counts.items())

    matrix = data["matrix"]
    baseline = data["baseline"]
    comparison = []
    for arm in dict.fromkeys(r["arm"] for r in matrix if r["arm"] != baseline):
        rows = [r for r in matrix if r["arm"] == arm]
        valid = [r for r in rows if not r["bad_batches"] and r["tpot_ms_gain"] is not None
                 and not any(x["bad_batches"] and x["arm"] == baseline and
                             (x["case"], x["batch"]) == (r["case"], r["batch"]) for x in matrix)]
        comparison.append(f"| {_md(arm)} | {len(rows)} | {len(valid)} | "
                          f"{sum(r['tpot_ms_gain']>0 for r in valid)} | "
                          f"{sum(r['ttft_ms_gain']>0 for r in valid if r['ttft_ms_gain'] is not None)} |")
    stats = []
    for r in matrix:
        stats.append(f"| {_md(r['case'])} | {r['batch']} | {_md(r['arm'])} | {r['reps']} | "
                     f"{r['min_hit']:.3%} | {fmt(r['ttft_ms'])} | {fmt(r['p95_ms'])} | "
                     f"{fmt(r['tpot_ms'])} | {'≈' if r['itl_estimated'] else ''}{fmt(r['itl_ms'])} | "
                     f"{fmt(r['itl_p50_ms'])} | {fmt(r['itl_p95_ms'])} | "
                     f"{fmt(r['itl_p99_ms'])} | {fmt(r['amortized_itl_p95_ms'])} | "
                     f"{fmt(r['acceptance'])} | {fmt(r['emitted_per_packet'])} | "
                     f"{fmt(r['decode_tps'])} | {fmt(r['e2e_tps'])} | "
                     f"{r['errors']}/{r['tokens']} | {r['bad_batches']} |")
    extra = data["extra"]
    setup = [e for e in data["setup"] if e["event"] == "loaded"]
    verified = all(r["input_digest"] and r["reference_digest"] and r["output_digest"]
                   for t in data["trials"] if t["phase"] == "measure" for r in t["rows"])
    mapping = {
        "title": _md(data["title"]), "baseline": _md(baseline),
        "groups": len(matrix), "coverage": coverage(data),
        "plans": "、".join(_md(x) for x in dict.fromkeys(
            t["plan"] for t in data["trials"] if t["phase"] == "measure" and t["plan"])) or "未记录",
        "stack": "、".join(_md(e.get("torch","?")) + " / " + _md(e.get("torch_npu","?"))
                           for e in setup) or "未记录",
        "comparison": "\n".join(comparison), "rows": "\n".join(stats),
        "replays": len(data["replay"]), "bad_replays": sum(bool(e["bad_ranks"]) for e in data["replay"]),
        "extra": coverage(extra) if extra else "未提供补充实验",
        "verify": "已核对输出摘要与错位标记的一致性" if verified else "摘要不全，仅展示事件上报的错位数",
        "failures": sum(t["bad_batches"] for t in matrix),
    }
    return files("hybridrsi").joinpath("templates","timeline.md.tpl").read_text(
        encoding="utf8").format_map(mapping)


def report(source, destination, *, title="推理性能与请求时间线", baseline=None, extra=None):
    destination = Path(destination)
    data = summarize(read_events(source), baseline=baseline)
    data["title"] = title
    data["extra"] = summarize(read_events(extra)) if extra else None
    destination.mkdir(parents=True, exist_ok=True)
    runs = [data] + ([data["extra"]] if extra else [])
    for run, prefix in zip(runs, ("", "extra-")):
        _export(destination/(prefix+"mean-timeline.csv"), run["slots"])
        _export(destination/(prefix+"matrix.csv"), [{k:v for k,v in r.items() if k!="slots"}
                                                       for r in run["matrix"]])
        _export(destination/(prefix+"requests.csv"), [
            dict(serial=t["serial"], phase=t["phase"], case=t["case"], batch=t["batch"],
                 arm=t["arm"], rep=t["rep"], begin=t["begin"], end=t["end"],
                 bad_ranks=t["bad_ranks"], bad_states=t["bad_states"], **r)
            for t in run["trials"] for r in t["rows"]])
        _export(destination/(prefix+"replays.csv"), run["replay"])
    template = files("hybridrsi").joinpath("templates","timeline.html.tpl").read_text(encoding="utf8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",",":"))
    (destination/"index.html").write_text(template.replace("__DATA__",payload.replace("<","\\u003c")),
                                         encoding="utf8")
    (destination/"report.md").write_text(_markdown(data), encoding="utf8")
    return dict(scenarios=len({(x["case"],x["batch"]) for x in data["matrix"]}),
                groups=len(data["matrix"]), requests=sum(x["requests"] for x in runs),
                failures=sum(x["bad_batches"] for x in data["matrix"]),
                output=str(destination/"index.html"))

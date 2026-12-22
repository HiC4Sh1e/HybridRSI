"""Evidence for hypotheses. Neither rank means nor overlapping counters are additive."""
import csv
import json
import math
from pathlib import Path


def _num(value, positive=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (positive and not value)):
        raise ValueError("expected nonnegative finite counters and positive denominators")
    return value


def _count(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected a nonnegative integer token count")
    return value


def counters(data):
    answer = {}
    if "prefill" in data:
        row = data["prefill"]
        length, matched, reused = (_count(row[x]) for x in ("length", "matched", "reused"))
        if not length or not reused <= matched <= length:
            raise ValueError("expected 0 <= reused <= matched <= length")
        answer["prefill"] = {
            "nominal_hit": matched/length, "effective_hit": reused/length,
            "miss_tokens": length-matched, "replay_tokens": matched-reused,
            "executed_tokens": length-reused,
            "verify": "固定请求长度和名义命中，分别记录页回收、前缀回放及排队时间。",
        }
    if "decode" in data:
        row = data["decode"]
        committed = _count(row["committed"])
        elapsed = _num(row["elapsed_ms"], positive=True)
        if committed == 0:
            raise ValueError("no committed decode tokens")
        decode = {"throughput_tps": 1000*committed/elapsed}
        # Only a single sequence permits deriving TPOT from total tokens.
        if _count(row["batch_size"]) == 1:
            decode["tpot_ms"] = elapsed/committed
        elif row["batch_size"] == 0:
            raise ValueError("batch_size must be positive")
        if "accepted" in row or "drafted" in row:
            accepted, drafted = _count(row["accepted"]), _count(row["drafted"])
            if not drafted or accepted > min(committed, drafted):
                raise ValueError("inconsistent acceptance counts")
            decode["draft_acceptance"] = accepted/drafted
        answer["decode"] = decode
    if "communication" in data:
        row = data["communication"]
        arrivals = [_num(v) for v in row["rank_arrivals_us"]]
        if len(arrivals) < 2:
            raise ValueError("at least two aligned rank timestamps required")
        last = max(arrivals)
        answer["communication"] = {
            "arrival_spread_us": last-min(arrivals),
            "last_ranks": [i for i,t in enumerate(arrivals) if t == last],
            "verify": "在同一时钟域对齐各卡，固定报文大小，对比屏障前的计算偏斜与集合通信净耗时。",
        }
    if "roofline" in data:
        row = data["roofline"]
        # Decimal TFLOP/s and GB/s. All traffic and operations must refer to
        # the same rank, time window and measured workload.
        bounds = {}
        for work, capacity, unit in [("flops","peak_tflops",1e6),
                                     ("hbm_bytes","hbm_GBps",1e3),
                                     ("link_bytes","link_GBps",1e3)]:
            if work in row or capacity in row:
                bounds[work] = _num(row[work]) / (_num(row[capacity], positive=True)*unit)
        if not bounds:
            raise ValueError("missing roofline inputs")
        answer["roofline"] = {
            "bounds_us": bounds, "ideal_lower_bound_us": max(bounds.values()),
            "verify": "用实际形状和精度校准峰值，再以设备侧事件核对访存、计算和传输是否重叠。",
        }
    if not answer:
        raise ValueError("profile requires prefill, decode, communication or roofline")
    return answer


_CHECKS = {
    "o_group0": "保持权重和归约顺序不变，对比双组串行与全宽投影，复测 o_with_reduce 和端到端 TPOT。",
    "index_poll": "对齐索引生产与消费事件，以固定索引回放估计依赖等待上界，并核对正常生成时的总时延。",
    "kv_materialize": "对照奇卡留存和按需重建，分别记录实际搬运字节、屏障到达时间和读取卡等待。",
}


def device_rows(rows, length=None):
    profiles = {}
    for row in rows:
        n = int(row["length"])
        if row["layer"] != "all" or (length is not None and length != n):
            continue
        key = (n, row["mode"], row["role"])
        stages = profiles.setdefault(key, {})
        stage = row["stage"]
        if stage in stages or int(row["observations"]) < 1 or n <= 0:
            raise ValueError("ambiguous or empty aggregate")
        stages[stage] = dict(mean_us=_num(float(row["mean_us"])),
                             p95_us=_num(float(row["p95_us"])),
                             observations=int(row["observations"]))
    if not profiles:
        raise ValueError("need layer=all device events at the requested length")
    result = []
    for (n, mode, role), stages in sorted(profiles.items()):
        total = _num(stages["total"]["mean_us"], positive=True)
        baseline = profiles.get((n, "tp8", "TP8"), {}).get("total")
        signals = []
        for stage, check in _CHECKS.items():
            if stage in stages:
                signals.append({"stage": stage, **stages[stage], "verify": check})
        result.append({
            "length": n, "mode": mode, "role": role,
            "total": stages["total"],
            "delta_mean_vs_tp8_us": total-baseline["mean_us"] if baseline else None,
            "o_with_reduce": stages.get("o_with_reduce"),
            "signals": sorted(signals, key=lambda x: -x["mean_us"]),
        })
    return {"profiles": result,
            "scope": "各角色的设备事件均值，窗口可能嵌套。跨角色不可加和，未推导关键路径或端到端收益。"}


def diagnose(path, length=None):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        if Path(path).suffix.casefold() == ".csv":
            return device_rows(csv.DictReader(f), length)
        if length is not None:
            raise ValueError("--length applies to aggregate CSV profiles")
        return counters(json.load(f))

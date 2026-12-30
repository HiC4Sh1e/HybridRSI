"""TPOT41 fixed-output multi-batch NPU runner. Import and normalization require no accelerator."""

from hashlib import sha256
import json
from math import ceil, isfinite
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys
from time import perf_counter

REVISION = "4a145135-batch-stock-vs-flow-wire-v19"
ARMS = {"stock": ("stock", "v11"), "tuned": ("flow_wire", "v19")}
LENGTHS = (6144, 16384, 65536, 131072, 262144, 524288)


def check(test, message):
    if not test:
        raise ValueError(message)


def identity(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def validate_cases(cases, limit):
    check(type(limit) is int and limit >= 1024 and cases, "expected at least 1K fixed output")
    seen = set()
    for case in cases:
        sizes = case["lengths"]
        check(len(sizes) in (2, 4, 8) and all(n in LENGTHS for n in sizes), "unsupported batch shape")
        check(max(sizes) + 1024 + 6 * (limit - 1) + 8 <= 1 << 20, "unsafe speculative reserve")
        check(case["prefix_hits"] == [n - 128 for n in sizes], "expected a 128-token suffix")
        label = "mixed" if len(set(sizes)) > 1 else "repeat"
        key = (label, max(sizes), len(sizes))
        check(key not in seen and case["case"] == label, "wrong or duplicate scenario")
        seen.add(key)


def summarize(r):
    """Account for the actual end of each lane. A finished lane still produces raw graph packets."""
    lens, hits, first = r["lengths"], r["hits"], r["first"]
    stamps, kept, limit = r["stamps"], r["kept"], r["limit"]
    b = len(lens)
    check(
        len(set(r["inputs"])) == b and all(r["output"]) and r["packet_digest"],
        "missing distinct prompts or evidence",
    )
    check(len(first) == len(kept) == len(hits) == len(r["inputs"]) == len(r["output"]) == b, "missing lane")
    check(hits == [n - 128 for n in lens] and not r["bad_ranks"] and r["eos"] == [0] * b, "failed delivery")
    check(
        len(stamps) == r["rounds"]
        and stamps
        and r["begin"] < min(first)
        and max(first) <= stamps[0]
        and stamps[-1] <= r["end"]
        and all(a <= b for a, b in zip(stamps, stamps[1:])),
        "bad delivery clock",
    )
    payload, intervals, active_times, spans, rounds, lane_stats = [], [], [], [], [], []
    for j, row in enumerate(kept):
        check(
            len(row) == len(stamps) and all(type(k) is int and 1 <= k <= 6 for k in row),
            "bad raw kept count",
        )
        payload.append([k - 1 for k in row])
        left, prior = limit - 1, first[j]
        for step, k in enumerate(row, 1):
            count = min(k, left)
            stamp = stamps[step - 1]
            intervals.append(stamp - prior)
            intervals.extend([0.0] * (count - 1))
            prior = stamp
            left -= count
            if not left:
                break
        check(left == 0 and prior > first[j], "incomplete generation")
        span = prior - first[j]
        spans.append(span)
        rounds.append(step)
        active_times.append(prior)
        lane_stats.append(
            dict(
                slot=j,
                rounds=step,
                end_ms=prior,
                tail_ms=stamps[-1] - prior,
                ttft_ms=first[j] - r["begin"],
                tpot_ms=span / (limit - 1),
                itl_ms=span / step,
                acceptance=sum(payload[j][:step]) / (5 * step),
                last_delivery=count,
            )
        )
    check(max(rounds) == len(stamps), "extra packet after all outputs")
    tokens = b * (limit - 1)
    check(len(intervals) == tokens and all(isfinite(v) and v >= 0 for v in intervals), "invalid intervals")
    intervals.sort()
    return dict(
        case=r["case"],
        length=max(lens),
        batch_size=b,
        input_lengths=lens,
        input_digest=identity(r["inputs"]),
        output_digest=identity(r["output"]),
        packet_digest=r["packet_digest"],
        prefix_hits=hits,
        prefix_hit_rate=sum(hits) / sum(lens),
        output_tokens=limit,
        checked_tokens=b * limit,
        tokens=tokens,
        timing_scope="post_first_delivery",
        accepted_steps=payload,
        tpot_ms=sum(spans) / tokens,
        itl_ms=sum(spans) / sum(rounds),
        ttft_ms=mean(first) - r["begin"],
        p95_ms=intervals[ceil(0.95 * tokens) - 1],
        decode_tps=1000 * tokens / (max(active_times) - min(first)),
        e2e_tps=1000 * b * limit / (r["end"] - r["begin"]),
        last_delivery_tps=1000 * b * limit / (stamps[-1] - r["begin"]),
        acceptance=sum(sum(p[:n]) for p, n in zip(payload, rounds)) / (5 * sum(rounds)),
        lanes=lane_stats,
        passed=True,
        accuracy=1,
    )


def normalize(records, cases, limit, arm):
    validate_cases(cases, limit)
    head = records[0]
    check(
        head["event"] == "ready"
        and head["ranks"] == 8
        and head["arm"] == arm
        and head["limit"] == limit
        and (head["kernel"], head["index"]) == ARMS[arm]
        and records[-1]["event"] == "complete"
        and records[-1]["count"] == len(cases),
        "invalid or incomplete TP8 run",
    )
    requests = [r for r in records if r["event"] == "request"]
    check(len(requests) == 2 * len(cases), "need warmup and measured requests for every shape")
    results = []
    for i, c in enumerate(cases):
        warm, measured = requests[2 * i : 2 * i + 2]
        for phase, row in zip(("warmup", "measure"), (warm, measured)):
            check(
                row["phase"] == phase
                and row["lengths"] == c["lengths"]
                and row["case"] == c["case"]
                and row["limit"] == limit
                and row["hits"] == c["prefix_hits"]
                and row["arm"] == arm
                and row["checked"] == [limit] * len(row["lengths"])
                and row["reference_ok"] is True,
                "unexpected measurement or reference",
            )
            check(
                [e[1] for e in row["prefill"] if e[0] == "ready"]
                == list(reversed(range(len(c["lengths"]))))
                and all(
                    sum(e[2] for e in row["prefill"] if e[0] == "chunk" and e[1] == j) == 128
                    for j in range(len(c["lengths"]))
                ),
                "incorrect serial prefill",
            )
        summarize(warm)
        for key in ("inputs", "output", "kept", "packet_digest", "plan"):
            check(warm[key] == measured[key], "warmup drift in " + key)
        results.append(summarize(measured))
    return dict(
        model="DeepSeek-V4.1-Flash-1017",
        device="Ascend950DT",
        topology="TP8",
        dtype="bf16",
        revision=REVISION,
        output_tokens=limit,
        arm=arm,
        graph=True,
        graph_replays=sum(len(c["accepted_steps"][0]) for c in results),
        warmup=1,
        reps=1,
        passed=True,
        accuracy=1,
        results=results,
    )


def run_rank(arm, cases, limit, trace, model, cache):
    import torch
    import torch.distributed as dist
    import numpy as np
    from megamla import make_pattern
    from hybridinfer import create
    from hybridinfer.backends.tpot41.ascend950.ds41 import BASE, digest, sync
    from hybridinfer.backends.tpot41.ascend950.ds41_runtime import controls, index_modes
    from hybridinfer.experiments.benchmark_lengths import repeat_reference
    from hybridinfer.experiments.ds41_multi_bench import prompts_for, _agree
    from hybridinfer.experiments.ds41_page_bench import packet_identity

    start = perf_counter()

    def now():
        return round(1000 * (perf_counter() - start), 5)

    def emit(event, **items):
        if dist.get_rank() == 0:
            with trace.open("a", encoding="utf8") as f:
                f.write(json.dumps(dict(event=event, arm=arm, **items), allow_nan=False) + "\n")
            print(
                event, arm, items.get("case"), items.get("phase"), items.get("lengths"), now(), flush=True
            )

    kernel, index = ARMS[arm]
    sizes = sorted({len(c["lengths"]) for c in cases})
    worker = create(
        dict(
            model="ds41",
            backend="tpot41",
            hardware="ascend950",
            mode="batch",
            model_dir=model,
            optimized=True,
            kv_mode="pool",
            max_slots=8,
            batch_sizes=(1, *sizes),
            prefix_hit_rate=0.95,
            page_mib=16,
            prefill_graph=True,
            prefill_chunk=128,
            variants=("v11", "v14"),
            batch_kernel=kernel,
            batch_long_index=index,
            batch_index_min_tokens=65536,
        )
    )
    try:
        e = worker.engine
        gold = repeat_reference(limit)
        # Use the release graph for each exact vector of lane modes. Never fall back to V11 for a mix.
        plans = []
        for c in cases:
            modes = index_modes(c["lengths"], index, 65536)
            plans.append("both_" + modes[0] if len(set(modes)) == 1 else worker.capture_index_plan(modes))
        worker.unpin()
        ids = {
            n: prompts_for(e, make_pattern(e, n), max(sizes))
            for n in {n for c in cases for n in c["lengths"]}
        }
        sync()
        emit(
            "ready",
            ranks=dist.get_world_size(),
            kernel=kernel,
            index=index,
            limit=limit,
            kv=worker.kv_stats(),
            startup_ms=now(),
            free_bytes=torch.npu.mem_get_info()[0],
        )
        for c, plan in zip(cases, plans, strict=True):
            lens = c["lengths"]
            prompts = [ids[n][i] for i, n in enumerate(lens)]
            inputs = list(map(digest, prompts))
            before = now()
            handles = worker.load_prefixes(
                [(cache / str(n - 128), p[:-128]) for n, p in zip(lens, prompts)]
            )
            sync()
            emit("install", case=c["case"], lengths=lens, inputs=inputs, begin=before, end=now())
            request = dict(
                prefix_ids=handles, suffix_ids=[p[-128:] for p in prompts], max_new_tokens=limit, plan=plan
            )
            for phase in ("warmup", "measure"):
                for slot, n in zip(e.journal.paged.pool.slots, lens):
                    slot.trim(BASE + n)
                first, stamps, packets, prefill = [], [], [], []

                def observe(tag, j, data):
                    if tag == "first":
                        first.append(now())
                    elif tag == "packet":
                        stamps.append(now())
                        packets.append(data)
                    else:
                        prefill.append((tag, j, data, now()))

                sync()
                begin = now()
                result = worker.infer(request, observer=observe, ignore_eos=True)
                end = now()
                out = result["token_ids"]
                pk = np.stack(packets)
                packet_hash, _ = packet_identity(pk)
                output = list(map(digest, out))
                counts = list(map(len, out))
                kept = controls(pk)[..., 1].T.tolist()
                # Include all six prediction fields, even unused ones, in TP consensus.
                local = bytes.fromhex(identity([inputs, output, packet_hash]))
                wire = torch.tensor(list(local), device=e.device, dtype=torch.int32)
                dist.broadcast(wire, src=0)
                ok = (
                    result["cache_hits"] == c["prefix_hits"]
                    and counts == [limit] * len(lens)
                    and out[0] == gold
                    and result["rounds"] == len(stamps)
                    and bytes(wire.tolist()) == local
                )
                bad = _agree(e, not ok)
                emit(
                    "request",
                    phase=phase,
                    case=c["case"],
                    lengths=lens,
                    limit=limit,
                    plan=plan,
                    begin=begin,
                    end=end,
                    first=first,
                    stamps=stamps,
                    rounds=len(stamps),
                    prefill=prefill,
                    kept=kept,
                    inputs=inputs,
                    hits=result["cache_hits"],
                    output=output,
                    packet_digest=packet_hash,
                    checked=counts,
                    reference_ok=out[0] == gold,
                    eos=[row.count(e.eos_id) for row in out],
                    bad_ranks=bad,
                    kv=worker.kv_stats(),
                )
                check(not bad, "rank mismatch, output mismatch or bad cache")
        sync()
        emit("complete", count=len(cases), end=now())
    finally:
        worker.close()


def main():
    arm, dest = sys.argv[1:]
    check(arm in ARMS and os.environ.get("HYBRIDRSI_TRIAL"), "use screened optimize")
    cases = json.loads(os.environ["HYBRIDRSI_CASES"])
    limit = int(os.environ["HYBRIDRSI_OUTPUT_TOKENS"])
    validate_cases(cases, limit)
    engine = Path(os.environ["HYBRIDINFER_ROOT"]).resolve(strict=True)
    native = Path(os.environ["TPOT41_BATCH_ROOT"]).resolve(strict=True)
    cache = Path(os.environ["DS41_CACHE"]).resolve(strict=True)
    model = Path(os.environ["DS41_MODEL_DIR"]).resolve(strict=True)
    os.environ["TPOT41_ROOT"] = str(native)
    target = Path(dest).resolve()
    trace = target.with_suffix(".jsonl")
    os.environ["RESULTS"] = str(target.parent)
    sys.path[:0] = [
        str(engine),
        str(native),
        str(native / "bench"),
        str(Path(__file__).resolve().parents[1]),
    ]
    if "LOCAL_RANK" in os.environ:
        import torch
        import torch_npu  # noqa: F401
        import torch.distributed as dist

        torch.npu.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("hccl")
        try:
            with torch.inference_mode():
                run_rank(arm, cases, limit, trace, model, cache)
        finally:
            dist.destroy_process_group()
        return
    from hybridrsi.tp8 import build_id
    from start import _discover_runtime_env

    check(not target.exists() and not trace.exists(), "fresh outputs required")
    fingerprint = build_id(native)
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc-per-node=8",
        str(Path(__file__).resolve()),
        arm,
        str(target),
    ]
    subprocess.run(cmd, env=_discover_runtime_env(), check=True)
    check(build_id(native) == fingerprint, "TPOT41 source or binaries changed")
    report = normalize(
        list(map(json.loads, trace.read_text(encoding="utf8").splitlines())), cases, limit, arm
    )
    report.update(
        kind="npu_measurement",
        trial_id=os.environ["HYBRIDRSI_TRIAL"],
        build_id=fingerprint,
        trace_sha256=sha256(trace.read_bytes()).hexdigest(),
    )
    target.write_text(json.dumps(report, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()

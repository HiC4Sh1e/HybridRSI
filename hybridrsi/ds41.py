"""Run one resident TP8 comparison. Inspect JSONL without importing torch."""
import importlib.util
import json
import math
import os
from pathlib import Path
from statistics import mean
import subprocess
import sys


def add_arguments(p):
    p.add_argument("--engine", type=Path, default=Path(__file__).resolve().parents[2] / "HybridInfer")
    p.add_argument("--model-dir", type=Path)
    p.add_argument("--tpot41", type=Path)
    p.add_argument("--output", type=Path, required=True, help="new rank-zero JSONL or --verify input")
    p.add_argument("--lengths", nargs="+", type=int, default=[6144],
                   choices=(6144, 16384, 65536, 131072, 262144, 524288))
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--kv-gib", type=int, default=8)
    p.add_argument("--graph", action="store_true", help="include output-head NPUGraph modes")
    p.add_argument("--speculative", action="store_true", help="include DSpark modes")
    p.add_argument("--check-rollback", action="store_true", help="force rejections outside timing")
    p.add_argument("--trust-remote-code", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="print argv without probing devices")
    group.add_argument("--verify", action="store_true", help="check an existing run without launching")


def command(a):
    if min(a.kv_gib, a.repeats) < 1 or len(a.lengths) != len(set(a.lengths)):
        raise ValueError("use positive KV budget and repeats, unique lengths")
    if a.check_rollback and not a.speculative:
        raise ValueError("--check-rollback requires --speculative")
    modes = ["greedy", "dspark"] if a.speculative else ["greedy"]
    if a.graph:
        modes += [m + "_graph" for m in modes]
    if a.verify:
        return [], modes
    if not a.model_dir or not a.tpot41:
        raise ValueError("provide --model-dir and --tpot41")
    argv = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=8",
            str(a.engine.resolve() / "benchmarks/ds41_compare.py"), "direct", str(a.model_dir.resolve()),
            "--tpot41", str(a.tpot41.resolve()), "--output", str(a.output.resolve()),
            "--kv-gib", str(a.kv_gib), "--repeats", str(a.repeats), "--lengths", *map(str, a.lengths)]
    for enabled, flag in ((a.graph, "--graphs"), (a.speculative, "--dspark"),
                          (a.check_rollback, "--check-rollback"), (a.trust_remote_code, "--trust-remote-code")):
        if enabled:
            argv.append(flag)
    return argv, modes


def _check_request(row, previous):
    packets = row["packets"]
    counts = [n for _, n in packets]
    times = [t for t, _ in packets]
    if (not counts or counts[0] != 1 or sum(counts) != 64
            or any(type(n) is not int or not 1 <= n <= 6 for n in counts)
            or any(not math.isfinite(t) or t < 0 for t in times) or times != sorted(times)
            or not math.isclose((times[-1]-times[0])/63, row["tpot_ms"], abs_tol=1e-6)
            or row["tpot_ms"] <= 0):
        raise ValueError("invalid delivery trace")
    spec = row["speculative_decoding"]
    if row["mode"].startswith("dspark"):
        if not spec or len(spec["rounds"]) != len(counts)-1:
            raise ValueError("missing DSpark rounds")
        cursor = row["length"] + 1024
        kept = committed = corrections = 0
        for (start, accept, sent), packet in zip(spec["rounds"], counts[1:]):
            if (any(type(i) is not int for i in (start, accept, sent))
                    or start != cursor or not 0 <= accept <= 5
                    or sent != packet or sent != min(accept+1, 63-kept)):
                raise ValueError("invalid verification or KV frontier")
            kept += sent
            cursor += sent
            committed += min(accept, sent)
            corrections += int(accept < 5)
        if (spec["draft_tokens"] != 5*len(spec["rounds"])
                or spec["accepted_tokens"] != sum(r[1] for r in spec["rounds"])
                or spec["committed_drafts"] != committed or spec["corrections"] != corrections):
            raise ValueError("inconsistent DSpark counters")
    elif spec is not None or len(counts) != 64:
        raise ValueError("unexpected speculative delivery")
    delta = row["graph_delta"]
    if row["mode"].endswith("_graph"):
        if (not isinstance(delta, dict) or "target" not in delta or set(delta)-{"target", "draft"}
                or any(type(d.get(k)) is not int or d[k] < 0 for d in delta.values()
                       for k in ("captures", "replays", "eager"))
                or delta["target"]["replays"] != len(counts)
                or delta.get("draft", {}).get("replays", 0) != (len(counts)-1 if spec else 0)
                or any(d["eager"] or d["captures"] > d["replays"] for d in delta.values())):
            raise ValueError("missing graph replay or eager fallback")
        totals = row.get("graph")
        if not isinstance(totals, dict) or set(totals) != set(delta):
            raise ValueError("missing cumulative graph evidence")
        for name, changes in delta.items():
            total = totals[name]
            for key in ("captures", "replays", "eager"):
                value = total.get(key)
                if (type(value) is not int or value < changes[key]
                        or (previous and value != previous["graph"][name][key] + changes[key])):
                    raise ValueError("inconsistent cumulative graph counters")
            if total["eager"] or (changes["replays"] and not total["captures"]):
                raise ValueError("invalid graph capture history")
    elif delta != {} or row.get("graph"):
        raise ValueError("unexpected graph execution")


def summarize(path, lengths, modes, repeats, rollback=False):
    """Check all ranks' vote and the per-request trace, including the warmup."""
    buckets = {(n, m): [] for n in lengths for m in modes}
    installed, outputs, controlled = set(), {}, set()
    loaded = complete = False
    with path.open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            event = row["event"]
            if row["backend"] != "direct" or complete or (not loaded and event != "loaded"):
                raise ValueError("unexpected run boundary or backend")
            if event == "loaded" and not loaded:
                loaded = True
                continue
            if event == "completed":
                complete = True
                continue
            n = row["length"]
            if event == "prefix" and n in lengths and n not in installed and row["full_input"]:
                installed.add(n)
                continue
            if event == "controlled_rejections" and n in outputs and n not in controlled:
                cursor = n+1024
                expected = []
                for keep in list(range(6))*3:
                    expected.append([cursor, keep, keep+1])
                    cursor += keep+1
                if row["rounds"] != expected or row["output_digest"] != outputs[n]:
                    raise ValueError("rejection test mismatch")
                controlled.add(n)
                continue
            if event != "request" or n not in installed or (n, row["mode"]) not in buckets:
                raise ValueError("unexpected case or missing prefix")
            rows = buckets[n, row["mode"]]
            if (row["ok"] is not True or row["hits"] != n-128 or row["rep"] != len(rows)
                    or row["phase"] != ("measure" if rows else "warmup")
                    or not row["output_digest"] or outputs.setdefault(n, row["output_digest"]) != row["output_digest"]):
                raise ValueError("incorrect output, prefix hits or repeat order")
            _check_request(row, rows[-1] if rows else None)
            rows.append(row)
    if (not complete or any(len(rows) != repeats+1 for rows in buckets.values())
            or (rollback and controlled != installed)):
        raise ValueError("incomplete comparison")
    result = []
    for (n, mode), rows in buckets.items():
        timed = rows[1:]
        spec = [r["speculative_decoding"] for r in timed if r["speculative_decoding"]]
        drafts = sum(s["draft_tokens"] for s in spec)
        accepted = sum(s["accepted_tokens"] for s in spec)
        result.append(dict(length=n, mode=mode, repeats=repeats, tpot_ms=mean(r["tpot_ms"] for r in timed),
                           output_digest=outputs[n], draft_tokens=drafts, accepted_tokens=accepted,
                           acceptance=accepted/drafts if drafts else None,
                           committed_drafts=sum(s["committed_drafts"] for s in spec),
                           graph_replays=sum(d["replays"] for r in timed for d in r["graph_delta"].values())))
    return result


def run(a):
    argv, modes = command(a)
    if a.dry_run:
        return dict(scope="plan", argv=argv, modes=modes, cwd=str(a.engine.resolve()))
    if not a.verify:
        if importlib.util.find_spec("torch_npu") is None:
            raise RuntimeError("Ascend TP8 requires torch_npu and eight allocated devices")
        import torch
        import torch_npu  # noqa: F401
        if not torch.npu.is_available() or torch.npu.device_count() < 8:
            raise RuntimeError("DS41 needs eight reserved visible NPUs")
        root = a.engine.resolve()
        if not (root/"benchmarks/ds41_compare.py").is_file():
            raise ValueError("expected a HybridInfer checkout")
        a.output.parent.mkdir(exist_ok=True, parents=True)
        a.output.touch(exist_ok=False)
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(root), env.get("PYTHONPATH"))))
        subprocess.run(argv, cwd=root, env=env, stdout=sys.stderr, check=True)
    return dict(scope="offline" if a.verify else "TP8", log=str(a.output.resolve()),
                results=summarize(a.output, a.lengths, modes, a.repeats, a.check_rollback))

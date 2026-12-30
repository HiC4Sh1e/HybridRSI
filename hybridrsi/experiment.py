"""Paired cold-start experiments with independent correctness and tail gates."""
from __future__ import annotations

from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import shutil
from statistics import median
import subprocess
import sys
import time
from uuid import uuid4


def _digest(value):
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + "." + uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2),
                   encoding="utf-8")
    tmp.replace(path)


def _number(row, key, *, positive=True):
    value = row[key]
    if type(value) not in (float, int) or not math.isfinite(value) or (positive and value <= 0):
        raise ValueError(f"invalid metric {key}")
    return value


def load_metrics(value):
    """Reject absent or duplicate cases. Do not infer quality from throughput."""
    if not value.get("model") or not value.get("device"):
        raise ValueError("missing model or device")
    if value["passed"] is not True or _number(value, "accuracy") != 1:
        raise ValueError("run failed quality check")
    result = {}
    for row in value["results"]:
        if row["passed"] is not True or _number(row, "accuracy") != 1:
            raise ValueError("case failed quality check")
        key = (row["case"], row["length"], row["batch_size"])
        if key in result:
            raise ValueError(f"duplicate case {key}")
        if not isinstance(key[0], str) or not key[0]:
            raise ValueError("missing workload name")
        for k in ("length", "batch_size", "tokens"):
            if type(row[k]) is not int or row[k] < 1:
                raise ValueError(f"invalid count {k}")
        for k in ("tpot_ms", "p95_ms"):
            _number(row, k)
        if not 0 <= _number(row, "prefix_hit_rate", positive=False) <= 1:
            raise ValueError("invalid prefix_hit_rate")
        if not isinstance(row["output_digest"], str) or not row["output_digest"]:
            raise ValueError("missing committed output digest")
        result[key] = row
    if not result:
        raise ValueError("no measurements")
    return result


def _identity(report, rows):
    # Input fingerprint, precision and topology may be supplied by the runner.
    fields = ("model", "device", "dtype", "topology", "seed", "torch_version",
              "output_tokens", "decode_tokens", "decode_block", "warmup", "reps")
    ranks = ("tokens", "output_digest", "prefix_hit_rate", "input_digest", "timing_scope",
             "input_lengths", "prefix_hits", "checked_tokens", "output_tokens")
    if any("packet_digest" in row for row in rows.values()):
        ranks += ("packet_digest",)
    return _digest([[report.get(k) for k in fields],
                    [[key, [r.get(k) for k in ranks]] for key, r in sorted(rows.items())]])


def _interval(base, trial):
    rng = random.Random(41)
    n = len(base)
    changes = []
    for _ in range(2000):
        ix = rng.choices(range(n), k=n)
        changes.append(1 - sum(trial[i] for i in ix) / sum(base[i] for i in ix))
    changes.sort()
    return [changes[50], changes[1949]]


def evaluate(pairs, gates):
    """Each record is (baseline_report, candidate_report). Lower TPOT wins."""
    if len(pairs) < 3:
        raise ValueError("at least three independent pairs are required")
    metrics = []
    reference = None
    for pair in pairs:
        ab = []
        for report in pair:
            rows = load_metrics(report)
            current = _identity(report, rows)
            reference = reference or current
            if current != reference:
                raise ValueError("model, device, outputs, tokens, cache hit or workload changed")
            ab.append(rows)
        metrics.append(ab)
    if gates.get("required"):
        required = {tuple(v) for v in gates["required"]}
        if set(metrics[0][0]) != required:
            raise ValueError("workload differs from required case matrix")
    gain = float(gates.get("min_gain", 0))
    tail = float(gates.get("max_p95_growth", .05))
    floor = float(gates.get("min_prefix_hit", 0))
    cap = float(gates.get("max_p95_ms", math.inf))
    tpot_slo = float(gates.get("max_tpot_ms", math.inf))
    if not (0 <= gain <= 1 and 0 <= floor <= 1 and math.isfinite(tail) and tail >= 0
            and cap > 0 and tpot_slo > 0):
        raise ValueError("invalid gates")
    cases = []
    for key in sorted(metrics[0][0]):
        base = [a[key]["tpot_ms"] for a, b in metrics]
        trial = [b[key]["tpot_ms"] for a, b in metrics]
        tail_a = median(a[key]["p95_ms"] for a, b in metrics)
        tails = [b[key]["p95_ms"] for a, b in metrics]
        change = 1 - sum(trial)/sum(base)
        interval = _interval(base, trial)
        tests = {"min_gain": interval[0] > gain,
                 "max_p95_growth": median(tails) <= tail_a * (1 + tail),
                 "max_p95_ms": max(tails) <= cap,
                 "max_tpot_ms": max(trial) <= tpot_slo,
                 "min_prefix_hit": metrics[0][0][key]["prefix_hit_rate"] >= floor}
        cases.append({"case": list(key), "gain": change, "paired_ci95": interval,
                      "baseline_ms": sum(base)/len(base), "candidate_ms": sum(trial)/len(trial),
                      "p95_growth": median(tails)/tail_a - 1,
                      "rejections": [k for k, ok in tests.items() if not ok],
                      "passed": all(tests.values())})
    return {"accepted": all(c["passed"] for c in cases), "cases": cases,
            "identity": reference, "worst_case_gain": min(c["gain"] for c in cases)}


def evaluate_replays(pairs, gates):
    """Screen alternating A/B replays of an already loaded model.

    A repeat is the experimental unit. Its interval estimates variation in
    the current process only. Never promote a candidate or mutate the cold
    start experiment history using this measurement.
    """
    pairs = list(pairs)
    for i, pair in enumerate(pairs):
        if len(pair) != 2:
            raise ValueError("expected two reports per resident trial")
        for j, report in enumerate(pair):
            if report.get("rep") != i or report.get("order") != (i+j) % 2:
                raise ValueError("expected consecutive alternating replay pairs")
            for row in report["results"]:
                if (not row.get("input_digest") or not row.get("timing_scope")
                        or row.get("checked_tokens", 0) < row["tokens"]):
                    raise ValueError("missing replay evidence")
    result = evaluate(pairs, gates)
    result["screen_passed"] = result.pop("accepted")
    return dict(result, scope="resident", pairs=len(pairs))


def _run(task, base, output, timeout):
    if not isinstance(task["cmd"], list) or not task["cmd"]:
        raise ValueError("cmd must be an argv list")
    cwd = (base / task.get("cwd", ".")).resolve(strict=True)
    argv = [part.replace("{python}", sys.executable).replace("{output}", str(output))
            for part in task["cmd"]]
    env = {**os.environ, **task.get("env", {})}
    if "hybridinfer.bench" in argv and ("--device" not in argv or argv[argv.index("--device")+1]=="cpu"):
        env.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD","0")
    with output.with_suffix(".log").open("wb") as log:
        proc = subprocess.run(argv, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                              env=env, timeout=timeout, check=False)
    if proc.returncode:
        raise RuntimeError(f"{task['name']} returned {proc.returncode}, see {output.stem}.log")
    return json.loads(output.read_text(encoding="utf-8-sig"))


def _source(task, base):
    cwd = (base / task.get("cwd", ".")).resolve(strict=True)
    # Include uncommitted Python/native code. Explicit source globs support
    # engines with external artifacts, build manifests or custom layouts.
    globs = task.get("sources", ["*.py", "**/*.py", "**/*.asc", "**/*.cpp", "**/*.h"])
    files = {p for g in globs for p in cwd.glob(g)
             if p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(cwd)
             and not any(x.startswith(".") for x in p.relative_to(cwd).parts)}
    def fingerprint(p):
        data = p.read_bytes()
        # A screened experiment may move between Windows and Linux checkouts.
        if "simulation" in task and p.suffix in (".py", ".h", ".asc", ".cpp", ".json", ".toml"):
            data = data.replace(b"\r\n", b"\n")
        return sha256(data).hexdigest()
    return _digest({p.relative_to(cwd).as_posix():fingerprint(p) for p in files})


def _incumbent(path, plan, scenario, resume):
    """Select only from this trusted plan. Never run argv recovered from old evidence."""
    fallback = plan["baseline"]
    if not resume or not (scenario/"latest.json").is_file():
        return fallback, None
    recent = json.loads((scenario/"latest.json").read_text(encoding="utf8"))
    if recent.get("gates") == plan.get("gates", {}):
        for task in [fallback, *plan["candidates"]]:
            if (task["name"] == recent["recommendation"]
                    and _digest(task) == recent.get("task_digest")
                    and _source(task, path.parent) == recent.get("source_digest")):
                return task, recent["folder"]
    return fallback, None


def optimize(path, out=None, resume=False, *, engine=None, screen=None, device_ready=False,
             include_uncertain=False):
    """Run trusted local commands, archive failures, and publish a recommendation."""
    path = Path(path).resolve()
    plan = json.loads(path.read_text(encoding="utf-8-sig"))
    root = Path(out).resolve() if out else path.parent / ".hybridrsi"
    spec = plan["scenario"]
    screened = "offline" in plan
    if screened:
        from .offline import handoff, load_screen, shapes
        from .feedback import calibrate, validate, same_acceptance, fingerprint
        if not (screen and engine and device_ready) or resume:
            raise ValueError("screened plan requires --screen, --engine and --device-ready without --resume")
        engine,screen = Path(engine).resolve(strict=True), Path(screen).resolve(strict=True)
        chosen, expected = handoff(path,engine,screen,plan,include_uncertain)
        if out is None:
            root = screen.parents[3]
        measurements = {}
        builds = {}
    elif engine or screen or device_ready or include_uncertain:
        raise ValueError("screen controls require an offline plan")
    if not isinstance(spec, dict) or not spec or not plan["candidates"]:
        raise ValueError("scenario and candidates required")
    attempts = plan.get("pairs", 4)
    if type(attempts) is not int or attempts < 3:
        raise ValueError("pairs must be >= 3")
    timeout = float(plan.get("timeout_s", 300))
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("invalid timeout_s")
    names = [t["name"] for t in [plan["baseline"], *plan["candidates"]]]
    if len(names) != len(set(names)):
        raise ValueError("use unique task names")
    scenario = root / _digest(spec)[:20]
    folder = scenario / (time.strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:8])
    folder.mkdir(parents=True)
    shutil.copyfile(path, folder / "plan.json")
    decisions = []
    baseline, resumed_from = _incumbent(path, plan, scenario, resume)
    candidates = chosen if screened else [t for t in plan["candidates"] if t is not baseline]
    cycles = plan.get("cycles",1)
    aa = plan.get("aa_pairs",0)
    if type(cycles)!=int or cycles<1 or type(aa)!=int or (aa!=0 and aa<3):
        raise ValueError("invalid cycles or aa_pairs")
    def key(t):
        return _digest([t["cmd"],t.get("env",{}),t.get("cwd","."),_source(t,path.parent)])
    seen = set()
    if resumed_from:
        last = json.loads((scenario/"latest.json").read_text(encoding="utf8"))
        if last.get("protocol")==[cycles,aa,attempts]:
            seen.update(last.get("seen",[]))
    seen.add(key(baseline))
    candidates = [t for t in candidates if key(t) not in seen]
    started = time.monotonic()
    anchor = None
    for idx, candidate in enumerate(candidates):
        receipt = {"name": candidate["name"], "hypothesis": candidate.get("hypothesis"),
                   "accepted": False, "folder": folder.name, "index": idx}
        try:
            versions = [_source(t, path.parent) for t in (baseline, candidate)]
            receipt["source_digests"] = versions
            if key(candidate) in seen:
                raise ValueError("duplicate candidate")
            if "hybridinfer.bench" in candidate["cmd"]:
                def strip_chunk(t):
                    a=t["cmd"].copy()
                    if "--prefill-chunk" in a:
                        i=a.index("--prefill-chunk")
                        del a[i:i+2]
                    return a
                if strip_chunk(candidate)==strip_chunk(baseline) and candidate["cmd"]!=baseline["cmd"]:
                    raise ValueError("prefill-only change requires a TTFT benchmark, not decode TPOT")
            pairs = []
            for repeat in range(aa+cycles*attempts):
                pair = {}
                observed = {}
                for k in (range(2) if repeat % 2 == 0 else (1, 0)):
                    task = baseline if repeat < aa else (baseline, candidate)[k]
                    target = folder / f"trial-{idx}-{repeat}-{k}.json"
                    if screened:
                        trial_env = dict(task.get("env",{}), HYBRIDINFER_ROOT=str(engine),
                                         HYBRIDRSI_TRIAL=folder.name+"/"+target.stem,
                                         HYBRIDRSI_CASES=json.dumps(shapes(plan)),
                                         HYBRIDRSI_OUTPUT_TOKENS=str(spec["output_tokens"]))
                        task = dict(task,env=trial_env)
                    pair[k] = _run(task, path.parent, target, timeout)
                    if screened:
                        observed[k] = validate(plan,task["name"],pair[k],target)
                        build = pair[k]["build_id"]
                        if builds.setdefault(task["name"],build)!=build:
                            raise ValueError("native build changed during experiment")
                        if (task["name"] in expected and
                                fingerprint(build,observed[k])!=expected[task["name"]]):
                            raise ValueError("build or token digests changed; update scenario.revision")
                        measurements[target.name] = _digest(pair[k])
                    identity = _identity(pair[k], load_metrics(pair[k]))
                    if spec.get("device", pair[k]["device"]) != pair[k]["device"]:
                        raise ValueError("benchmark device does not match the scenario")
                    if task.get("require_graph") and (pair[k].get("graph") is not True or
                                                       _number(pair[k], "graph_replays") < 1):
                        raise ValueError("expected graph replays were not observed")
                    if anchor and identity != anchor:
                        raise ValueError("benchmark changed across trials")
                    anchor = identity
                if screened:
                    same_acceptance(observed[0],observed[1])
                pairs.append((pair[0], pair[1]))
            if screened:
                load_screen(path,engine,screen,json.loads(path.read_text(encoding="utf-8-sig")))
            if versions != [_source(t, path.parent) for t in (baseline, candidate)]:
                raise ValueError("source changed during experiment")
            gates = dict(plan.get("gates",{}))
            if aa:
                noise = evaluate(pairs[:aa],gates)
                bound=max(abs(x) for c in noise["cases"] for x in c["paired_ci95"])
                receipt.update(aa_cases=noise["cases"],noise_floor=bound)
                gates["min_gain"]=max(gates.get("min_gain",0),min(1,bound))
            measured=pairs[aa:]
            checks=[evaluate(measured[i:i+attempts],gates) for i in range(0,len(measured),attempts)]
            receipt.update(evaluate(measured,gates))
            receipt.update(cycles=checks,effective_gates=gates)
            receipt["accepted"] &= all(c["accepted"] for c in checks)
            seen.add(key(candidate))
        except (OSError, RuntimeError, KeyError, TypeError, ValueError, subprocess.SubprocessError) as exc:
            receipt["reason"] = f"{type(exc).__name__}: {exc}"
        decisions.append(receipt)
        _write(folder / f"decision-{idx}.json", receipt)
    winner = max((d for d in decisions if d["accepted"]),
                 key=lambda d:d["worst_case_gain"], default=None)
    recommended = candidates[winner["index"]] if winner else baseline
    result = {"scenario": spec, "folder": folder.name, "decisions": decisions,
              "baseline": baseline["name"], "resumed_from": resumed_from,
              "gates": plan.get("gates", {}), "recommendation": recommended["name"],
              "task_digest": _digest(recommended),
              "source_digest": winner["source_digests"][1] if winner else
              next((x["source_digests"][0] for x in decisions if x.get("source_digests")), None)}
    result.update(seen=sorted(seen), protocol=[cycles,aa,attempts],
                  source_digest=_source(recommended,path.parent),
                  elapsed_s=time.monotonic()-started,
                  status="evaluated" if candidates else "no_new_candidate")
    if screened:
        result.update(screen=screen.stem, measurement_digests=measurements, builds=builds)
    _write(folder / "result.json", result)
    # Retain one immutable result per campaign and index it by scenario.
    _write(scenario / "latest.json", result)
    if screened and any("reason" not in d for d in decisions):
        result["calibration"] = calibrate(path,engine,screen,folder)
        _write(folder / "result.json", result)
        _write(scenario / "latest.json", result)
    return {"evidence": str(folder), **result}

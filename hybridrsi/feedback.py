"""Measured evidence only. Learn versioned local residuals using a held-out launch."""

import json
from hashlib import sha256
import math
import os
from pathlib import Path
from statistics import mean, median
import subprocess
import sys

from .experiment import _digest, _source, _write, evaluate, load_metrics
from .offline import job, ledger, load_screen, read, require, run_engine, shapes


def validate(spec, arm, report, target=None):
    """Require identifiable independent measurements before either selection or learning."""
    sc = spec["scenario"]
    if target is not None:
        require(
            report.get("kind") == "npu_measurement"
            and report.get("trial_id") == target.parent.name + "/" + target.stem,
            "not a fresh NPU measurement",
        )
        require(isinstance(report.get("build_id"), str) and report["build_id"], "missing build fingerprint")
        if "trace_sha256" in report:
            raw = target.with_suffix(".jsonl")
            require(
                not raw.is_symlink() and report["trace_sha256"] == sha256(raw.read_bytes()).hexdigest(),
                "device trace changed",
            )
    require(
        report["arm"] == arm
        and all(
            report[k] == sc[k]
            for k in ("model", "device", "dtype", "topology", "revision", "output_tokens")
        ),
        "device or arm mismatch",
    )
    require(
        type(report["warmup"]) is int and report["warmup"] >= 1 and report["reps"] == 1,
        "need one measured request per case after warmup",
    )
    rows = load_metrics(report)
    cases = shapes(spec)
    require(len(rows) == len(cases), "missing measured shape")
    ordered = []
    limit = sc["output_tokens"]
    for case in cases:
        lens, hits = case["lengths"], case["prefix_hits"]
        size = len(lens)
        row = rows[case["case"], max(lens), size]
        require(
            row["input_lengths"] == lens
            and row["prefix_hits"] == hits
            and math.isclose(row["prefix_hit_rate"], sum(hits) / sum(lens))
            and row["timing_scope"] == sc["timing"]
            and row["input_digest"]
            and row["output_tokens"] == limit
            and row["checked_tokens"] == size * limit
            and row["tokens"] == size * (limit - 1),
            "wrong inputs, timing, length or hit count",
        )
        steps = row["accepted_steps"]
        require(
            isinstance(steps, list)
            and len(steps) == size
            and all(isinstance(s, list) for s in steps)
            and len({len(s) for s in steps}) == 1,
            "missing per-slot acceptance",
        )
        rounds = []
        for values in steps:
            left = limit - 1
            used = 0
            for count in values:
                require(type(count) is int and 0 <= count <= 5, "bad T6 verification")
                if left > 0:
                    left -= count + 1
                    used += 1
            require(left <= 0, "incomplete token delivery")
            rounds.append(used)
        require(
            max(rounds) == len(steps[0])
            and math.isclose(row["itl_ms"] * sum(rounds), row["tpot_ms"] * row["tokens"], rel_tol=1e-6),
            "delivery, TPOT and ITL disagree",
        )
        ordered.append(row)
    return ordered


def fingerprint(build, rows):
    return _digest([build, [[r["input_digest"], r["output_digest"]] for r in rows]])


def same_acceptance(a, b):
    require(
        [x["accepted_steps"] for x in a] == [x["accepted_steps"] for x in b],
        "different speculative acceptance, cannot attribute a speedup",
    )


def update_scale(samples, prior):
    """Keep the final independent pair out of fitting. Always fit relative to unadjusted time."""
    require(len(samples) >= 3, "need at least three independent measurements")
    train, test = samples[:-1], samples[-1]
    candidate = median(s["actual_ms"] / s["conditioned_ms"] for s in train)

    def error(scale):
        return abs(test["conditioned_ms"] * scale / test["actual_ms"] - 1)

    before, after = error(prior), error(candidate)
    # Reject large regime shifts and a worse holdout. Keep collecting evidence.
    apply = 0.5 <= candidate <= 2 and after < before and after <= error(1.0) + 1e-12
    return dict(
        train=len(train),
        holdout=1,
        prior=prior,
        proposal=candidate,
        prior_error=before,
        proposed_error=after,
        updated=apply,
        scale=candidate if apply else prior,
        samples=samples,
    )


def fit(engine, spec, screen, groups):
    cases = shapes(spec)
    tasks = {t["name"]: t for t in [spec["baseline"], *spec["candidates"]]}
    jobs, keys = [], {}
    for arm, trials in groups.items():
        for trial in trials:
            for i, (case, row) in enumerate(zip(cases, trial, strict=True)):
                item = job(spec, tasks[arm], case, row["accepted_steps"])
                key = _digest(item)
                if key not in keys:
                    keys[key] = len(jobs)
                    jobs.append(item)
    replay = run_engine(engine, jobs)["estimates"]
    require(len(replay) == len(jobs), "missing simulation replays")
    report = {}
    for arm, trials in groups.items():
        checks = []
        for i, case in enumerate(cases):
            frozen = screen["estimates"][arm][i]
            samples = []
            for trial in trials:
                row = trial[i]
                item = job(spec, tasks[arm], case, row["accepted_steps"])
                estimate = replay[keys[_digest(item)]]
                samples.append(
                    dict(
                        actual_ms=row["tpot_ms"],
                        actual_itl_ms=row["itl_ms"],
                        forecast_ms=frozen["tpot_ms"],
                        conditioned_ms=estimate["tpot_ms"],
                        acceptance=estimate["acceptance"],
                        rounds=estimate["rounds"],
                    )
                )
            checks.append(
                dict(case=case["case"], lengths=case["lengths"], **update_scale(samples, frozen["scale"]))
            )
        report[arm] = checks
    return report


def measured(spec, path, evidence, screen_file):
    result = read(evidence / "result.json")
    base = spec["baseline"]
    require(
        result["folder"] == evidence.name
        and result["baseline"] == base["name"]
        and read(evidence / "plan.json") == spec
        and result["screen"] == screen_file.stem
        and result["scenario"] == spec["scenario"]
        and result["gates"] == spec["gates"],
        "measurement is not from this screened experiment",
    )
    candidates = {task["name"]: task for task in spec["candidates"]}
    groups, inputs = {}, {}
    aa = spec.get("aa_pairs", 0)
    for decision in result["decisions"]:
        if "reason" in decision:
            continue
        arm, idx = decision["name"], decision["index"]
        require(
            decision["source_digests"] == [_source(t, path.parent) for t in (base, candidates[arm])],
            "source changed since measurement",
        )
        reports = []
        for r in range(aa + spec.get("pairs", 4) * spec.get("cycles", 1)):
            pair = []
            for k in (0, 1):
                trial = evidence / f"trial-{idx}-{r}-{k}.json"
                require(not trial.is_symlink(), "linked trial")
                item = read(trial)
                inputs[trial.name] = _digest(item)
                validate(spec, base["name"] if k == 0 or r < aa else arm, item, trial)
                require(item["build_id"] == result["builds"][item["arm"]], "wrong native build")
                pair.append(item)
            if r >= aa:
                reports.append(pair)
        require(
            inputs.items() <= result["measurement_digests"].items(), "measurement changed after evaluation"
        )
        check = evaluate(reports, decision["effective_gates"])
        require(
            check["identity"] == decision["identity"] and check["cases"] == decision["cases"],
            "cannot reproduce paired measurements",
        )
        for a, b in reports:
            left, right = validate(spec, base["name"], a), validate(spec, arm, b)
            same_acceptance(left, right)
            groups.setdefault(base["name"], []).append(left)
            groups.setdefault(arm, []).append(right)
    require(groups, "no eligible measured pairs")
    return groups, _digest(inputs), result["builds"]


def calibrate(path, engine, screen_file, evidence):
    path, engine, screen_file, evidence = [
        Path(p).resolve(strict=True) for p in (path, engine, screen_file, evidence)
    ]
    spec = read(path)
    screen, root = load_screen(path, engine, screen_file, spec)
    groups, digest, builds = measured(spec, path, evidence, screen_file)
    previous = ledger(root)
    key = _digest([screen_file.stem, evidence.name, digest])
    receipt = root / "feedback" / (key + ".json")
    if receipt.is_file() and previous["version"] != screen["calibration"]:
        prior = read(receipt)
        require(
            prior["evidence_digest"] == digest and prior["screen"] == screen_file.stem,
            "mismatched calibration receipt",
        )
        return dict(prior["summary"], duplicate=True)
    require(previous["version"] == screen["calibration"], "stale calibration, run a new cycle")
    results = fit(engine, spec, screen, groups)
    scales = dict(previous["scales"])
    for arm, checks in results.items():
        scales[screen["binding"]["keys"][arm]] = [c["scale"] for c in checks]
    fingerprints = dict(previous.get("fingerprints", {}))
    for arm, trials in groups.items():
        field = screen["binding"]["keys"][arm]
        identity = fingerprint(builds[arm], trials[0])
        require(
            fingerprints.setdefault(field, identity) == identity,
            "new native build or token identities; change scenario.revision and rescreen",
        )
    fit_versions = dict(previous.get("fit", {}))
    fit_versions.update({screen["binding"]["keys"][arm]: key for arm in groups})
    next_model = dict(
        parent=previous["version"], source=key, scales=scales, fingerprints=fingerprints, fit=fit_versions
    )
    next_model["version"] = _digest(next_model)
    summary = dict(
        version=next_model["version"],
        feedback=str(receipt),
        updated=sum(c["updated"] for checks in results.values() for c in checks),
        promotion=False,
        duplicate=False,
    )
    # Serialize writers; never overwrite another campaign's newer calibration.
    guard = root / "writing.lock"
    guard.touch(exist_ok=False)
    try:
        require(ledger(root) == previous, "concurrent calibration update")
        require(load_screen(path, engine, screen_file, read(path))[0] == screen, "screen changed")
        _write(root / "versions" / (next_model["version"] + ".json"), next_model)
        _write(
            receipt,
            dict(
                summary=summary,
                screen=screen_file.stem,
                evidence_digest=digest,
                checks=results,
                kind="paired_npu_feedback",
            ),
        )
        _write(root / "calibration.json", next_model)
    finally:
        guard.unlink()
    return summary


def rehearse(path, engine, screen_file):
    """A separate, read-only backtest. Repetitions from one launch are not cold pairs."""
    path, engine = Path(path).resolve(), Path(engine).resolve()
    spec = read(path)
    screen, _ = load_screen(path, engine, screen_file, spec)
    cases = shapes(spec)
    require(
        spec["offline"]["profile"] == "single"
        and spec["scenario"]["output_tokens"] == 1024
        and [(t["name"], t["simulation"]) for t in [spec["baseline"], *spec["candidates"]]]
        == [("capacity", {"plan": "local"}), ("optimized", {"plan": "default"})],
        "archive is specific to the main29 example",
    )
    env = dict(os.environ, HYBRIDINFER_ROOT=str(engine), TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-X", "utf8", str(Path(__file__).with_name("tp8.py")), "--archive"],
        input=json.dumps([c["lengths"][0] for c in cases]),
        env=env,
        encoding="utf8",
        capture_output=True,
        timeout=120,
    )
    if result.returncode:
        raise ValueError(result.stderr[-1000:])
    archive = json.loads(result.stdout)
    groups = {arm: [validate(spec, arm, t) for t in trials] for arm, trials in archive["groups"].items()}
    base = groups["capacity"][0]
    for trials in groups.values():
        for trial in trials:
            same_acceptance(base, trial)
            for a, b in zip(base, trial, strict=True):
                require(
                    a["input_digest"] == b["input_digest"] and a["output_digest"] == b["output_digest"],
                    "archive workloads differ",
                )
    checks = fit(engine, spec, screen, groups)
    rows = [r for cases in checks.values() for r in cases]
    return dict(
        kind="archive_rehearsal",
        promotion=False,
        written=False,
        sha256=archive["sha256"],
        prior_mape=mean(r["prior_error"] for r in rows),
        proposed_mape=mean(r["proposed_error"] for r in rows),
        checks=checks,
    )

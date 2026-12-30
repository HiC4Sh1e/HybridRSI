"""Re-audit a screened TP8 campaign and export portable, path-free timing data."""

import argparse
from hashlib import sha256
import json
from math import ceil, isclose
from pathlib import Path
from statistics import mean

from .experiment import _digest
from .feedback import fit, measured
from .offline import load_screen, read, require, shapes
from . import tp8_batch


def percentile(values, fraction):
    return sorted(values)[ceil(fraction * len(values)) - 1]


def describe_lanes(items):
    """All requests have the same fixed output. ITL is weighted by active rounds."""
    lanes = [r for row in items for r in row["lanes"]]
    tpots = [r["tpot_ms"] for r in lanes]
    total_rounds = sum(r["rounds"] for r in lanes)
    post = sum(row["tokens"] for row in items)
    wall = sum(row["elapsed_ms"] for row in items)
    decode = sum(row["decode_ms"] for row in items)
    hits = sum(sum(row["hits"]) for row in items)
    prompt = sum(sum(row["lengths"]) for row in items)
    return dict(
        n=len(lanes),
        tpot_ms=mean(tpots),
        p50_ms=percentile(tpots, 0.5),
        p90_ms=percentile(tpots, 0.90),
        p99_ms=percentile(tpots, 0.99),
        min_ms=min(tpots),
        max_ms=max(tpots),
        worst=next(
            [item["pair"], lane["slot"]]
            for item in items
            for lane in item["lanes"]
            if lane["tpot_ms"] == max(tpots)
        ),
        itl_ms=sum(r["itl_ms"] * r["rounds"] for r in lanes) / total_rounds,
        rounds_per_request=total_rounds / len(lanes),
        tokens_per_round=post / total_rounds,
        acceptance=sum(r["accepted"] for r in lanes) / (5 * total_rounds),
        clipped=sum(r["clipped"] for r in lanes),
        hit_rate=hits / prompt,
        min_hit_rate=min(h / n for row in items for h, n in zip(row["hits"], row["lengths"])),
        ttft_ms=mean(r["ttft_ms"] for r in lanes),
        token_gap_p95_ms=mean(row["p95_ms"] for row in items),
        decode_ms=mean(row["decode_ms"] for row in items),
        elapsed_ms=wall / len(items),
        decode_tps=1000 * post / decode,
        e2e_tps=1000 * (post + len(lanes)) / wall,
        max_tail_ms=max(r["tail_ms"] for r in lanes),
    )


def timing(row, single):
    """Relative to entry in infer. Never combine timestamps from different processes."""
    if single:
        stamps = [x[0] for x in row["packets"]]
        ta, tb = stamps[0], stamps[-1]
        raw = [a for _, a, _ in row["speculative_decoding"]["rounds"]]
        limit = row["tokens"]
        lane = dict(
            slot=0,
            rounds=len(raw),
            end_ms=tb,
            tail_ms=0,
            ttft_ms=ta,
            tpot_ms=row["tpot_ms"],
            itl_ms=row["itl_ms"],
            accepted=sum(raw),
            last_delivery=row["packets"][-1][1],
            clipped=sum(raw) + len(raw) - limit + 1,
        )
        return dict(
            lengths=[row["length"]],
            hits=[row["hits"]],
            tokens=limit - 1,
            elapsed_ms=row["elapsed_ms"],
            decode_ms=tb - ta,
            p95_ms=row["itl_p95_ms"],
            lanes=[lane],
            prefill=[],
        )
    data = tp8_batch.summarize(row)
    for lane, steps in zip(data["lanes"], data["accepted_steps"], strict=True):
        rounds = lane["rounds"]
        lane["accepted"] = sum(steps[:rounds])
        lane["clipped"] = lane["accepted"] + rounds - (row["limit"] - 1)
        lane["end_ms"] -= row["begin"]
    return dict(
        lengths=row["lengths"],
        hits=row["hits"],
        tokens=data["tokens"],
        elapsed_ms=row["end"] - row["begin"],
        decode_ms=row["stamps"][-1] - min(row["first"]),
        p95_ms=data["p95_ms"],
        lanes=data["lanes"],
        prefill=[[tag, j, n, t - row["begin"]] for tag, j, n, t in row["prefill"]],
    )


def trace(trial, spec, arm, pair, order):
    report = read(trial)
    buf = trial.with_suffix(".jsonl").read_bytes()
    require(sha256(buf).hexdigest() == report["trace_sha256"], "trace digest mismatch")
    raw = list(map(json.loads, buf.splitlines()))
    single = spec["offline"]["profile"] == "single"
    cases = shapes(spec)
    if single:
        from .tp8 import normalize

        (audit,) = normalize(raw, arm, [c["lengths"][0] for c in cases])
    else:
        audit = tp8_batch.normalize(raw, cases, spec["scenario"]["output_tokens"], arm)
    require(all(report[k] == v for k, v in audit.items()), "normalized metrics differ from trace")
    requests = [r for r in raw if r["event"] == "request"]
    installs = [r for r in raw if r["event"] == ("prefix" if single else "install")]
    require(
        len(requests) == 2 * len(cases) and len(installs) == len(cases), "missing request or cache install"
    )
    items = []
    for i, c in enumerate(cases):
        install = installs[i]
        for j, phase in enumerate(("warmup", "measure")):
            r = requests[2 * i + j]
            block = timing(r, single)
            require(block["lengths"] == c["lengths"] and phase == r["phase"], "timeline order")
            block.update(
                arm=arm,
                pair=pair,
                order=order,
                phase=phase,
                case=c["case"],
                install_ms=(1000 * install["install_s"] if single else install["end"] - install["begin"])
                if j == 0
                else 0,
            )
            items.append(block)
    return dict(
        arm=arm,
        pair=pair,
        order=order,
        trace_sha256=report["trace_sha256"],
        startup_ms=raw[0]["startup_s"] * 1000 if single else raw[0]["startup_ms"],
        requests=items,
    )


def accuracy(check):
    """The third pair selects the scale, so also report the unconditional train-only proposal."""
    pairs = check["samples"]
    actual = pairs[-1]["actual_ms"]
    before = pairs[-1]["forecast_ms"]
    replay = pairs[0]["conditioned_ms"]
    require(all(s["conditioned_ms"] == replay for s in pairs), "different acceptance trajectories")
    train_only = replay * check["proposal"]
    return dict(
        holdout_ms=actual,
        forecast_ms=before,
        conditioned_ms=replay,
        train_only_ms=train_only,
        raw_error=abs(before / actual - 1),
        replay_error=abs(replay / actual - 1),
        train_only_error=abs(train_only / actual - 1),
        updated=check["updated"],
        scale=check["scale"],
        selected_error=abs(replay * check["scale"] / actual - 1),
        next_forecast_ms=before * check["scale"] / check["prior"],
    )


def export(plan, engine, screen_file, evidence):
    spec = read(plan)
    require(
        spec.get("pairs") == 3
        and len(spec["candidates"]) == 1
        and spec.get("cycles", 1) == 1
        and not spec.get("aa_pairs"),
        "expected a three-pair matrix plan",
    )
    screen, root = load_screen(plan, engine, screen_file, spec)
    groups, digest, builds = measured(spec, plan, evidence, screen_file)
    result = read(evidence / "result.json")
    key = _digest([screen_file.stem, evidence.name, digest])
    receipt = read(root / "feedback" / (key + ".json"))
    version = receipt["summary"]["version"]
    ledger = read(root / "versions" / (version + ".json"))
    require(
        ledger.pop("version") == version == _digest(ledger)
        and ledger["source"] == key
        and ledger["parent"] == screen["calibration"]
        and result["calibration"]["version"] == version,
        "wrong calibration version",
    )
    checks = fit(engine, spec, screen, groups)
    require(
        checks == receipt["checks"] and receipt["evidence_digest"] == digest, "calibration replay failed"
    )
    launches = []
    arms = list(groups)
    for pair in range(3):
        for order in (0, 1):
            k = order ^ (pair % 2)
            launches.append(
                trace(evidence / f"trial-0-{pair}-{k}.json", spec, arms[k], pair + 1, order + 1)
            )
    decision = result["decisions"][0]
    rows = []
    for i, c in enumerate(shapes(spec)):
        key = [c["case"], max(c["lengths"]), len(c["lengths"])]
        (gate,) = [g for g in decision["cases"] if g["case"] == key]
        row = dict(
            case=c["case"], lengths=c["lengths"], output_tokens=spec["scenario"]["output_tokens"], gate=gate
        )
        for j, arm in enumerate(arms):
            binding = screen["binding"]["keys"][arm]
            check = checks[arm][i]
            require(ledger["scales"][binding][i] == check["scale"], "wrong scale")
            trial = [run["requests"][2 * i + 1] for run in launches if run["arm"] == arm]
            stats = describe_lanes(trial)
            expected = gate[("baseline_ms", "candidate_ms")[j]]
            require(isclose(stats["tpot_ms"], expected, rel_tol=1e-8), "wrong mean TPOT")
            estimate = screen["estimates"][arm][i]
            stats.update(
                accuracy(check),
                predicted_itl_ms=estimate["itl_ms"],
                predicted_decode_tps=estimate["decode_tps"],
                predicted_ttft_ms=estimate["raw"]["ttft_ms"],
                predicted_acceptance=estimate["raw"]["acceptance"],
                notes=estimate["raw"]["notes"],
                samples_ms=[s["actual_ms"] for s in check["samples"]],
            )
            row[arm] = stats
        rows.append(row)
    return dict(
        scenario=spec["scenario"],
        arms=arms,
        context=screen["binding"]["context"],
        cpu=screen["cpu"],
        ranking=screen["ranking"],
        screen=screen_file.stem,
        measurement_digest=digest,
        version=version,
        builds=builds,
        elapsed_s=result["elapsed_s"],
        gates=spec["gates"],
        accepted=decision["accepted"],
        recommendation=result["recommendation"],
        rows=rows,
        launches=launches,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "engine", "screen", "evidence", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    report = export(*(item.resolve(strict=True) for item in (a.plan, a.engine, a.screen, a.evidence)))
    with a.output.open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False, allow_nan=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()

"""Reference measured runner for HybridInfer benchmarks/ds41_main29.py (B1, T6, 1K)."""

import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

REVISION = "fa1531f-capacity526848-vs-94dc242"
MODES = ("capacity", "optimized")


def normalize(rows, mode, lengths):
    from benchmarks.ds41_main29_report import audit

    control = audit(rows)
    if control["mode"] != mode or mode not in MODES or not set(lengths) <= set(control["cases"]):
        raise ValueError("wrong archived plan or missing measured cases")
    results = []
    for rep in range(1, rows[0]["repeats"] + 1):
        cases = []
        for n in lengths:
            (r,) = [r for r in rows if r["event"] == "request" and r["rep"] == rep and r["length"] == n]
            if r["eos_count"] or r["phase"] != "measure" or not r["ok"]:
                raise ValueError("invalid fixed output")
            prefix = control["cases"][n]
            cases.append(
                dict(
                    case="repeat",
                    length=n,
                    batch_size=1,
                    input_lengths=[n],
                    input_digest=prefix["prompt"] + "." + prefix["prefix"],
                    prefix_hits=[r["hits"]],
                    prefix_hit_rate=r["hit_rate"],
                    output_tokens=1024,
                    checked_tokens=1024,
                    tokens=1023,
                    timing_scope="post_first_delivery",
                    output_digest=r["output_digest"],
                    accepted_steps=[[step[1] for step in r["speculative_decoding"]["rounds"]]],
                    tpot_ms=r["tpot_ms"],
                    itl_ms=r["itl_ms"],
                    p95_ms=r["itl_p95_ms"],
                    ttft_ms=r["ttft_ms"],
                    passed=True,
                    accuracy=1,
                )
            )
        results.append(
            dict(
                model="DeepSeek-V4.1-Flash-1017",
                device="Ascend950DT",
                topology="TP8",
                dtype="bf16",
                revision=REVISION,
                output_tokens=1024,
                arm=mode,
                graph=True,
                graph_replays=sum(len(c["accepted_steps"][0]) for c in cases),
                passed=True,
                accuracy=1,
                warmup=1,
                reps=1,
                results=cases,
            )
        )
    return results


def archive(engine, lengths):
    root = engine / "benchmarks/data"
    hashes = json.loads((root / "cpu-simulation.json").read_text(encoding="utf8"))["validation_sha256"]
    groups = {}
    for mode in MODES:
        source = root / "main29" / (mode + ".jsonl.gz")
        if sha256(source.read_bytes()).hexdigest() != hashes[mode]:
            raise ValueError("unverified TP8 archive")
        with gzip.open(source, "rt", encoding="utf8") as f:
            groups[mode] = normalize(list(map(json.loads, f)), mode, lengths)
    return dict(groups=groups, sha256=hashes)


def build_id(source):
    manifest = {}
    for folder, glob in (("engine", "**/*.py"), ("csrc/build", "*.so")):
        paths = list((source / folder).glob(glob))
        if not paths:
            raise ValueError(f"missing TPOT41 artifacts under {folder}")
        for p in paths:
            digest = sha256()
            with p.open("rb") as f:
                for block in iter(lambda: f.read(1 << 20), b""):
                    digest.update(block)
            manifest[p.relative_to(source).as_posix()] = digest.hexdigest()
    return sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()


def main():
    engine = Path(os.environ["HYBRIDINFER_ROOT"]).resolve(strict=True)
    sys.path[:0] = [str(engine), str(Path(__file__).resolve().parents[1])]
    if sys.argv[1:] == ["--archive"]:
        print(json.dumps(archive(engine, json.load(sys.stdin)), allow_nan=False))
        return
    mode, dest = sys.argv[1:]
    if mode not in MODES or not os.environ.get("HYBRIDRSI_TRIAL"):
        raise ValueError("use screened optimize with an available TP8 allocation")
    cases = json.loads(os.environ["HYBRIDRSI_CASES"])
    if os.environ["HYBRIDRSI_OUTPUT_TOKENS"] != "1024" or any(
        c["case"] != "repeat" or len(c["lengths"]) != 1 or c["prefix_hits"] != [c["lengths"][0] - 128]
        for c in cases
    ):
        raise ValueError("main29 measures B1 repeat with a 128-token suffix and 1K output")
    lengths = [c["lengths"][0] for c in cases]
    source = Path(os.environ["TPOT41_CAPACITY_ROOT" if mode == "capacity" else "TPOT41_ROOT"]).resolve(
        strict=True
    )
    cache = Path(os.environ["DS41_CACHE"]).resolve(strict=True)
    model = Path(os.environ["DS41_MODEL_DIR"]).resolve(strict=True)
    output = Path(dest).resolve()
    trace = output.with_suffix(".jsonl")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(engine), os.environ.get("PYTHONPATH", ""))))
    cmd = [
        sys.executable,
        "-u",
        "benchmarks/ds41_main29.py",
        str(model),
        "--cache",
        str(cache),
        "--mode",
        mode,
        "--tpot41",
        str(source),
        "--lengths",
        *map(str, lengths),
        "--repeats",
        "1",
        "--tokens",
        "1024",
        "--output",
        str(trace),
    ]
    fingerprint = build_id(source)
    subprocess.run(cmd, cwd=engine, env=env, check=True)
    if fingerprint != build_id(source):
        raise ValueError("TPOT41 sources or binaries changed during this trial")
    rows = list(map(json.loads, trace.read_text(encoding="utf8").splitlines()))
    (report,) = normalize(rows, mode, lengths)
    report.update(
        kind="npu_measurement",
        build_id=fingerprint,
        trial_id=os.environ["HYBRIDRSI_TRIAL"],
        trace_sha256=sha256(trace.read_bytes()).hexdigest(),
    )
    output.write_text(json.dumps(report, allow_nan=False), encoding="utf8")


if __name__ == "__main__":
    main()

"""Generate two reproducible, single-device HybridInfer experiment plans.

Generation is offline. Review the resulting JSON before running optimize on
an allocated device. Each stage measures its own baseline.
"""
import argparse
import json
from pathlib import Path


LENGTHS = (6144, 16384, 65536, 131072, 262144, 524288)


def plans(engine, device, case, length=None, traces=None):
    if case == "agentx":
        if not traces or length:
            raise ValueError("use --agentx without --length for an AgentX case")
        rows = json.loads(traces.read_text(encoding="utf-8"))["rows"]
        if len(rows) < 8:
            raise ValueError("need eight statistics rows")
        sizes = [2, 4, 8]
        required = [[case, max(r["input_tokens"] for r in rows[:b]), b] for b in sizes]
        args = ["--case", case, "--agentx", str(traces.resolve())]
    else:
        if traces:
            raise ValueError("--agentx is only valid for the agentx case")
        sizes = [1, 2, 4, 8]
        lengths = [length] if length else ([6144] if case == "chinese" else LENGTHS)
        required = [[case, n, b] for n in lengths for b in sizes]
        args = ["--case", case, "--lengths", ",".join(map(str, lengths)),
                "--prefix-hit-rate", "0.96"]

    def task(mode):
        cmd = ["{python}", "-m", "hybridinfer.bench", "--device", device, "--batches",
               ",".join(map(str, sizes)), "--warmup", "1", "--reps", "3",
               "--decode-tokens", "1023", "--decode-block", "1", "--output", "{output}", *args]
        if mode != "eager":
            cmd.append("--graph")
        if mode == "packed":
            cmd.append("--packed")
        return {"name": mode, "cwd": str(engine.resolve()), "cmd": cmd,
                "require_graph": mode != "eager"}

    for i, (baseline, candidate) in enumerate([("eager", "graph"), ("graph", "packed")]):
        yield {"scenario": {"device": device, "required": required, "output_tokens": 1024, "stage": i},
               "pairs": 4, "timeout_s": 300,
               "gates": {"min_gain": 0, "min_prefix_hit": 0.95, "max_p95_growth": 0.05,
                         "required": required},
               "baseline": task(baseline), "candidates": [task(candidate)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--case", choices=["repeat", "agentx", "chinese"], default="repeat")
    parser.add_argument("--length", type=int, choices=LENGTHS)
    parser.add_argument("--agentx", type=Path)
    a = parser.parse_args()
    if not (a.engine / "hybridinfer" / "bench.py").is_file():
        parser.error("expected a HybridInfer checkout or imported project")
    if not a.device.startswith("npu:") or not a.device[4:].isdigit():
        parser.error("expected npu:index")
    items = list(plans(a.engine, a.device, a.case, a.length, a.agentx))
    a.output.mkdir(parents=True, exist_ok=False)
    for i, spec in enumerate(items):
        p = a.output / f"stage-{i}.json"
        p.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print(p)


if __name__ == "__main__":
    main()

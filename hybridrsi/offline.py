"""CPU-first screening and frozen, opt-in handoff to paired measurements."""

import json
import os
from hashlib import sha256
from pathlib import Path
import subprocess
import sys

from .experiment import _digest, _source, _write

SCOPE = "post_first_delivery"
MODELS = {"single", "batch", "four", "five"}
ALLOWED = {"plan", "factors", "lookahead", "dispatch_us", "copy_us", "host_us"}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def run_engine(engine, jobs, frontend=None):
    body = {"jobs": jobs}
    if frontend:
        body["frontend"] = frontend
    env = dict(os.environ, TORCH_DEVICE_BACKEND_AUTOLOAD="0", CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
    proc = subprocess.run(
        [
            sys.executable,
            "-I",
            "-B",
            "-X",
            "utf8",
            str(Path(__file__).with_name("cpu_check.py")),
            str(engine),
        ],
        input=json.dumps(body, allow_nan=False),
        env=env,
        encoding="utf8",
        capture_output=True,
        timeout=3600,
    )
    if proc.returncode:
        raise RuntimeError("offline verification failed: " + proc.stderr[-1400:])
    return json.loads(proc.stdout)


def engine_digest(engine):
    package = engine / "hybridinfer"
    table = package / "backends/cpu/calibration.json"
    require(
        table.is_file() and (package / "backends/cpu/simulate.py").is_file(),
        "expected a HybridInfer checkout with CPU simulation",
    )
    files = [table, *package.rglob("*.py"), *(engine / "benchmarks").glob("*.py")]
    # Support transferring a frozen run between LF and CRLF checkouts.
    return _digest(
        {
            p.relative_to(engine).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in files
        }
    )


def shapes(spec):
    scenario, options = spec["scenario"], spec["offline"]
    require(
        scenario["model"] == "DeepSeek-V4.1-Flash-1017"
        and scenario["device"] == "Ascend950DT"
        and scenario["topology"] == "TP8"
        and scenario["timing"] == SCOPE
        and scenario["dtype"]
        and scenario["revision"],
        "need an identified 950DT TP8 workload",
    )
    limit = scenario["output_tokens"]
    require(type(limit) is int and limit >= 1024, "offline plans require >=1024 output tokens per slot")
    profile = options["profile"]
    require(profile in MODELS, "unknown calibration profile")
    cpu = options.get("cpu", {})
    require(set(cpu) <= {"packed_decode", "prefill_chunk"}, "unsupported frontend option")
    require(
        type(cpu.get("prefill_chunk", 128)) is int
        and 1 <= cpu.get("prefill_chunk", 128) <= 524288
        and type(cpu.get("packed_decode", True)) is bool,
        "bad CPU shape",
    )
    out, keys = [], []
    gates = spec.get("gates", {})
    for row in options["cases"]:
        require(
            set(row) <= {"case", "lengths", "prefix_hits", "accepted", "accepted_steps"},
            "unknown case field",
        )
        sizes = row["lengths"]
        require(
            isinstance(sizes, list)
            and len(sizes) in ((2, 4, 8) if profile == "batch" else (1,))
            and all(type(n) is int and 6144 <= n <= 524288 for n in sizes),
            "bad TP8 input shape",
        )
        upper = 524288 if profile in ("four", "five") else 526848 if profile == "single" else 1048576
        reserve = 6 * (limit - 1) if profile == "batch" else limit + 16
        require(1024 + max(sizes) + reserve + 8 <= upper, "insufficient KV capacity")
        hits = row.get("prefix_hits", [n - 128 for n in sizes])
        require(
            isinstance(hits, list)
            and len(hits) == len(sizes)
            and all(
                type(h) is int and 0 <= h <= n and h / n >= gates.get("min_prefix_hit", 0)
                for n, h in zip(sizes, hits)
            ),
            "requested prefix does not meet gate",
        )
        key = [row["case"], max(sizes), len(sizes)]
        require(isinstance(key[0], str) and key[0] and key not in keys, "missing or duplicate case")
        keys.append(key)
        out.append(dict(row, prefix_hits=hits))
    require(
        keys and sorted(keys) == sorted(gates["required"]), "CPU, simulation and device cases must match"
    )
    return out


def describe(path, engine, spec):
    engine = Path(engine).resolve(strict=True)
    tasks = [spec["baseline"], *spec["candidates"]]
    names = [t["name"] for t in tasks]
    require(
        len(tasks) > 1 and len(set(names)) == len(tasks) and all(isinstance(n, str) and n for n in names),
        "need unique task names",
    )
    options = spec["offline"]
    require(set(options) <= {"cases", "profile", "cpu", "margin"}, "unknown offline field")
    margin = options.get("margin", 0.01)
    require(type(margin) in (int, float) and 0 <= margin <= 1, "invalid simulation margin")
    cases = shapes(spec)
    scripts = {
        name: sha256(Path(__file__).with_name(name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in ("offline.py", "cpu_check.py", "feedback.py", "experiment.py")
    }
    context = _digest(
        dict(
            schema=1,
            engine=engine_digest(engine),
            workflow=scripts,
            cases=cases,
            scenario=spec["scenario"],
            profile=options["profile"],
            gates=spec["gates"],
        )
    )
    keys = {}
    for task in tasks:
        require(
            isinstance(task.get("simulation"), dict) and set(task["simulation"]) <= ALLOWED,
            "provide simulation controls, not workload overrides",
        )
        source = _source(task, path.parent)
        if task.get("cmd"):
            require(
                task.get("sources") and source != _digest({}),
                "device runner needs explicit, nonempty sources",
            )
        keys[task["name"]] = _digest([context, task, source])
    return dict(context=context, plan=_digest(spec), keys=keys)


def job(spec, task, case, actual=None):
    workload = {k: v for k, v in case.items() if k != "case"}
    if actual is not None:
        workload.pop("accepted", None)
        workload["accepted_steps"] = actual
    return dict(
        profile=spec["offline"]["profile"],
        output_tokens=spec["scenario"]["output_tokens"],
        **workload,
        **task["simulation"],
    )


def ledger(root):
    file = root / "calibration.json"
    if not file.is_file():
        return {"version": None, "scales": {}}
    data = read(file)
    require(
        data["version"] == _digest({k: v for k, v in data.items() if k != "version"}),
        "damaged calibration version",
    )
    return data


def adjusted(raw, scale):
    return dict(
        raw=raw,
        scale=scale,
        tpot_ms=raw["tpot_ms"] * scale,
        itl_ms=raw["itl_ms"] * scale,
        decode_tps=raw["decode_tps"] / scale,
    )


def rank(spec, tasks, costs, review):
    gates = spec["gates"]
    margin = spec["offline"].get("margin", 0.01)
    steps = {item["name"]: item for item in review["candidates"]}
    decisions = []
    for task in tasks[1:]:
        name = task["name"]
        base, trial = costs[tasks[0]["name"]], costs[name]
        # A correction to just the incumbent must not manufacture apparent gains
        # for an unmeasured challenger. Use a common evidence round or neither.
        paired = base[0]["fit"] is not None and base[0]["fit"] == trial[0]["fit"]

        def cost(row):
            return (row if paired else row["raw"])["tpot_ms"]

        gains = [1 - cost(b) / cost(a) for a, b in zip(base, trial, strict=True)]
        worst = min(gains)
        action = steps[name]["next_step"]
        unknown = any("unvalidated_mix_mean_length" in c["raw"]["notes"] for c in trial)
        if action == "isolate-failure" or (
            steps[name]["same_sources"]
            and action in ("repair-execution", "repair-workload", "check-memory-by-stage")
        ):
            priority = "blocked"
        elif unknown or action in (
            "recheck-quality",
            "repair-execution",
            "repair-workload",
            "check-memory-by-stage",
            "inspect-slowest-case",
            "check-variance",
        ):
            priority = "uncertain"
        elif worst < -margin:
            priority = "regression"
        elif worst <= gates.get("min_gain", 0) + margin:
            priority = "uncertain"
        else:
            priority = "priority"
        decisions.append(
            dict(
                name=name,
                status=priority,
                gains=gains,
                worst_case_gain=worst,
                gain_source="paired_calibration" if paired else "raw_simulation",
                next_step=action,
                failed_cases=steps[name]["failed_cases"],
                runnable=bool(task.get("cmd") and tasks[0].get("cmd")),
            )
        )
    return sorted(decisions, key=lambda r: -r["worst_case_gain"])


def screen(path, engine, history, review):
    """Execute only the fixed CPU checks. Task cmd/env never enter this subprocess."""
    path, engine = Path(path).resolve(), Path(engine).resolve(strict=True)
    spec = read(path)
    require(
        review["mode"] == "cpu-only" and review["scenario"] == spec["scenario"], "waiting review required"
    )
    binding = describe(path, engine, spec)
    root = Path(history).resolve() / ".offline" / binding["context"]
    prior = ledger(root)
    tasks = [spec["baseline"], *spec["candidates"]]
    cases = shapes(spec)
    frontend = dict(
        cases=cases,
        limit=spec["scenario"]["output_tokens"],
        options={"packed_decode": True, "prefill_chunk": 128, **spec["offline"].get("cpu", {})},
    )
    result = run_engine(engine, [job(spec, t, c) for t in tasks for c in cases], frontend)
    require(
        result["cpu"]["passed"] is True and len(result["estimates"]) == len(tasks) * len(cases),
        "incomplete offline results",
    )
    require(binding == describe(path, engine, read(path)), "sources changed during screening")
    estimates = iter(result["estimates"])
    costs = {}
    for task in tasks:
        name = task["name"]
        scales = prior["scales"].get(binding["keys"][name], [1.0] * len(cases))
        require(len(scales) == len(cases), "incomplete calibration")
        source = prior.get("fit", {}).get(binding["keys"][name])
        costs[name] = [dict(adjusted(next(estimates), s), fit=source) for s in scales]
    ranked = rank(spec, tasks, costs, review)
    queue = [r["name"] for r in ranked if r["status"] == "priority" and r["runnable"]]
    body = dict(
        kind="cpu_screen",
        promotion=False,
        binding=binding,
        calibration=prior["version"],
        cpu=result["cpu"],
        cases=cases,
        estimates=costs,
        ranking=ranked,
        queue=queue,
        history=_digest(review["history"]),
    )
    dest = root / "screens" / (_digest(body) + ".json")
    _write(dest, body)
    return dict(
        screen=str(dest),
        cpu=result["cpu"],
        ranking=ranked,
        queue=queue,
        calibration=prior["version"],
        promotion=False,
    )


def load_screen(path, engine, file, spec):
    file = Path(file).resolve(strict=True)
    body = read(file)
    root = file.parent.parent
    require(
        body["kind"] == "cpu_screen"
        and body["promotion"] is False
        and file.stem == _digest(body)
        and body["cpu"]["passed"] is True,
        "invalid screen",
    )
    require(
        root.name == body["binding"]["context"] and body["binding"] == describe(path, engine, spec),
        "different campaign, sources or engine; screen again",
    )
    return body, root


def handoff(path, engine, file, spec, uncertain):
    body, root = load_screen(path, engine, file, spec)
    require(body["calibration"] == ledger(root)["version"], "simulation changed; screen again")
    from .campaign import plan

    current = plan(spec, base=path.parent, history=root.parent.parent, waiting=True)
    require(_digest(current["history"]) == body["history"], "new experiment evidence; screen again")
    expected = rank(spec, [spec["baseline"], *spec["candidates"]], body["estimates"], current)
    require(
        expected == body["ranking"]
        and body["queue"] == [r["name"] for r in expected if r["status"] == "priority" and r["runnable"]],
        "changed queue or evidence",
    )
    names = list(body["queue"])
    if uncertain:
        names.extend(r["name"] for r in body["ranking"] if r["runnable"] and r["status"] == "uncertain")
    require(names, "no runnable candidate in the device queue")
    trusted = {t["name"]: t for t in spec["candidates"]}
    fingerprints = ledger(root).get("fingerprints", {})
    return [trusted[name] for name in names], {
        name: fingerprints[key] for name, key in body["binding"]["keys"].items() if key in fingerprints
    }

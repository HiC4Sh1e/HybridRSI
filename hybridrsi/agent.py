"""External Coding Agent controls a trusted, local experiment."""

import argparse
import cProfile
import json
import os
from pathlib import Path
import pstats
import time

from .control import Board, FINAL, status, submit
from .experiment import _write, evaluate_replays


def local(a):
    end = time.time() + a.seconds
    board = Board(a.root, end, "source" if a.engine else "local")
    head = "eager"
    options = ["eager", "packed"]
    if a.device.startswith("npu:"):
        options.extend(["graph", "graph-packed"])
    else:
        os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    try:
        if a.engine:
            from .source_trial import stage, run

            head = stage(a.root, a.engine)
            options = []
        else:
            from hybridinfer import bench

            bench.torch.set_num_threads(1)

        def sample(key, trace=None):
            flags = ["--device", a.device, "--lengths", str(a.length), "--batches", str(a.batch)]
            if a.engine:
                return run(a.root, key, flags, end, trace)
            if "packed" in key:
                flags.append("--packed")
            if "graph" in key:
                flags.append("--graph")
            r = bench.run(bench.parse_args(flags))
            if not r["passed"] or ("graph" in key and not r["graph_replays"]):
                raise ValueError("invalid output or missing graph")
            return r

        def profile():
            board.update("profiling", head=head)
            prof = cProfile.Profile()
            if a.engine:
                path = a.root / (head + ".prof")
                report = sample(head, path)
                stats = pstats.Stats(str(path))
            else:
                report = prof.runcall(sample, head)
                stats = pstats.Stats(prof)
            hot = sorted(
                [
                    (v[2] * 1000, Path(f).name, l, func)
                    for (f, l, func), v in stats.stats.items()
                    if "hybridinfer" in f
                ],
                reverse=True,
            )[:10]
            return dict(
                head=head,
                host_self_ms=hot,
                stats=report["engine_stats"],
                note="instrumented host time including reference, excluded from gates",
            )

        def compare(key, label, floor):
            pairs = []
            for rep in range(6):
                pair = [None, None]
                for order in range(2):
                    if board.stopping():
                        raise InterruptedError
                    if time.time() >= end:
                        raise TimeoutError
                    arm = (rep + order) % 2
                    board.update("measure", phase=label, rep=rep, arm=arm)
                    report = sample((head, key)[arm])
                    pair[arm] = dict(report, rep=rep, order=order)
                    _write(
                        a.root / "samples" / f"{board.state['revision']}-{label}-{rep}-{arm}.json",
                        pair[arm],
                    )
                pairs.append(pair)
            return evaluate_replays(pairs, {"min_gain": floor})

        evidence = profile()
        aa = compare(head, "aa", 0)["cases"][0]
        floor = min(1.0, max(0.002, *map(abs, aa["paired_ci95"])))
        best = aa["baseline_ms"]
        seen = {head}
        while True:
            c = board.wait(
                head,
                [k for k in options if k not in seen],
                profile=evidence,
                seen=sorted(seen),
                baseline_ms=aa["baseline_ms"],
                best_ms=best,
                min_gain=floor,
                target_ms=a.target,
                gap_ms=best - a.target,
            )
            if c["op"] in ("next", "stop", "expired"):
                board.finish({"next": "finished", "stop": "stopped", "expired": "expired"}[c["op"]])
                return
            if c["op"] == "profile":
                evidence = profile()
                continue
            key = c["candidate"]
            seen.add(key)
            checks = []
            try:
                for phase in ("screen", "confirm"):
                    result = compare(key, phase, floor)
                    checks.append(result["cases"][0])
                    if not result["screen_passed"]:
                        break
                passed = result["screen_passed"]
            except ValueError as exc:
                checks.append({"error": str(exc)})
                passed = False
            if passed:
                head = key
                best = checks[-1]["candidate_ms"]
            board.decision(passed, head, dict(id=c["id"], checks=checks))
            if board.state["refresh"] and not board.stopping():
                evidence = profile()
    except InterruptedError:
        board.finish("stopped")
    except TimeoutError:
        board.finish("expired")
    except BaseException as exc:
        board.finish("failed", error=str(exc))
        raise


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for name in ("start", "watch", "status", "profile", "try", "stop", "next"):
        p = sub.add_parser(name)
        p.add_argument("root", type=Path)
        if name == "start":
            p.add_argument("--engine", type=Path, help="trusted HybridInfer source experiment")
            p.add_argument("--device", default="cpu")
            p.add_argument("--seconds", type=int, default=600)
            p.add_argument("--length", type=int, default=128)
            p.add_argument("--batch", type=int, default=2)
            p.add_argument("--target", type=float, default=1.0)
        if name in ("profile", "try", "next"):
            p.add_argument("--revision", type=int, required=True)
        if name == "try":
            p.add_argument("candidate")
            p.add_argument("--why", required=True)
        if name == "watch":
            p.add_argument("--after", type=int, default=-1)
    a = parser.parse_args(argv)
    if a.action == "start":
        if min(a.seconds, a.batch, a.length, a.target) <= 0:
            parser.error("positive budget, size and target required")
        local(a)
    elif a.action not in ("watch", "status"):
        if a.action == "try" and status(a.root)["backend"] == "source":
            from .source_trial import stage

            a.candidate = stage(a.root, Path(a.candidate))
        print(
            submit(
                a.root,
                a.action,
                getattr(a, "candidate", ""),
                getattr(a, "why", ""),
                getattr(a, "revision", None),
            )
        )
        return
    while True:
        s = status(a.root)
        print(json.dumps(s, ensure_ascii=False), flush=True)
        if (
            a.action != "watch"
            or s["stage"] in FINAL
            or (s["stage"] == "waiting" and s["revision"] > a.after)
            or (s["stage"] != "waiting" and s.get("alert"))
        ):
            break
        time.sleep(30)


if __name__ == "__main__":
    main()

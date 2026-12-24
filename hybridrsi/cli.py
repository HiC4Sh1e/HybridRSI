"""HybridRSI command line."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys

from .experiment import optimize
from .knowledge import CATALOG, lookup
from .runtime import serve
from .scaffold import create_workspace, service_spec, smoke


def _doctor(probe):
    packages = {}
    for package in ("torch", "torch-npu"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    info = {"python": sys.version.split()[0], "packages": packages, "probed": probe}
    if not probe:
        info["scope"] = "metadata only, no compute validation"
    if probe:
        import torch
        import torch_npu  # noqa: F401
        info["npu_count"] = torch.npu.device_count()
        if not torch.npu.is_available() or not info["npu_count"]:
            raise RuntimeError("Ascend NPU unavailable")
        x = torch.ones(2, device="npu:0")
        if (x + x).tolist() != [2, 2]:
            raise RuntimeError("NPU addition check failed")
        torch.npu.synchronize()
        info["name"] = torch.npu.get_device_name(0)
    return info


def _parser():
    parser = argparse.ArgumentParser(description="HybridRSI local engine development")
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("agent", help="Mode A interactive experiment (agent --help)")
    from .ds41 import add_arguments
    add_arguments(sub.add_parser("ds41", help="compare resident DS41 graph and DSpark modes on TP8"))
    p = sub.add_parser("local-decode", help="compare greedy, graph, prompt lookup and both")
    p.add_argument("--device", default="cpu")
    p.add_argument("--prompt", nargs="+", type=int, default=[1, 2, 1, 2])
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--draft-width", type=int, default=4)
    p = sub.add_parser("init", help="create a new engine workspace")
    p.add_argument("path", type=Path)
    p.add_argument("--engine", type=Path, help="path to a local HybridInfer checkout")
    p = sub.add_parser("smoke", help="exercise policy updates, restart and rollback")
    p.add_argument("root", type=Path)
    p.add_argument("--timeout", type=float, default=120)
    p = sub.add_parser("serve", help="trusted local JSONL control channel")
    p.add_argument("--root", type=Path, default=Path("."))
    p.add_argument("--factory", help="module:callable")
    p.add_argument("--config", type=json.loads)
    p.add_argument("--timeout", type=float, default=120)
    p = sub.add_parser("optimize", help="run a trusted paired experiment plan")
    p.add_argument("plan", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--resume", action="store_true", help="challenge the previous recommendation")
    p = sub.add_parser("cycle", help="review a scenario or optimize plan using local evidence")
    p.add_argument("campaign", type=Path)
    p.add_argument("--history", type=Path, help="existing optimize output root")
    p.add_argument("--upstream", type=Path, default=Path("../upstream"))
    p.add_argument("--waiting", action="store_true", help="prepare CPU work while waiting for devices")
    p = sub.add_parser("history", help="read recent evidence for all scenarios")
    p.add_argument("root", type=Path, help="directory of experiments (.hybridrsi)")
    p.add_argument("--limit", type=int, default=10)
    p = sub.add_parser("knowledge", help="find local upstream references and skills")
    p.add_argument("query")
    p.add_argument("--source", choices=tuple(CATALOG))
    p.add_argument("--upstream", type=Path, default=Path("../upstream"))
    p.add_argument("--mindie", action="store_true", help="also query the MindIE Agent CLI")
    p.add_argument("--limit", type=int, default=6)
    p = sub.add_parser("diagnose", help="analyze JSON counters or TPOT41 device CSV")
    p.add_argument("profile", type=Path)
    p.add_argument("--length", type=int, help="restrict device CSV to a sequence length")
    p = sub.add_parser("preflight", help="check CPU import and optionally read NPU management status")
    p.add_argument("--smi", action="store_true")
    p = sub.add_parser("timeline", help="build offline per-request and mean scenario timelines")
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--title", default="推理性能与请求时间线")
    p.add_argument("--baseline")
    p.add_argument("--extra", type=Path)
    p = sub.add_parser("doctor", help="read local dependency versions")
    p.add_argument("--probe", action="store_true", help="run on reserved Ascend device 0")
    return parser


def _dispatch(args):
    if args.action == "ds41":
        from .ds41 import run
        return run(args)
    if args.action == "local-decode":
        from .local_decode import compare
        return compare(args)
    if args.action == "init":
        return {"root": str(create_workspace(args.path, args.engine))}
    if args.action == "smoke":
        return smoke(args.root, args.timeout)
    if args.action == "serve":
        return serve(service_spec(args.root, args.factory, args.config), args.timeout)
    if args.action == "optimize":
        return optimize(args.plan, args.out, args.resume)
    if args.action == "cycle":
        from .campaign import plan
        return plan(json.loads(args.campaign.read_text(encoding="utf-8-sig")),
                    base=args.campaign.resolve().parent,
                    history=args.history or args.campaign.resolve().parent/".hybridrsi",
                    upstream=args.upstream, waiting=args.waiting)
    if args.action == "history":
        if args.limit <= 0:
            raise ValueError("limit must be positive")
        paths = sorted(args.root.glob("*/*/result.json"),
                       key=lambda p: p.parent.name, reverse=True)
        return [json.loads(p.read_text(encoding="utf8")) for p in paths[:args.limit]]
    if args.action == "knowledge":
        return lookup(args.query, args.upstream, args.source, args.limit, args.mindie)
    if args.action == "diagnose":
        from .diagnosis import diagnose
        return diagnose(args.profile, args.length)
    if args.action == "preflight":
        import os
        info = _doctor(False)
        checks = {"cpu": [sys.executable, "-c", "import torch; assert torch.ones(2).sum().item()==2; print(torch.__version__)"]}
        if args.smi:
            checks["smi"] = ["npu-smi","info"]
        for key, cmd in checks.items():
            try:
                p = subprocess.run(cmd, capture_output=True, timeout=30, text=True,
                    env={**os.environ,"TORCH_DEVICE_BACKEND_AUTOLOAD":"0"})
                info[key] = {"ok":p.returncode==0 and (key!="smi" or ("Health" in p.stdout and "-8020" not in p.stdout+p.stderr)),
                    "log":(p.stdout+p.stderr)[-800:] if key=="cpu" or p.returncode else p.stdout[:120]}
            except (OSError, subprocess.TimeoutExpired) as exc:
                info[key] = {"ok":False,"log":str(exc)}
        info.update(scope="CPU compute and optional SMI only, no NPU compute", passed=all(info[k]["ok"] for k in checks))
        return info
    if args.action == "timeline":
        from .timeline import report
        return report(args.source, args.out, title=args.title, baseline=args.baseline, extra=args.extra)
    if args.action == "doctor":
        return _doctor(args.probe)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf8")
    if sys.argv[1:2] == ["agent"]:
        from .agent import main as agent_main
        return agent_main(sys.argv[2:])
    args = _parser().parse_args()
    try:
        value = _dispatch(args)
        if value is not None:
            print(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
        if args.action == "preflight" and not value["passed"]:
            return 1
        if args.action == "optimize" and any("reason" in d for d in value["decisions"]):
            return 1
        return 0
    except (OSError, ValueError, TypeError, RuntimeError, ImportError, KeyError,
            subprocess.SubprocessError) as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

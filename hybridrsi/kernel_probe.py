"""Bounded HOW diagnostics, never eligible for promotion."""
import csv
import json
from hashlib import sha256
import math
import subprocess
from pathlib import Path

from .council import preflight
from .evolution import Reject


def run_msopprof(command, kernel, output, metric="KernelScale", timeout=60):
    """For an isolated, trusted replay only. Never launch another model from a rank."""
    if metric not in ("KernelScale","Roofline","PipeTimeline","InstrTimeline","Occupancy"):
        raise ValueError("unsupported diagnostic metric")
    if not kernel or "|" in kernel or not isinstance(command,list) or not command:
        raise ValueError("one kernel and an argv list required")
    root = Path(output)
    root.mkdir(exist_ok=False,parents=True)
    subprocess.run(["msopprof",f"--aic-metrics={metric}",f"--kernel-name={kernel}",
                    "--launch-count=1",f"--output={root.resolve()}",*command],
                   check=True,timeout=timeout)
    return sorted(p for p in root.rglob("*") if p.is_file())


def read_stages(path):
    # Normalized per-stage observations exported by the instrumented module.
    rows = []
    with Path(path).open(encoding="utf-8-sig",newline="") as stream:
        for r in csv.DictReader(stream):
            us = float(r["duration_us"])
            if not math.isfinite(us) or us<0 or not r["stage"].strip() or len(rows)>=256:
                raise ValueError("invalid stage samples")
            rows.append(dict(stage=r["stage"][:100],duration_us=us))
    if not rows:
        raise ValueError("no measurements")
    return rows


def diagnose(replica, body, path):
    from .rank_decode import agree
    result = {}
    try:
        preflight(body,"diagnostic",dict(replica.required,read_stages=0),set())
        if sha256(body.encode()).hexdigest() == replica.head:
            raise Reject("diagnostic identical to parent")
        replica.candidate_path = path
        replica.switch(body,result)
        if not replica.witness(replica.pending[1]):
            raise Reject("probe changed output")
        error = None
        try:
            # Callback closes over the same buffers as the active bindings.
            samples = replica.pending[0].read_stages()
            result["samples"] = read_stages(samples)
        except Exception as exc:
            error = exc
        try:
            agree("stage_export", device=replica.device,error=error)
        except RuntimeError as exc:
            raise Reject(str(exc)) from exc
        from .experiment import _write
        import torch.distributed as dist
        stage_file = lambda r: path.with_suffix(f".rank-{r}.json")
        error = None
        try:
            _write(stage_file(replica.rank),result.pop("samples"))
        except OSError as exc:
            error = exc
        try:
            agree("stage_publish",device=replica.device,error=error)
        except RuntimeError as exc:
            raise Reject(str(exc)) from exc
        result.update(status="diagnostic_only",by_rank={
            r:json.loads(stage_file(r).read_text(encoding="utf8")) for r in range(dist.get_world_size())})
    except (Reject,ValueError,SyntaxError,TypeError) as exc:
        result.update(status="failed",error=str(exc)[:240])
    finally:
        replica.restore(replica.head)
    return result

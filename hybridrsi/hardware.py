"""Device inventory and repeatable, scoped calibration. No network on workers."""
import json
import os
import subprocess
from statistics import median

from .experiment import _digest, _write


def inventory():
    try:
        info = subprocess.run(["npu-smi","info"], capture_output=True, text=True,
                              timeout=8, check=True).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    rows = [s.split("|") for s in info.splitlines() if "Ascend" in s and "|" in s]
    result = dict(models=sorted({r[2].strip() for r in rows if len(r)>3}),
                  driver=next((s.split("Version:")[-1].strip(" |") for s in info.splitlines()
                               if "Version:" in s), None))
    if "Ascend950DT" in result["models"]:
        result.update(spec_bytes_s=4e12, source="https://www.hiascend.com/hardware/cluster")
    return result


def benchmark(device):
    import torch
    def rate(fn, work):
        fn()
        samples = []
        for _ in range(5):
            a,b = (torch.npu.Event(enable_timing=True) for _ in range(2))
            a.record()
            for _ in range(8):
                fn()
            b.record()
            torch.npu.synchronize()
            samples.append(work*8000/a.elapsed_time(b))
        return median(samples)

    x = torch.ones(128*1024**2, device=device, dtype=torch.uint8)
    y = torch.empty_like(x)
    bw = rate(lambda: y.copy_(x), 2*x.numel())
    del x,y
    result = {}
    for dtype,name in [(torch.bfloat16,"BF16"),(torch.float16,"FP16")]:
        n = 2048
        a = torch.ones((n,n), device=device, dtype=dtype)
        b,c = a.clone(),a.clone()
        result[name] = dict(bytes_s=bw,flops_s=rate(lambda: torch.mm(a,b,out=c),2*n**3))
    return result


def calibrate(root, scope, device):
    info = inventory()
    key = _digest([scope["device"],scope["topology"],scope.get("environment"),info])
    path = root/("calibration-"+key+".json")
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf8"))
        if saved.get("key")==key and saved.get("calibration"):
            return dict(saved, reused=True)
    data = dict(inventory=info, calibration=benchmark(device), reused=False,
                method="128MiB copy, 2048 square dense MM, median of five", key=key)
    _write(path,data)
    return data

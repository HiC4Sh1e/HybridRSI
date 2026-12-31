"""Hardware inventory and sourced theoretical envelopes. No network during inference."""
from pathlib import Path
import re
import subprocess
import json

SOURCE = "https://e.huawei.com/cn/products/computing/ascend/atlas-900-a3-superpod"


def discover():
    def query(*args):
        return subprocess.check_output(["npu-smi","info",*args], text=True, timeout=15)
    info = query()
    rows = [line.split() for line in info.splitlines() if "0000:" in line]
    board = dict(tuple(x.strip() for x in line.split(":",1)) for line in
                 query("-t","board","-i","0","-c","0").splitlines() if ":" in line)
    product = Path("/sys/class/dmi/id/product_name")
    return envelope(product.read_text().strip() if product.exists() else "unknown",
                    board.get("NPU Name"),board.get("Chip Name"),
                    {r[2]:int(r[-2]) for r in rows if r[-2].isdigit()})


def envelope(product, sku, chip, memory):
    inv = dict(product=product,sku=sku,chip=chip,memory_mb=memory,
               web_query=f"site:huawei.com {product} {chip} {sku} HBM bandwidth FP16 BF16 peak",
               agent_action="Verify vendor page online for this SKU and precision before selecting a ceiling")
    if (product=="Atlas 900 A3 SuperPoD Compute Node" and sku=="9382" and chip=="Ascend910"
            and len(memory)==16 and set(memory.values())=={65536}):
        inv.update(source=SOURCE, status="family_envelope", package_bytes_s=3.2e12,
                   fp16_cluster_pflops=[288.7,307.2], packages=384,
                   assumption="equal split across two 64 GiB dies per package, SKU tier unknown",
                   die_bytes_s=1.6e12, die_fp16_flops_s=[n*1e15/768 for n in (288.7,307.2)])
    else:
        inv["status"]="requires_web_lookup"
    return inv


def calibrate(device):
    """Run only with exclusive access, outside benchmark and profiler windows."""
    import torch
    import torch_npu
    from statistics import median
    from time import perf_counter
    torch.npu.set_device(device)
    def rates(fn, work):
        for _ in range(4):
            fn()
        samples = []
        for _ in range(7):
            torch.npu.synchronize()
            t = perf_counter()
            for _ in range(8):
                fn()
            torch.npu.synchronize()
            samples.append(work*8/(perf_counter()-t))
        return samples
    a = torch.ones(8192,8192,dtype=torch.bfloat16,device=device)
    b,c = torch.ones_like(a),torch.empty_like(a)
    bw = rates(lambda:b.copy_(a),a.numel()*4)
    mm = rates(lambda:torch.mm(a,b,out=c),2*8192**3)
    x = torch.ones(8192,8192,dtype=torch.float32,device=device)
    y = torch.empty_like(x)
    vec = rates(lambda:torch.add(x,x,out=y),x.numel())
    return dict(FP32_add=dict(flops_s=median(vec),source="streaming add, bandwidth limited",samples=vec),BF16=dict(bytes_s=median(bw),flops_s=median(mm),source="measured 8192 square",
                           copy_samples=bw,mm_samples=mm,device=str(device)))


if __name__=="__main__":
    print(json.dumps(discover(),indent=2))

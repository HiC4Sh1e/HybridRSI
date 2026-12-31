"""Conservative estimates for dense 2-D GEMM, otherwise require explicit work."""
import re
import math


def estimate(h, caps, elapsed):
    dtype = str(h.get("dtype") or "").upper()
    types = re.findall(r"\b(?:DT_)?(BF16|BFLOAT16|FP16|FLOAT16)\b", dtype)
    types = {x.replace("FLOAT","F") for x in types}
    key = next(iter(types)) if len(types)==1 else None
    cap = caps.get(h.get("dtype")) or caps.get(key,{})
    flops,size = h.get("flops"),h.get("bytes")
    source = "provided"
    if flops is None and size is None and key and re.fullmatch(
            r"(?:aclnn)?(?:matmul|mm)",str(h.get("name")),re.I):
        dims = re.fullmatch(r'\s*(\d+),\s*(\d+)\s*;\s*(\d+),\s*(\d+)\s*',
                            str(h.get("shape")).replace('"',''))
        if dims:
            m,k,k2,n = map(int,dims.groups())
            if k==k2:
                calls = h.get("calls",1)
                flops,size = 2*m*n*k*calls,2*(m*k+k*n+m*n)*calls
                source = "dense NN estimate, same output dtype, compulsory traffic"
    rates = cap.get("flops_s"),cap.get("bytes_s")
    if not all(type(v) in (float,int) and math.isfinite(v) and v>0 for v in (flops,size,*rates)):
        return {}
    compute,memory = flops/rates[0]*1e6,size/rates[1]*1e6
    floor = max(compute,memory)
    return dict(roofline_us=floor,headroom_us=max(0.,elapsed-floor),work_source=source,
                flops_per_byte=flops/size,ridge_flops_per_byte=rates[0]/rates[1],
                efficiency=floor/elapsed,
                compute_us=compute,memory_us=memory,limiter="compute" if compute>=memory else "memory")


def assess(profile,site,work):
    """Use analyst estimates only for the selected window, never as measured counters."""
    if not isinstance(work,dict) or not isinstance(work.get("basis"),str) or not work["basis"].strip():
        return dict(status="missing_work_basis")
    h = profile["hotspots"][site]
    if h.get("kind") != "kernel_sum_us" or not isinstance(work.get("dtype"),str):
        return dict(status="need_kernel_window_and_dtype")
    row = dict(h,dtype=work["dtype"],bytes=work.get("bytes"),flops=work.get("flops"))
    result = estimate(row,profile["opportunities"]["capacities"],h["value"])
    if not result:
        return dict(status="missing_capacity_or_work")
    return dict(result,status="analyst_estimate",basis=work["basis"],window_us=h["value"],
                inconsistent=result["roofline_us"]>h["value"])

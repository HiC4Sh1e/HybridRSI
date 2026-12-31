"""Shorter screen-only inputs for the frozen reference. Never use holdout."""


def measure(replica, lengths):
    c,ids = replica.pair[0]
    points = []
    original = replica.pair
    try:
        for length in sorted(set(lengths)):
            hit = round(c["hit"]*length/c["n"])
            if not 0 < hit < length < c["n"] or hit*c["n"] != c["hit"]*length:
                continue
            replica.pair = [*original,(dict(c,n=length,hit=hit,split="scaling"),ids[:length])]
            idx = len(original)
            replica.references.pop(idx,None)
            replica.current = None
            try:
                replica.prepare(idx)
            except RuntimeError as exc:
                if str(exc) != "invalid reference":
                    raise
                replica.log("scaling_skip", length=length, reason=str(exc))
                continue
            data = replica.inner.profile(replica.plan, replica.count, (replica.ref,length))
            points.append(dict(length=length,hit=hit,layer_us=data["layer_us"],
                               tpot_ms=data["tpot_ms"],tokens=replica.meta["tokens"]))
    finally:
        replica.pair = original
        replica.references.pop(len(original),None)
        replica.current = None
        replica.prepare(0)
    return points


def ratios(profile, spot):
    if spot.get("kind") != "layer_us":
        return []
    points = profile.get("scaling_samples",[])
    results = []
    for p in points:
        v = p["layer_us"].get(spot["site"])
        if v and v>0:
            length_ratio = profile["workload"]["length"]/p["length"]
            results.append(dict(length=p["length"],time_ratio=spot["value"]/v,
                                length_ratio=length_ratio,relative_to_linear=spot["value"]/v/length_ratio))
    return results

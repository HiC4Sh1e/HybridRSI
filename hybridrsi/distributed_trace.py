"""Join rank graphs from the same synchronized replay on a shared host."""
from collections import defaultdict
from decimal import Decimal
import json

from .opportunity import simulate


def merge(parts, slow, tokens):
    rows = parts[slow]["rows"]
    key = lambda h: (h["name"],h.get("shape"),h.get("dtype"))
    catalog = {key(h):i for i,h in enumerate(rows)}
    background = len(rows)
    origins = [Decimal(p["origin"]) for p in parts]
    events, sends, waits = [], defaultdict(list), defaultdict(list)
    for rank,p in enumerate(parts):
        if (p["rank"] != rank or p["tokens"] != tokens or not p["nodes"]
                or p["coverage"].get("graph_replays") != parts[slow]["coverage"].get("graph_replays")):
            raise ValueError("inconsistent rank window")
        mapping = [catalog.get(key(h),background) for h in p["rows"]]+[background]
        offset = float(origins[rank]-min(origins))
        for n in p["nodes"]:
            if not 0 <= n["site"] < len(mapping):
                raise ValueError("rank-local site index out of bounds")
            e = dict(n,rank=rank,id=(rank,n["id"]),site=mapping[n["site"]],
                     deps=[(rank,k) for k in n["deps"]],start_us=n["start_us"]+offset)
            events.append(e)
            if "notify" in n:
                kind,src,dst,group,number = n["notify"]
                if src != dst and rank == (src if kind=="record" else dst):
                    (sends if kind=="record" else waits)[src,dst,group,number].append(e)
    if not events or len(events)>100000:
        raise ValueError("invalid distributed window")
    count = 0
    for channel,recv in waits.items():
        sent = sends[channel]
        if len(sent)!=len(recv):
            continue
        for a,b in zip(sent,recv):
            if a["start_us"]+a["duration_us"] < b["start_us"]:
                b["deps"].append(a["id"])
                count += 1
    if max(origins)-min(origins) > min(max(n["start_us"]+n["duration_us"] for n in p["nodes"]) for p in parts):
        raise ValueError("rank replay windows not aligned")
    model = simulate(events,tokens)
    from .routes import remap
    remap(model,background=background)
    model["scenarios"] = [p for p in model["scenarios"] if background not in p["sites"]]
    model["sites"].pop(background,None)
    model["joint"] = [j for j in model["joint"] if background not in j["sites"]]
    model["coverage"] = dict(scope="multi_rank_graph",ranks=len(parts),cross_rank=bool(count),
        alignment="same-host profiler timestamps, uncalibrated skew",
        launch_spread_us=float(max(origins)-min(origins)),notify_edges=count,
        remote_waits=sum(map(len,waits.values())),per_rank=[p["coverage"] for p in parts])
    return model


def combine(folder, slow, tokens, world):
    parts = [json.loads((folder/f"rank-{r}.json").read_text(encoding="utf8")) for r in range(world)]
    return merge(parts,slow,tokens)

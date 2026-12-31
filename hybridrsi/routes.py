"""Evidence inventory. Availability is local to the selected measurement."""
from collections import Counter, defaultdict
import re

PROBES = dict(timeline="Distributed", critical_path="Distributed", related_path="Distributed",
              roofline="MemoryAccess", virtual="Distributed", joint="Distributed",
              scaling="Scaling", redundancy="Memory", fusion="PipeUtilization")


def graph(nodes, singles, tokens):
    # One deterministic longest path. Ties may mask an entire zero-slack site.
    order = {k:i for i,k in enumerate(nodes)}
    def priority(k):
        return nodes[k]["end"], -order[k]
    tail = max(nodes, key=priority)
    path = {}
    while True:
        path[tail] = nodes[tail]
        deps = nodes[tail]["deps"]
        if not deps:
            break
        tail = max(deps, key=priority)
    edges = Counter()
    ranks = defaultdict(Counter)
    for k,n in nodes.items():
        s = n["site"]
        ranks[s][n["stream"][0]] += n["us"]
        if k in path and s in singles:
            singles[s]["path_us"] += n["us"]
        for d in n["deps"]:
            p = nodes[d]
            kind = "explicit" if d in n["explicit"] else "stream_order"
            edges[p["site"],s,kind,p["stream"][0]!=n["stream"][0]] += 1
    for s,v in singles.items():
        totals = ranks[s]
        v.update(rank_busy_us=dict(totals), slowest_busy_rank=max(totals,key=totals.get))
    preview = [dict(site=n["site"],rank=n["stream"][0],stream=n["stream"][1],
                    start_us=n["end"]-n["us"],duration_us=n["us"],gap_us=n["gap"])
               for k in list(reversed(path))[:64] for n in [nodes[k]]]
    return dict(path_preview=preview,path_events=len(path), events=len(nodes), streams=len({n["stream"] for n in nodes.values()}),
                path_gap_us=sum(nodes[k]["gap"] for k in path),
                path_work_us=sum(nodes[k]["us"] for k in path),
                units="path, slack and busy in us/window. exposure and savings in us per divisor",
                divisor=tokens, edges=[dict(src=a,dst=b,kind=k,cross_rank=c,count=n)
                    for (a,b,k,c),n in sorted(edges.items())])


def remap(model, offset=0, background=None):
    graph = model.get("graph")
    if graph:
        for n in graph.get("path_preview",[]):
            if n["site"] is not None:
                n["site"] = None if n["site"]==background else n["site"]+offset
        graph["edges"] = [dict(e,src=e["src"]+offset,dst=e["dst"]+offset)
                          for e in graph["edges"] if background not in (e["src"],e["dst"])]


def annotate(facts, spots, diagnostic=False):
    model = facts["timeline"] or {}
    edges = defaultdict(list)
    for e in model.get("graph",{}).get("edges",[]):
        for i in {e["src"],e["dst"]}:
            edges[i].append(e)
    pairs = {i for p in model.get("scenarios",model.get("joint",[])) for i in p["sites"]}
    work = defaultdict(list)
    for i,h in enumerate(spots):
        if h.get("input_digest") and h.get("work_id"):
            work[h["work_id"],h["input_digest"]].append(i)
    index = defaultdict(list)
    for t,h in zip(facts["targets"],spots):
        i = t["site"]
        node = t["simulation"] or {}
        routes = []
        if node:
            routes.append("timeline")
            if not diagnostic:
                routes.append("virtual")
                if "exposed_us" in node:
                    routes.append("critical_path")
        if i in pairs and not diagnostic:
            routes.append("joint")
        if edges[i]:
            t["links"] = sorted(edges[i], key=lambda e:(e["kind"]!="explicit",-e["count"]))[:8]
            routes.append("related_path")
        if "roofline_us" in t and t["roofline_us"] <= t["duration_us"]:
            routes.append("roofline")
        if t.get("scaling") or "scaling_excess_us" in t:
            routes.append("scaling")
        matches = work.get((h.get("work_id"),h.get("input_digest")),[])
        if len(matches)>1 or any("movement" in s for s in t["signals"]):
            t["redundancy"] = dict(status="hypothesis", same_input_sites=matches[:12],
                                   check="validate alias, lifetime, layout and side effects")
            routes.append("redundancy")
        if h.get("fused") or re.search("fused|fusion|mx_mega_tp8|ag_indexed_layer_|ag_kernel_normal_",
                                       str(h.get("name") or h.get("method") or h.get("site")),re.I):
            t["fusion"] = dict(stages=h.get("stages"), counters=h.get("counters"),
                               status="breakdown" if h.get("stages") else "needs_internal_trace")
            if h.get("stages") or h.get("counters"):
                routes.append("fusion")
        t["routes"] = routes
        for r in routes:
            index[r].append(i)
    facts["routes"] = {r:dict(count=len(index[r]), examples=index[r][:3], probe=m,
        status=("diagnostic_only" if diagnostic and r in ("critical_path","virtual","joint")
                else "available" if index[r] else "missing")) for r,m in PROBES.items()}

"""K7 multi-device export. Temporal joins are model assumptions, never HCCL IDs."""
from bisect import bisect_left
from collections import defaultdict
from decimal import Decimal
import json


def connect(view, events, origin, trace, expected=None):
    if view.stat().st_size > 256 << 20:
        raise ValueError("trace size budget exceeded")
    raw = json.loads(view.read_text(encoding="utf-8-sig"), parse_float=Decimal)
    marks = defaultdict(list)
    for x in raw if isinstance(raw, list) else raw["traceEvents"]:
        kind = x.get("name", "").upper()
        if x.get("ph") == "X" and kind in ("NOTIFY_WAIT","NOTIFY_RECORD","MODEL_EXECUTE"):
            args = x["args"]
            t = float(Decimal(x["ts"])-origin)
            marks[kind].append((t,t+float(x["dur"]),str(args["Physic Stream Id"]),args.get("connection_id"),x["pid"]))
    launches, waits, records = [sorted(marks[k]) for k in ("MODEL_EXECUTE","NOTIFY_WAIT","NOTIFY_RECORD")]
    n = len(launches)
    if not n or n != len(waits) or n != len(records) or expected not in (None,n):
        raise ValueError("unmatched replay markers")
    linked = sorted((dict(e, deps=[]) for e in events), key=lambda e:e["start_us"])
    streams, chains = defaultdict(list), defaultdict(list)
    for e in linked:
        streams[e["rank"],e["stream"]].append(e)
        if "fp4_chain" in trace[e["id"]][0][1]:
            e["tp_chain"] = True
            chains[e["rank"]].append(e)
    if len(chains)!=8 or any(len(v)!=n for v in chains.values()):
        raise ValueError("incomplete TP8 chain")
    leaders = [r for r in chains if (r,records[0][2]) in streams and (r,launches[0][2]) in streams]
    if len(leaders)!=1:
        raise ValueError("ambiguous leader")
    leader, = leaders
    main = streams[leader,launches[0][2]]
    graph = streams[leader,records[0][2]]
    starts = [e["start_us"] for e in main]
    cursor = 0
    def finish(e):
        return e["start_us"]+e["duration_us"]
    def edge(a,b):
        if finish(a)>b["start_us"]+.001:
            raise ValueError("causal overlap")
        b["deps"].append(a["id"])
    from .causal7 import evidence, shared
    groups,proof=evidence(view.with_name('ascend_pytorch_profiler.db'))
    if len(groups)!=n or str(groups[0][-1][0])!=str(leader): raise ValueError('leader mismatch')
    for j,g in enumerate(groups):
        for rank,stream,_,start,end,*_ in g:
            e=chains[str(rank)][j]
            if (str(e['stream'])!=str(stream) or abs(int(origin*1000)+round(e['start_us']*1000)-start)>2
                or abs(e['duration_us']*1000-(end-start))>2): raise ValueError('DB/CSV mismatch '+str((e,start,end,stream,origin)))
    skew = []
    for i,(launch,wait,rec) in enumerate(zip(launches,waits,records)):
        if not (launch[2]==wait[2]==launches[0][2] and rec[2]==records[0][2]!=launch[2]
                and launch[4]==rec[4]==wait[4] and launch[3] is not None and launch[3]==wait[3]
                and launch[0]<=wait[0]<=rec[0]<=wait[1]+.001 and wait[1]-rec[1]<50):
            raise ValueError("ambiguous notify pair %d"%i)
        lo = cursor
        while cursor<len(graph) and finish(graph[cursor])<=rec[0]+.001:
            cursor += 1
        if lo==cursor or graph[lo]["start_us"]<launch[0]-.001:
            raise ValueError("unmatched replay kernels")
        before = bisect_left(starts,launch[0])
        after = bisect_left(starts,wait[1]-.001)
        if before!=after or after>=len(main):
            raise ValueError("unexpected launch stream activity")
        if before:
            edge(main[before-1],graph[lo])
        edge(graph[cursor-1],main[after])
        step = [v[i] for v in chains.values()]
        ends = list(map(finish,step))
        if max(e["start_us"] for e in step)>=min(ends) or chains[leader][i]["start_us"]<wait[1]:
            raise ValueError("chain outside replay step")
        skew.append(max(ends)-min(ends))
        if i:
            for r,seq in chains.items():
                if r!=leader:

                    edge(chains[leader][i-1],seq[i])
    if cursor!=len(graph):
        raise ValueError("unassigned graph tasks")
    return linked, dict(graph_replays=n, ranks=8, leader=leader, notify_pairs=n,
                        max_completion_skew_us=max(skew), cross_rank_assumptions=0, host_order_edges=len(proof)*7, proof=proof,
                        common_us=shared(groups,1,[])['common_us_token'],
                        complete_causal_graph=False, assumptions=[
                        "unique execute/wait connection and enclosing record, no notify id",
                        "same-thread sync window and launch IDs; sync stream handle not exported, conditional host edges only",
                        "fixed gaps, no prediction of intra-kernel barriers or host scheduling"])

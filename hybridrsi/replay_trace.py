"""Reconstruct a single-device graph replay window from Ascend profiler exports."""
from bisect import bisect_right
from collections import defaultdict
from decimal import Decimal
import json


def replay_graph(path, kernels, background, capture=None):
    """Match CSV sites exactly. Keep waits as completion markers, not busy time."""
    if path.stat().st_size > 64 << 20:
        raise ValueError("trace_view over size budget")
    raw = json.loads(path.read_text(encoding="utf-8-sig"), parse_float=Decimal)
    if isinstance(raw, dict):
        raw = raw["traceEvents"]
    hosts, tasks, notifications = [], [], {}
    for x in raw:
        if not isinstance(x,dict):
            raise ValueError("invalid trace event")
        if x.get("ph") != "X":
            continue
        a = x.get("args") or {}
        if x["name"] in ("AscendCL@aclrtRecordEvent", "AscendCL@aclrtStreamWaitEvent"):
            hosts.append((Decimal(x["ts"]), x["name"], a))
        if x["name"].upper() in ("NOTIFY_RECORD","NOTIFY_WAIT") and "notify_id" in a:
            group = a.get("group_name") or a.get("group name")
            if group and str(a["notify_id"]) not in ("-1","4294967295"):
                notifications[str(a["stream id"]),Decimal(x["ts"])] = (
                    x["name"].split("_")[1].lower(),int(a["src rank"]),int(a["dst rank"]),
                    group,str(a["notify_id"]))
        if "Physic Stream Id" in a and "Task Id" in a:
            start = Decimal(x["ts"])
            tasks.append((start, start+Decimal(x["dur"]), str(a["Physic Stream Id"]),
                          x["name"], a.get("Model Id"), a.get("connection_id")))
    if len(tasks) > 500000:
        raise ValueError("trace task limit")
    tasks.sort(key=lambda t: t[0])
    launches = [x for x in tasks if x[3] == "MODEL_EXECUTE"]
    if not launches or len({(x[2], x[4]) for x in launches}) != 1:
        raise ValueError("requires one replay graph and launch stream")
    starts = [x[0] for x in launches]
    origin, _, lane, _, model, _ = launches[0]
    waits = [x for x in tasks if x[3] == "MODEL_WAIT_COMPLETE" and x[2] == lane]
    if model is None or any(x[5] is None for x in launches):
        raise ValueError("missing graph identity")
    if len(waits) != len(launches) or any(
            x[4:] != y[4:] or x[0] >= y[1] or (i+1<len(starts) and y[1] > starts[i+1])
            for i,(x,y) in enumerate(zip(launches, waits))):
        raise ValueError("ambiguous graph boundaries")

    # Pair by event generation in host issue order. Device waits can start
    # before the corresponding record has completed.
    records, links = {}, {}
    for _, name, a in sorted(hosts, key=lambda x:x[0]):
        event, conn = a["event_id"], a["connection_id"]
        if event is None or conn is None:
            continue
        if name.endswith("RecordEvent"):
            records[event] = conn
        elif event in records:
            links[conn] = records[event]

    by_start = {(s,t):site for s,t,site in kernels}
    nodes, tails, signals, pending = [], defaultdict(dict), {}, []
    matched = 0
    matched_replays = set()
    copies = defaultdict(list)

    def add(start, end, stream, site=background, deps=()):
        key = len(nodes)
        nodes.append(dict(id=key, stream=stream, site=site, start_us=float(start-origin),
                          duration_us=float(end-start), marker=start==end, deps=list(deps)))
        return key

    # Collapse the enqueue to its start. Execution can overlap enqueue completion.
    launch_ids = [add(t,t,lane) for t in starts]
    for start,end,stream,name,mid,conn in tasks:
        if start < origin:
            continue
        i = bisect_right(starts,start)-1
        if capture is not None and (stream,start) in notifications and end <= waits[-1][1]:
            note = notifications[stream,start]
            k = add(end if note[0]=="wait" else start,end,stream)
            nodes[k]["notify"] = note
        elif mid == model and stream != lane:
            if end > waits[i][1]:
                raise ValueError("graph task exceeds replay boundary")
            site = by_start.get((stream,start),background)
            if (stream,start) in by_start:
                matched += 1
                matched_replays.add(i)
            deps = () if stream in tails[i] else (launch_ids[i],)
            tails[i][stream] = add(start,end,stream,site,deps)
        elif name == "EVENT RECORD":
            signals[conn] = add(start,end,stream)
        elif name == "EVENT WAIT":
            pending.append((add(end,end,stream),links.get(conn)))
        elif name == "MEMCPY_ASYNC":
            copies[stream].append(add(start,end,stream))
    if len(matched_replays) != len(starts):
        raise ValueError("graph and CSV do not match")
    for i,wait in enumerate(waits):
        add(wait[1],wait[1],lane,deps=tails[i].values())
    # Bound the window by the first consumer copy after each graph wait.
    # A trailing correctness collective must not become the critical path.
    last = float(waits[-1][1]-origin)
    linked = []
    for target,conn in pending:
        if conn is None or conn not in signals:
            continue
        src, dst = nodes[signals[conn]], nodes[target]
        if src["start_us"]+src["duration_us"] > dst["start_us"] + .001:
            continue
        dst["deps"].append(src["id"])
        linked.append(target)
        if dst["stream"] != lane and src["stream"] == lane:
            for k in copies[dst["stream"]]:
                copy = nodes[k]
                if copy["start_us"] >= dst["start_us"]:
                    last = max(last,copy["start_us"]+copy["duration_us"])
                    break
    nodes = [n for n in nodes if n["start_us"] <= last]
    ids = {n["id"] for n in nodes}
    if capture is not None:
        capture.update(origin=str(origin),nodes=nodes)
    return nodes, dict(scope="single_rank_graph", graph_replays=len(starts),
                       matched_kernels=matched, event_edges=len(ids.intersection(linked)),
                       event_waits=sum(k in ids for k,_ in pending),
                       graph_joins=len(waits), cross_rank=False)

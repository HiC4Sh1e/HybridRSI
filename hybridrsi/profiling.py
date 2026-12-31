"""Live and offline Ascend hardware evidence. Inclusive timings are not critical path."""
import csv
from collections import defaultdict
from decimal import Decimal, DecimalException
import math
import re
from pathlib import Path


# CANN exports vary by chip and metric set. Keep original units for bandwidth.
def _counter(field, raw):
    name = field.lower().strip().replace(" ", "_")
    if not re.search(r"^ai[cv]_(read|write)_main_memory_datas\(kb\)$|^(aic_mac|aiv_vec|ai[cv]_mte[123]|ai[cv]_scalar)_ratio$|"
                     r"^(?:ai[cv]_)?l2_?(?:cache)?.*(?:hit|miss).*(?:rate|ratio)|"
                     r"^(?:ai[cv]_)?(?:hbm|main_mem|gm_).*(?:bandwidth|bw|gb/s|gbps)", name):
        return None
    try:
        value = float(raw.strip().rstrip("%"))
    except (ValueError, AttributeError):
        return None
    ratio = "ratio" in name or "rate" in name
    if ratio and ("%" in name or raw.strip().endswith("%")):
        name, value = name.replace("(%)", "").rstrip("%"), value/100
    if not math.isfinite(value) or value < 0 or (ratio and value > 1):
        return None
    return name, value


def signals(counters):
    hints = []
    for key, value in counters.items():
        if "l2" in key and (("hit" in key and value < .5) or ("miss" in key and value > .5)):
            hints.append("low L2 reuse: compare memory traffic for the same shape")
        if "mte" in key and value >= .7:
            hints.append("high transfer activity: check bandwidth and compute overlap")
        if key in ("aic_mac_ratio", "aiv_vec_ratio") and value >= .7:
            hints.append("high compute activity: compare tiling and instruction mix")
    return sorted(set(hints))


def kernel_summary(path, limit=24, trace=None):
    """Duration-weighted ratios, except raw L2 counts pooled by accesses."""
    outputs = {}
    totals, counts = defaultdict(float), defaultdict(int)
    weights = defaultdict(lambda: defaultdict(float))
    sums = defaultdict(lambda: defaultdict(float))
    l2 = defaultdict(lambda: defaultdict(lambda: [0., 0.]))
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        prefixes = [f[:-4] for f in reader.fieldnames or ()
                    if re.fullmatch(r"ai[cv]_(read|write)_local_l2_hit", f)]
        for row in reader:
            name = (row.get("Name") or row.get("Op Name") or "").strip()
            rank = row.get("Device_id") or row.get("Device ID") or row.get("Device_id(physical)") or "unknown"
            us = float(row.get("Duration(us)") or row.get("Task Duration(us)") or "nan")
            if not name or not math.isfinite(us) or us < 0:
                raise ValueError("invalid msprof kernel data")
            key = rank, name, row.get("Input Shapes"), row.get("Input Data Types")
            shape = row.get("Output Shapes")
            if outputs.setdefault(key,shape)!=shape:
                outputs[key] = None
            if trace is not None and len(trace) <= 500000:
                trace.append((key, row.get("Stream ID") or row.get("Stream_id") or row.get("Stream Id"),
                              row.get("Start Time(us)") or row.get("Task Start Time(us)"), us))
            totals[key] += us
            counts[key] += 1
            for prefix in prefixes:
                try:
                    hit = float(row.get(prefix+"_hit"))
                    miss = float(row.get(prefix+"_miss"))
                except (TypeError, ValueError):
                    continue
                if us and hit >= 0 and miss >= 0 and math.isfinite(hit+miss) and hit+miss:
                    label = prefix+"_hit_ratio"
                    pair = l2[key][label]
                    pair[0] += hit
                    pair[1] += hit+miss
                    weights[key][label] += us
            for field, raw in row.items():
                metric = _counter(field or "", raw)
                if metric and us:
                    label, value = metric
                    sums[key][label] += value if label.endswith("_datas(kb)") else value * us
                    weights[key][label] += us
    result = []
    ordered = sorted(totals,key=totals.get,reverse=True)
    selected = ordered[:limit]
    if limit==24 and any("fp4_chain" in k[1] for k in selected):
        selected += [k for k in ordered[limit:] if re.search("copy|cast|memcpy|gather|transpose|layout",k[1],re.I)][:4]
    for k in selected:
        metrics = {m: v if m.endswith("_datas(kb)") else v/weights[k][m] for m, v in sums[k].items()}
        metrics.update({m: hits/total for m, (hits,total) in l2[k].items()})
        result.append(dict(kind="kernel_sum_us", device=k[0], name=k[1], value=totals[k],
                           shape=k[2], dtype=k[3], output_shape=outputs[k], calls=counts[k], counters=metrics,
                           coverage={m: w/totals[k] for m, w in weights[k].items()},
                           hypotheses=signals(metrics), communication="hccl" in k[1].lower() or k[1].lower().startswith("hcom_")))
    return result


def device_model(path, offset=0, tokens=1, *, expected_replays=None, capture=None):
    """Prefer a correlated replay window and retain the CSV estimate as fallback."""
    from .opportunity import simulate
    trace = []
    rows = kernel_summary(path, trace=trace)
    result = dict(rows=rows)
    if not trace or len(trace)>500000 or any(not s or not t for _,s,t,_ in trace):
        return dict(result, timeline_status="missing_stream_time_or_over_limit")
    lookup = {(r["device"],r["name"],r["shape"],r["dtype"]):offset+i for i,r in enumerate(rows)}
    # Background nodes remain fixed, never offer them as a target.
    background = offset+len(rows)
    try:
        # Epoch microseconds can have a float spacing of 0.25 us. Preserve
        # sub-microsecond stream boundaries until after removing the epoch.
        starts = [Decimal(t.strip()) for _, _, t, _ in trace]
        if not all(t.is_finite() for t in starts):
            raise ValueError("nonfinite start time")
        origin = min(starts)
        events = [dict(id=i, site=lookup.get(k,background), rank=k[0], stream=s,
                       start_us=float(starts[i]-origin), duration_us=d)
                  for i,(k,s,t,d) in enumerate(trace) if d]
        model = None
        view = Path(path).with_name("trace_view.json")
        if view.is_file() and len({k[0] for k,_,_,_ in trace}) == 1:
            from .replay_trace import replay_graph
            try:
                keys = [(s,starts[i],lookup.get(k,background)) for i,(k,s,_,_) in enumerate(trace)]
                graph, coverage = replay_graph(view, keys, background,capture)
                if expected_replays is not None and coverage["graph_replays"] != expected_replays:
                    raise ValueError("unexpected graph replay count")
                model = simulate(graph, tokens)
                if capture is not None and offset:
                    capture["nodes"] = [dict(n,site=n["site"]-offset) for n in graph]
                model["coverage"] = coverage
            except (ValueError, KeyError, TypeError, OSError, AttributeError, DecimalException, OverflowError) as exc:
                result["dependency_error"] = str(exc)[:180]
        if view.is_file() and len({k[0] for k,_,_,_ in trace}) == 8 and any("fp4_chain" in k[1] for k,_,_,_ in trace):
            from .chain_graph import connect
            try:
                linked, metadata = connect(view, events, origin, trace, expected_replays)
                model = simulate(linked, tokens)
                for edge in model["graph"]["edges"]:
                    if edge["kind"]=="explicit":
                        edge["kind"]="conditional_host_sync" if edge["cross_rank"] else "inferred_notify"
                from .causal7 import shared,evidence
                groups,_=evidence(view.with_name('ascend_pytorch_profiler.db'))
                metadata['coupled']=shared(groups,tokens,[('shared',metadata['common_us']/len(groups)*0.1)])
                metadata['coupled']['scenario']='reduce mean common interval by 10% per step, capped'
                model["coverage"] = metadata
                model["dependencies"] = "stream_order+validated_temporal_hypothesis"
                if capture is not None:
                    capture.update(nodes=linked, coverage=metadata)
            except (ValueError, KeyError, IndexError, TypeError, DecimalException, OSError) as exc:
                result["dependency_error"] = str(exc)[:180]
        if model is None:
            model = simulate(events, tokens)
        from .routes import remap
        remap(model,background=background)
        model["scenarios"] = [p for p in model["scenarios"] if background not in p["sites"]]
        model["sites"].pop(background, None)
        model["joint"] = [p for p in model["joint"] if background not in p["sites"]]
        result.update(model=model, timeline_status="graph_estimate" if "coverage" in model else "stream_estimate")
    except (ValueError, OverflowError, DecimalException) as exc:
        reason = "invalid decimal timestamp" if isinstance(exc, DecimalException) else str(exc)
        result.update(timeline_status="unusable_timestamps", timeline_error=reason)
    return result


def start_probe(folder, metric):
    from torch_npu import profiler as api
    config = api._ExperimentalConfig(profiler_level=api.ProfilerLevel.Level2,
                                     aic_metrics=getattr(api.AiCMetrics, metric))
    probe = api.profile(activities=[api.ProfilerActivity.NPU], experimental_config=config,
                        on_trace_ready=api.tensorboard_trace_handler(str(folder)))
    probe.start()
    return probe


def finish_probe(probe, folder, tokens=1, *, expected_replays=None, capture=None):
    probe.stop()
    files = list(folder.rglob("kernel_details.csv"))
    if not files:
        files = list(folder.rglob("op_summary*.csv"))
    if len(files) != 1:
        return dict(status="missing_or_ambiguous_export", rows=[])
    data = device_model(files[0], tokens=tokens, expected_replays=expected_replays,capture=capture)
    return dict(status="measured" if any(r["counters"] for r in data["rows"]) else "no_counters",
                **data, path=str(files[0]))


def attach(profile, out, scope, consumed=None):
    # A new report may only use evidence explicitly bound to its baseline and workload.
    root = Path(out) / "msprof" / profile["head"]
    path = root / "kernel_details.csv"
    if not path.exists():
        path = root / "op_summary.csv"
    if path.is_file():
        import json
        meta = json.loads(path.with_suffix(".json").read_text(encoding="utf8"))
        if meta["head"] != profile["head"] or meta["scope"] != scope:
            raise ValueError("msprof trace belongs to another baseline")
        from hashlib import sha256
        digest = sha256()
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
        checksum = digest.hexdigest()
        evidence_hash = sha256(path.with_suffix(".json").read_bytes())
        view = path.with_name("trace_view.json")
        if view.is_file() and view.stat().st_size <= 64 << 20:
            with view.open("rb") as stream:
                while block := stream.read(1024 * 1024):
                    evidence_hash.update(block)
        evidence = (profile["head"], checksum, evidence_hash.hexdigest())
        if consumed is not None and evidence in consumed:
            return profile
        offset = len(profile["hotspots"])
        data = device_model(path, offset, meta.get("tokens", 1))
        profile["hotspots"].extend(data.pop("rows"))
        if "timeline" in meta:
            if any(type(e["site"]) is not int or not 0 <= e["site"] < len(profile["hotspots"])-offset
                   for e in meta["timeline"]):
                raise ValueError("invalid timeline kernel index")
            profile["timeline_unit"] = "us/window"
            profile["timeline"] = [dict(e, site=e["site"]+offset) for e in meta["timeline"]]
            profile["timeline_tokens"] = meta.get("tokens",1)
        if "tokens" in meta and ("timeline" in meta or not profile.get("hardware",{}).get("model")):
            profile["timeline_unit"] = "us/token"
        if not profile.get("hardware",{}).get("model"):
            profile.setdefault("hardware",{}).update(data)
        if "timeline" in meta:
            profile.setdefault("hardware",{})["timeline_status"] = "explicit"
            profile["hardware"].pop("timeline_error", None)
            profile["hardware"].pop("dependency_error", None)
        for i, work in meta.get("work",{}).items():
            h = profile["hotspots"][offset+int(i)]
            if h["name"] != work["name"] or int(i)<0:
                raise ValueError("workload and kernel mismatch")
            h.update({k:work[k] for k in ("bytes","flops","work_id","reference_us","work_ratio","input_digest","fused","stages") if k in work})
        if "calibration" in meta:
            profile["calibration"] = meta["calibration"]
        profile["msprof_sha256"] = checksum
        if consumed is not None:
            consumed.add(evidence)
        profile["msprof"] = str(path)
    return profile


def rank_exports(folder, devices, tokens):
    """Join per-device exports from one native capture in explicit logical rank order."""
    from .distributed_trace import merge
    devices = [str(d) for d in devices]
    if len(set(devices))!=len(devices) or len(devices)<2:
        raise ValueError("need distinct devices in rank order")
    paths = list(folder.rglob("kernel_details.csv")) or list(folder.rglob("op_summary*.csv"))
    if len(paths)!=len(devices):
        raise ValueError("expected one export per rank")
    parts = {}
    for path in paths:
        part = {}
        data = device_model(path,tokens=tokens,capture=part)
        ids = {r["device"] for r in data["rows"]}
        if len(ids)!=1 or not ids.issubset(devices) or data.get("timeline_status")!="graph_estimate":
            raise ValueError("need a correlated graph per configured device")
        rank = devices.index(ids.pop())
        if rank in parts:
            raise ValueError("duplicate device export")
        part.update(rank=rank,tokens=tokens,rows=data["rows"],path=str(path),
                    coverage=data["model"]["coverage"])
        parts[rank] = part
    ordered = [parts[i] for i in range(len(devices))]
    slow = max(range(len(devices)),key=lambda i:max(n["start_us"]+n["duration_us"] for n in parts[i]["nodes"]))
    return dict(rows=parts[slow]["rows"],model=merge(ordered,slow,tokens),probe_rank=slow,
                status="multi_rank_estimate",paths=[p["path"] for p in ordered])

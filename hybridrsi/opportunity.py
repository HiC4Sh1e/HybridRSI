"""Profile facts for WHERE. Never infer stream order from inclusive eager times."""
from collections import defaultdict
from itertools import combinations
import json
import math
import os
from pathlib import Path
import re
from statistics import median

from . import routes
from .experiment import _digest, _write


def positive(x):
    return type(x) in (float, int) and math.isfinite(x) and x > 0


def simulate(events, tokens=1):
    """Fixed residual gaps, ordered streams and explicit finish-to-start edges."""
    if not positive(tokens) or not events:
        raise ValueError("invalid timeline window")
    nodes, tails, groups = {}, {}, defaultdict(float)
    if any(type(e["start_us"]) not in (float,int) or not math.isfinite(e["start_us"]) for e in events):
        raise ValueError("invalid timeline timestamp")
    base = min(e["start_us"] for e in events)
    for e in sorted(events, key=lambda x: (x["start_us"], x["duration_us"] != 0)):
        key, site, us = e["id"], e["site"], e["duration_us"]
        start = e["start_us"] - base
        stream = (e.get("rank", 0), e["stream"])
        deps = set(e.get("deps", []))
        if stream in tails:
            deps.add(tails[stream])
        if (key in nodes or not deps.issubset(nodes) or not (positive(us) or (us == 0 and e.get("marker") is True))
                or not math.isfinite(start) or type(site) is not int or site < 0):
            raise ValueError("invalid timeline node or dependency")
        gap = start - max((nodes[d]["end"] for d in deps), default=0.)
        if gap < -0.001:
            raise ValueError("overlapping ordered events")
        nodes[key] = dict(site=site, us=us, end=start+us, gap=max(0., gap), deps=deps,
                          stream=stream, explicit=set(e.get("deps", [])))
        groups[site] += us
        tails[stream] = key
    finish = max(n["end"] for n in nodes.values())
    slack = defaultdict(lambda: finish)
    latest = defaultdict(lambda: finish)
    for k, n in reversed(nodes.items()):
        slack[n["site"]] = min(slack[n["site"]], max(0., latest[k]-n["end"]))
        for d in n["deps"]:
            latest[d] = min(latest[d], latest[k]-n["us"]-n["gap"])

    # Compile the common one-parent case once for large device traces.
    order = {k:i for i,k in enumerate(nodes)}
    schedule = []
    for n in nodes.values():
        parents = [order[d] for d in n["deps"]]
        schedule.append((parents[0] if len(parents)==1 else parents,
                         n["site"], n["gap"]+n["us"], n["us"]))

    def gain(targets, reduction):
        end = []
        for deps, site, cost, us in schedule:
            ready = end[deps] if type(deps) is int else max((end[d] for d in deps), default=0.)
            end.append(ready + cost - (us*reduction if site in targets else 0))
        return max(0., round((finish-max(end))/tokens, 8))

    # Ungrouped work stays in the graph even when the target budget is exhausted.
    sites = sorted(groups, key=lambda s: (slack[s], -groups[s]))[:32]
    singles = {s: dict(path_us=0., exposed_us=gain({s},1.), slack_us=slack[s], total_us=groups[s],
                       savings_us=[gain({s}, r) for r in (.1, .3, .5)]) for s in sites}
    pairs, scenarios = [], []
    fleet = sorted({e["site"] for e in events if e.get("tp_chain") and e["site"] in singles})
    candidates = list(dict.fromkeys(fleet+sites))[:12]
    for a, b in combinations(candidates, 2):
        joint = gain({a, b}, .3)
        extra = joint-singles[a]["savings_us"][1]-singles[b]["savings_us"][1]
        scenarios.append(dict(sites=[a,b], savings_us=joint, synergy_us=extra))
        if extra > 1e-6:
            pairs.append(dict(sites=[a, b], savings_us=joint, synergy_us=extra))
    collective = dict(sites=fleet,savings_us=[gain(set(fleet),r) for r in (.1,.3,.5)],
                      exposed_us=gain(set(fleet),1.)) if fleet else None
    return dict(collective=collective, graph=routes.graph(nodes,singles,tokens), scenarios=scenarios, window_us=finish, tokens=tokens, reductions=[.1,.3,.5], sites=singles,
                joint=sorted(pairs, key=lambda x: -x["synergy_us"]),
                fixed_idle_us=sum(n["gap"] for n in nodes.values()),
                dependencies="streams+explicit" if any(e.get("deps") for e in events) else "streams_only")


def duration(h):
    if h.get("kind", "").endswith("_us"):
        return h.get("value")
    if positive(h.get("self_ms")):
        return 1000*h["self_ms"]
    if positive(h.get("ms")):
        return 1000*h["ms"]
    if h.get("kind") == "python_self_ms":
        return h["value"]*1000
    return h.get("duration_us")


def identity(h):
    """Logical site. Rank and invocation count describe a sample, not the implementation."""
    return _digest({k:h.get(k) for k in ("kind","name","site","shape","dtype",
                                        "file","line","method","work_id")})


def context_key(h, profile, scope):
    workload = profile.get("workload") or {}
    if isinstance(workload,dict):
        workload = {k:v for k,v in workload.items() if k not in ("tokens","rounds","output_digest","checked_tokens")}
    return _digest([identity(h),scope,workload])


def analyze(profile, out, scope):
    spots = profile["hotspots"]
    timeline = profile.pop("timeline", None)
    model = profile.get("hardware", {}).pop("model", None)
    if timeline:
        if any(type(e["site"]) is not int or not 0 <= e["site"] < len(spots) for e in timeline):
            raise ValueError("timeline refers to unknown site")
        model = simulate(timeline, profile.get("timeline_tokens", 1))
    if model and any(int(i) >= len(spots) for i in model["sites"]):
        raise ValueError("timeline refers to unknown site")
    model = model or {}
    # Persist only scoped, comparable samples. Hardware calibration is independent of head.
    root = Path(os.getenv("RSI_MEMORY") or out.parent / "experience") / "performance"
    path = root / (_digest(scope) + ".json")
    refs = json.loads(path.read_text(encoding="utf8")) if scope and path.exists() else {}
    caps = {}
    if scope and scope.get("device"):
        hw = root / ("hardware-" + _digest([scope["device"], scope.get("topology"),
                                            scope.get("environment"),scope.get("calibration_id")]) + ".json")
        if profile.get("calibration"):
            _write(hw, profile["calibration"])
        if hw.exists():
            caps = json.loads(hw.read_text(encoding="utf8"))
    peers = defaultdict(list)
    for h in spots:
        if positive(duration(h)) and (h.get("work_id") or h.get("kind") == "layer_us"):
            peers[h.get("work_id","layer_us")].append(duration(h))
    workload = profile.get("workload")
    length = workload.get("length") if isinstance(workload,dict) else None
    scale = {}
    can_scale = type(length) is int and length>0 and scope and scope.get("model")
    if can_scale:
        family = {k:v for k,v in scope.items() if k != "workload"}
        family.update(head=profile["head"], prefix=workload.get("prefix_hit_rate"))
        scale_path = root / ("scaling-" + _digest(family) + ".json")
        if scale_path.exists():
            scale = json.loads(scale_path.read_text(encoding="utf8"))
    targets = []
    for i, h in enumerate(spots):
        t = duration(h)
        node = model.get("sites", {}).get(i) or model.get("sites", {}).get(str(i))
        fact = dict(site=i, key=context_key(h,profile,scope), operator_id=identity(h),
                    observation_id=_digest([h,profile.get("head"),i]),
                    duration_us=t, simulation=node, signals=[])
        targets.append(fact)
        if not positive(t):
            continue
        if re.search("cast|copy|transpos|contiguous|memcpy|layout|gather|convert",
                     str(h.get("name") or h.get("method") or h.get("site")), re.I):
            fact["signals"].append("verify redundant movement from producer and consumer")
        if h.get("kind") in ("site_us", "layer_us") and profile.get("ranks"):
            xs = [r[h["kind"]].get(h["site"]) for r in profile["ranks"]]
            if all(map(positive, xs)):
                fact.update(rank_gap_us=max(xs)-median(xs), slow_rank=xs.index(max(xs)))
        group = peers[h.get("work_id","layer_us")]
        if len(group)>1 and (h.get("work_id") or h.get("kind") == "layer_us"):
            fact["peer_gap_us"] = max(0., t-median(group))
        from .roofline import estimate
        fact.update(estimate(h,caps,t))
        if fact.get("roofline_us",0)>t:
            fact["signals"].append("inconsistent capacity or work estimate")
        key = fact["key"]
        # A change in count should not look like a faster kernel.
        ref_key = _digest([key,h.get("calls")])
        if ref_key in refs:
            fact["historical_gap_us"] = max(0., t-refs[ref_key])
        refs[ref_key] = min(t, refs.get(ref_key,t))
        if can_scale and h.get("kind") == "layer_us":
            family_rows = scale.setdefault(fact["operator_id"],{})
            fact["scaling"] = [dict(length=int(n), time_ratio=t/v, length_ratio=length/int(n))
                               for n,v in family_rows.items() if int(n)!=length][-4:]
            from .scaling import ratios
            current = ratios(profile,h)
            if current:
                fact["scaling"] = current
            family_rows[str(int(length))] = t
        if h.get("scaling_samples"):
            fact["scaling"] = [dict(length=n,time_ratio=t/v,length_ratio=length/n,
                                    relative_to_linear=t/v*n/length)
                               for n,v in h["scaling_samples"] if positive(length) and positive(n)
                               and n!=length and positive(v)]
        if positive(h.get("reference_us")) and positive(h.get("work_ratio")):
            fact["scaling_excess_us"] = t-h["reference_us"]*h["work_ratio"]
    if scale:
        _write(scale_path, scale)
    if scope:
        _write(path, refs)
    profile["opportunities"] = dict(targets=targets, timeline=model or None,
        coverage=dict(simulated=sum(t["simulation"] is not None for t in targets),
                      roofline=sum("roofline_us" in t for t in targets),
                      rank_comparisons=sum("rank_gap_us" in t for t in targets),
                      historical=sum("historical_gap_us" in t for t in targets),
                      scaling=sum(bool(t.get("scaling")) for t in targets)),
        units=profile.get("timeline_unit", "us/window unless normalized by timeline_tokens"),
        calibration=bool(caps),capacities=caps)
    routes.annotate(profile["opportunities"],spots,profile.get("diagnostic_only",False))
    return profile


METRICS = ("Distributed","Scaling","PipeUtilization", "Memory", "L2Cache", "MemoryAccess")


def validate(v, profile):
    for item in profile.get("native_guidance",{}).get("queue",[]):
        decision = v.get("native_review",{})
        if not isinstance(decision,dict) or not isinstance(decision.get(item["target"]),str) or not decision[item["target"]].strip():
            raise ValueError("review or explain deferral of "+item["target"])
    required = v.get("requires",[])
    if not isinstance(required,list) or any(not isinstance(r,str) or r not in routes.PROBES for r in required):
        raise ValueError("invalid evidence route")
    if "joint" in required and "partner" not in v:
        raise ValueError("joint evidence requires partner")
    if "fused" in v and type(v["fused"]) is not bool:
        raise ValueError("invalid fused flag")
    for k in ("gain_us", "cost_s"):
        if k in v and not positive(v[k]):
            raise ValueError("invalid " + k)
    for key in ("mechanism","alternative","falsify"):
        if key in v and (not isinstance(v[key],str) or not 0 < len(v[key].strip()) <= 240):
            raise ValueError("invalid "+key)
    if "reduction" in v and not (positive(v["reduction"]) and v["reduction"] <= .5):
        raise ValueError("reduction must be a local fraction in (0, .5]")
    if "probe" in v and v["probe"] not in METRICS:
        raise ValueError("invalid probe")
    if "partner" in v:
        p = v["partner"]
        if type(p) is not int or p == v["site"] or not 0 <= p < len(profile["hotspots"]):
            raise ValueError("invalid joint target")


def rank(v, request):
    profile = request["profile"]
    facts = profile.get("opportunities", {})
    target = facts["targets"][v["site"]] if "targets" in facts else {}
    v["available_routes"] = target.get("routes",[])
    missing = [r for r in v.get("requires",[]) if r not in v["available_routes"]]
    if "partner" in v and "joint" in v.get("requires",[]) and "joint" not in missing:
        model = facts.get("timeline") or {}
        if not any(set(p["sites"]) == {v["site"],v["partner"]}
                   for p in model.get("scenarios",model.get("joint",[]))):
            missing.append("joint")
    if missing:
        v["missing_routes"] = missing
        v.setdefault("probe",routes.PROBES[missing[0]])
    v["target_key"] = target.get("key")
    partner = facts["targets"][v["partner"]]["key"] if "partner" in v and facts.get("targets") else None
    mechanism = v.get("mechanism",v["name"]).strip().casefold()
    targets = sorted([v["target_key"],partner]) if partner else [v["target_key"]]
    v["hypothesis"] = _digest([targets,mechanism])
    def matches(r):
        if r.get("hypothesis"):
            return r["hypothesis"] == v["hypothesis"]
        return (not partner and r.get("target_key") and r["target_key"] == v["target_key"]
                and r.get("strategy") == v["name"])
    history = request.get("history", [])
    rows = [r for r in request.get("experience", []) + history if matches(r)]
    recent = [r for r in history[-9:] if r.get("parent")==request.get("head") and matches(r)]
    # Do not let a near miss license an unbounded tuning sweep. Allow one
    # refinement per recent window when a correct edit reached confirmation.
    near = bool(recent and recent[-1].get("stage") in ("confirm","holdout")
                and recent[-1].get("feedback",{}).get("cause") in ("small_gain","uncertain")
                and not any(r.get("refinement") for r in recent))
    v["refinement"] = near and len(recent)>=3
    v["cooling"] = len(recent)>=3 and not near and not any(r["accepted"] for r in recent[-3:])
    costs = [r["cost_s"] for r in rows if positive(r.get("cost_s"))]
    cost = median(costs) if costs else v.get("cost_s")
    v["cost_samples"] = len(costs)
    model = facts.get("timeline") or {}
    node = target.get("simulation")
    joint = next((p for p in model.get("scenarios",model.get("joint", []))
                  if set(p["sites"]) == {v["site"], v.get("partner")}), None)
    if profile.get("diagnostic_only"):
        node = joint = None
    gain = v.get("gain_us")
    v["forecast_source"] = "analyst_only" if gain else "unknown"
    if node:
        v["dependency_scope"] = model.get("coverage", {}).get("scope",model.get("dependencies"))
    if joint or (node and "partner" not in v):
        # Interpolate measured-graph scenarios. Never sum two overlapping savings.
        reduction = v.get("reduction", .3)
        if joint:
            estimate = joint["savings_us"]
            reduction = .3
        else:
            samples = [(0.,0.),*zip((.1,.3,.5),node["savings_us"])]
            for (a,x),(b,y) in zip(samples,samples[1:]):
                if reduction <= b:
                    estimate = x + (y-x)*(reduction-a)/(b-a)
                    break
        v.update(simulated_gain_us=estimate, scenario_reduction=reduction)
        if profile.get("timeline_unit") in ("us/token","us/request"):
            if estimate > 0:
                gain = min(gain,estimate) if gain else estimate
                v["forecast_source"] = "bounded_by_timeline" if "gain_us" in v else "scenario"
            else:
                gain = None
                v.update(uncertain_overlap=True, needs_evidence=True)
                v.setdefault("probe","PipeUtilization")
        else:
            v["window_only"] = True
    elif "partner" in v:
        v.update(needs_evidence=True, unverified_joint=True)
        v.setdefault("probe","Distributed")
    if "headroom_us" in target:
        v["local_ceiling_us"] = target["headroom_us"]
    # A scenario is an opportunity, not a measured improvement. Calibrate with
    # comparable positive outcomes only; probability accounts for regressions.
    observed = [r["forecast"]["approximate_us"] for r in rows
                if (r["accepted"] or r.get("feedback",{}).get("cause")=="small_gain") and positive((r.get("forecast") or {}).get("approximate_us"))]
    if observed:
        gain = min(gain,median(observed)) if gain else median(observed)
        v["forecast_source"] += "+history"
    informative = [r for r in rows if r.get("feedback",{}).get("cause") not in
                   ("uncertain","inactive","unmeasured","provisional")]
    wins = sum(r["accepted"] or r.get("feedback",{}).get("cause")=="small_gain" for r in informative)
    probability = (wins+1)/(len(informative)+2)
    v.update(predicted_us=gain, predicted_cost_s=cost, probability=probability,
             roi=gain*probability/cost if cost and gain is not None else None)
    if "probe" in v:
        v["needs_evidence"] = True
    v["support"] = ("probe" if v.get("needs_evidence") else "history" if observed
                    else "timeline" if "simulated_gain_us" in v and not v.get("window_only")
                    else "estimate")


def skill(name):
    return (Path(__file__).parent / "skills" / name / "SKILL.md").read_text(encoding="utf8")


def how(v, hotspots=()):
    site = v["evidence"]
    targets = [site]
    if "partner" in v and hotspots:
        targets.append(hotspots[v["partner"]])
    # Dispatch names observed in DS41, including mangled C++ symbols.
    fused = v.get("fused") or any(
        h.get("fused") or re.search(
            r"fused|fusion|mx_mega_tp8|ag_indexed_layer_|ag_kernel_normal_",
            str(h.get("name") or h.get("method") or h.get("site")), re.I)
        for h in targets)
    names = ["optimization-hypothesis","failure-attribution"]
    if "scaling" in v.get("requires",[]):
        names.append("scaling-optimization")
    if fused:
        names.append("fused-kernel-analysis")
    if "partner" in v or site.get("communication") or v["role"] == "communication":
        names.append("communication-analysis")
    elif v["role"] == "runtime" or site.get("kind") == "python_self_ms":
        names.append("runtime-probe")
    elif not fused:
        names.append("ascend-kernel-analysis")
    return {name: skill(name) for name in [*names, "optimization-review"]}

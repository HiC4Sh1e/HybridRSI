"""Replay mixed TP8 captures and produce source-linked CodingAgent evidence."""
import argparse
import json
from pathlib import Path
import re
from statistics import median
from .profiling import device_model
from .opportunity import analyze
from .report import publish
from .native_a3 import breakdown

FIELDS = [f"{unit}_{op}_main_memory_datas(kb)" for unit in ("aic","aiv") for op in ("read","write")]
STAGES = ("entry_wait","row_and_sync","index_chain","query_barrier","bank_cube_wait","inverse","score_and_exit")


def project(samples):
    basic = breakdown([[r[:568] for r in pair] for pair in samples])
    rows = []
    for sweep in range(2):
        data = [pair[sweep] for pair in samples if any(pair[sweep])]
        if not data:
            continue
        for i in range(40):
            values = [r[i*8+4]-r[i*8+3] for r in data]
            item = dict(descriptor=i,sweep=sweep,median_ticks=median(values),samples=len(values))
            if all(len(r) in (888,1368) for r in data):
                segments = []
                flags = set()
                for r in data:
                    sub = r[568+i*8:576+i*8]
                    if not sub[6] or not (sub[7]&8):
                        continue
                    stamps = [r[i*8+3],*sub[:6],r[i*8+4]]
                    if stamps!=sorted(stamps):
                        raise ValueError("non-monotonic project probe")
                    segments.append([b-a for a,b in zip(stamps,stamps[1:])])
                    flags.add(tuple(sub[6:]))
                if len(flags)==1 and len(segments)==len(values):
                    item.update(signature=list(flags.pop()),substage_ticks=dict(zip(STAGES,map(median,zip(*segments)))))
            rows.append(item)
    for row in rows:
        refs = [v["median_ticks"] for v in rows if v["sweep"]==row["sweep"] and v!=row
                and v.get("signature")==row.get("signature") and v["median_ticks"]>0]
        if refs:
            row.update(peer_ratio=row["median_ticks"]/median(refs), peers=len(refs))
    return dict(basic,project_next=rows,comparability="match ratio and flags when available, lane zero includes waits")


def movement(h):
    if not all(h.get("coverage",{}).get(k,0)>=.999999 for k in FIELDS):
        return None
    return round(sum(h["counters"][k] for k in FIELDS)*1024)


def dense(h):
    if not re.match(r"aclnn(?:Matmul|Mm)_MatMul",h["name"]) or h["dtype"]!="DT_BF16;DT_BF16":
        return None
    match = re.fullmatch(r"(\d+),(\d+);(\d+),(\d+)",str(h["shape"]).strip('" '))
    if match:
        m,k,a,b = map(int,match.groups())
        out = str(h.get("output_shape")).strip('" ')
        if (b==k and out==f"{m},{a}") or (a==k and out==f"{m},{b}"):
            return 2*m*k*int(out.split(",")[1])*h["calls"]


def sweep_evidence(samples,commits=None):
    """Only the native 6+2 K7 ABI. Never turn diagnostic ticks into TPOT savings."""
    if commits is not None and (len(samples)!=len(commits) or any(type(n)!=int or not 1<=n<=8 for n in commits)):
        raise ValueError("invalid K7 commit alignment")
    cost=tail=unused=count=skips=0
    for i,(a,b) in enumerate(samples):
        if not a[327]>a[0]>0 or (any(b) and not b[327]>b[0]>0):
            raise ValueError("incomplete K7 trace")
        cost+=a[327]-a[0]
        if any(b):
            count+=1
            tail+=b[327]-b[0]
            if commits is not None and commits[i]<=6:
                unused+=b[327]-b[0]
                skips+=1
        elif commits is not None and commits[i]>6:
            raise ValueError("commit exceeds live rows")
    return dict(steps=len(samples),sweeps=len(samples)+count,tail_steps=count,
                live_rows=[6,2],physical_rows_per_tile=6,tail_tick_fraction=tail/(cost+tail),
                unused_tail_steps=skips if commits is not None else None,
                unused_tick_fraction=unused/(cost+tail) if commits is not None else None,
                scope="leader lane 0 incl waits, excludes inter-launch gaps, not predicted TPOT")


def enrich(profile, inventory, samples=None):
    profile["inventory"] = inventory
    for h in profile["hotspots"]:
        if "fp4_chain" in h["name"]:
            h["fused"]=True
        size = movement(h)
        if size and h["value"]>0:
            h.update(bytes=size, traffic_basis="AIC+AIV main memory KB x 1024, read+write",
                     observed_gb_s=size/h["value"]/1000)
            if inventory.get("die_bytes_s"):
                h["memory_floor_us"]=size/inventory["die_bytes_s"]*1e6
            work = dense(h)
            if work:
                h.update(flops=work,work_basis="2MNK from input and output, BF16")
    if samples:
        if any(len(pair)!=2 or any(len(r) not in (568,888,1368) for r in pair) for pair in samples):
            raise ValueError("invalid probe size")
        profile["project_trace"]=project(samples)
        profile["sweep_evidence"]=sweep_evidence(samples,profile.get("trace_commits"))
    return profile


def advise(profile):
    facts = profile["opportunities"]
    timeline = facts.get("timeline") or {}
    coverage = timeline.get("coverage",{})
    spots = profile["hotspots"]
    chain = [(i,h) for i,h in enumerate(spots) if "fp4_chain" in h["name"]]
    if not chain:
        return
    ranks = {h["device"]:dict(site=i,bytes=h["bytes"],gb_s=h["observed_gb_s"],
                              memory_floor_us=h.get("memory_floor_us"),calls=h["calls"],
                              bytes_per_call=h["bytes"]/h["calls"],
                              **{op+"_bytes":round(sum(h["counters"][k] for k in FIELDS if op in k)*1024)
                                 for op in ("read","write")})
             for i,h in chain if h.get("bytes")}
    stages = profile.get("project_trace",{}).get("project_next",[])
    queue = []
    leader_site = None
    if stages and coverage.get("leader") in {h["device"] for i,h in chain}:
        peak = max(stages,key=lambda r:r["median_ticks"])
        leader_site=next((i for i,h in chain if h["device"]==coverage.get("leader")),None)
        if leader_site is not None:
            target=facts["targets"][leader_site]
            target.update(fusion=dict(status="lane0",peak=peak))
            if "fusion" not in target["routes"]:
                target["routes"].append("fusion")
                facts["routes"]["fusion"]["count"]+=1
                facts["routes"]["fusion"]["examples"].insert(0,leader_site)
        queue.append(dict(target="csrc/a3/target_mix.asc::project_next",evidence=peak,
            site=leader_site,
            action="compare matched ratio/flags and dominant substage, preserve causal mask and barriers"
                   if peak.get("substage_ticks") else "probe entry, row sync, ix_chain, query barriers, inverse and score before editing"))
        sub=peak.get("substage_ticks",{})
        if sub and max(sub,key=sub.get)=="index_chain":
            queue[-1].update(target="csrc/a3/index6.asc::ix_chain",caller="target_mix.asc::project_next",
                action="Separate ix_join and d[1] project6, score6, select6, bank6 and waits. Compare matched peers. Preserve mask and barriers. Lane zero includes waits.")
    if len(ranks)==8 and max(v["bytes"] for v in ranks.values())>1.1*median(v["bytes"] for v in ranks.values()) and len({v["calls"] for v in ranks.values()})==1:
        high = max(ranks,key=lambda r:ranks[r]["bytes"])
        ratio = ranks[high]["bytes"]/median(v["bytes"] for i,v in ranks.items() if i!=high)
        queue.append(dict(target="csrc/a3/mixed.asc::fp4_chain",site=ranks[high]["site"],
                          rank=high,traffic_over_median=ratio,
                          action="separate leader-only work, peer transfers and duplicate reads before changing sharding"))
    detail=profile.get('ix_evidence',{})
    if detail:
        barriers=detail.get('barriers')
        if barriers:
            timeline['tp_fence']=barriers
            for key in ('critical_path','related_path','virtual','joint'):
                facts['routes'][key]['tp_fence_epochs']=barriers['epochs']
        if detail.get('scale'):
            facts['routes']['scaling'].update(status='controlled_index_pick6',samples=detail['scale'])
        if detail.get('arithmetic'):
            facts['routes']['roofline']['fp4_chain_pmu']=detail['arithmetic']
        if detail.get('score_model'):
            facts['routes']['roofline']['index_score6']=detail['score_model']
        for task in queue:
            if task['target'].endswith('ix_chain'):
                peak=task['evidence']
                rows=[x for x in detail['rows'] if (x['pc'],x['sweep'])==(peak['descriptor'],peak['sweep'])]
                if rows:
                    task['ix']=max(rows,key=lambda x:x['n'])
                    ticks=task['ix']['ticks']
                    bottleneck=max(ticks,key=ticks.get)
                    task.update(dominant=bottleneck,action={
                        'select':'Measure mode 1 block maxima and stable top-k partitioning. Preserve last block, ties and masks.',
                        'score':'Reduce score scratch traffic, preserve rounding and synchronization.',
                        'bank':'Avoid duplicate picks reads and reuse identical IDs within a lane.'
                        }.get(bottleneck,'Inspect '+bottleneck+' and the producing lane before changing barriers.'))
            if task['target'].endswith('fp4_chain'):
                counters=detail.get('arithmetic',{}).get('ranks',{})
                if set(counters)==set(ranks) and all(counters[i]['calls']==v['calls'] for i,v in ranks.items()):
                    task['work_over_peer_median']={
                        unit:counters[high][unit]/median(v[unit] for i,v in counters.items() if i!=high)
                        for unit in ('cube','vector')}
                if high==coverage.get('leader') and task.get('work_over_peer_median',{}).get('cube',0)>1.1:
                    task.update(action='Separate leader-only Cube work from shared steps. Attribute bytes per stage before sharding. Do not treat the entire traffic delta as waste.')
                elif high==coverage.get('leader') and detail.get('rows'):
                    task.update(candidate='index_bank6_body',action='Test disjoint ID reads and row reuse. Verify with rank PMU before claiming traffic reduction.')
    sweep=profile.get("sweep_evidence",{})
    if sweep.get("tail_steps") and sweep.get("unused_tail_steps")!=0:
        queue.insert(0,dict(target="engine/a3_target40.py::run8",site=leader_site,evidence=sweep,
            reason="K7 suffix work must be checked against committed rows",
            action=("Collect per-step commits aligned with both sweeps before claiming redundant work."
                    if sweep.get("unused_tail_steps") is None else
                    "Gate the second 40-layer sweep on six matches and remaining budget >6. Check all tokens and commit lengths.")))
    for item in queue:
        item['conditional_shared_phase']=coverage.get('coupled')
        item['host_order_edges']=coverage.get('host_order_edges',0)
    for i,item in enumerate(queue):
        item["priority"]=i+1
        item.setdefault("reason","rank traffic outlier" if "traffic_over_median" in item else "source-localized critical chain")
    for key in ("critical_path","related_path","virtual","joint"):
        if not coverage.get("complete_causal_graph") and facts["routes"][key]["count"]:
            facts["routes"][key]["status"]="conditional"
    if ranks:
        for rank,r in ranks.items():
            target=facts["targets"][r["site"]]
            target["traffic"]=r
            target["roofline_limit"]="need dtype-specific work and matching compute ceiling"
        facts["routes"]["roofline"]["traffic_sites"]=[v["site"] for v in ranks.values()]
    if ranks and not facts["routes"]["roofline"]["count"]:
        facts["routes"]["roofline"].update(status="memory_only",examples=[v["site"] for v in ranks.values()][:3])
    if profile.get("scaling_contrast") and not facts["routes"]["scaling"]["count"]:
        c=profile["scaling_contrast"]
        for rank,row in c["ranks"].items():
            facts["targets"][ranks[rank]["site"]]["scaling_observation"]=row
        facts["routes"]["scaling"].update(status="contrast_only",observations=len(c["ranks"]),diagnostic=c["lengths"])
    if stages and leader_site is not None:
        facts["routes"]["fusion"].update(status="lane0_substages" if any("substage_ticks" in x for x in stages) else "lane0_stages")
    profile["native_guidance"]=dict(queue=queue,ix={k:v for k,v in detail.items() if k!='rows'},trial_module="hybridrsi.native_trial",
        scaling_contrast=profile.get("scaling_contrast"),rank_traffic=ranks,collective=timeline.get("collective"),
        constraints={k:v["status"] for k,v in facts["routes"].items() if v["status"]!="available"},
        evidence_limits=coverage,remaining=[k for k,v in facts["routes"].items() if v["status"] in ("memory_only","missing")],
        policy="Inspect queue before Python edits. Require source rationale or defer reason. Native changes use isolated cold build, exact tokens+commits, clean paired TPOT and rollback.")


def contrast(p,q):
    """A different AgentX prompt is diagnostic only, never a controlled scaling curve."""
    def per_step(x):
        return {h["device"]:dict(us=h["value"]/h["calls"],bytes=h["bytes"]/h["calls"],steps=h["calls"])
                for h in x["hotspots"] if "fp4_chain" in h["name"] and h.get("bytes") and h["calls"]>0}
    a,b=per_step(p),per_step(q)
    lengths=[x["workload"]["length"] for x in (p,q)]
    if a.keys()!=b.keys() or len(a)!=8 or not lengths[0]>lengths[1]>0:
        raise ValueError("unmatched comparison")
    return dict(lengths=lengths,scope="different prompts and commits, per chain invocation, no causal inference",
                ranks={r:dict(long=a[r],short=b[r],time_ratio=a[r]["us"]/b[r]["us"],
                              bytes_ratio=a[r]["bytes"]/b[r]["bytes"]) for r in a})


def replay(root,out,inventory,calibration=None):
    out.mkdir(parents=True,exist_ok=True)
    files=sorted(root.glob("profile-*.json"))
    if (root/"raw.json").is_file():
        files.append(root/"raw.json")
    if not files:
        raise ValueError("missing native profiles")
    for file in files:
        p=json.loads(file.read_text())
        f=Path(p["hardware"]["path"])
        f=root.joinpath(*f.parts[f.parts.index(root.name)+1:])
        diag=json.loads((root/"captures"/Path(p["diag"]["path"]).name).read_text())
        if diag.get("head",p["head"])!=p["head"]:
            raise ValueError("probe belongs to another revision")
        samples=diag["ticks"]
        cap={}
        hw=device_model(f,tokens=p["workload"]["tokens"],expected_replays=len(samples),capture=cap)
        q=dict(head=p["head"],revision=file.stem,workload=p["workload"],metric=p["metric"],
               measured_tpot_ms=p["measured_tpot_ms"],timeline_unit="us/token",calibration=calibration,
               hardware=hw,hotspots=hw.pop("rows"),source=str(file))
        q["capture_scope"]=diag.get("scope",{})
        if len(samples[0][0]) in (888,1368):
            q["measurement_scope"]="instrumented diagnostic, not acceptance TPOT"
        if "trace_commits" in diag: q["trace_commits"]=diag["trace_commits"]
        enrich(q,inventory,samples)
        if file.name=="raw.json" and (root/"contrast.json").exists():
            q["scaling_contrast"]=contrast(q,json.loads((root/"contrast.json").read_text()))
        if file.name=="raw.json" and (root/"modes.json").exists() and len(samples[0][0])==1368:
            from .ix_detail import attach
            attach(q,root,samples)
        scope=dict(device=inventory["product"],topology=inventory["memory_mb"],environment=str(root.resolve()),
                   calibration_id=str(calibration))
        analyze(q,out,scope)
        publish(out,q,scope,"TPOT",[],[],dict(native_trial="cold"))
        if cap:
            import gzip
            with gzip.open(out/"profiles"/file.stem/"dependencies.json.gz","wt") as dst:
                json.dump(cap,dst)
        print(file.stem,hw.get("timeline_status"),q["opportunities"]["coverage"], q.get("native_guidance",{}).get("collective"),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for name in ("root","out","inventory"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--calibration",type=Path)
    a=parser.parse_args()
    replay(a.root,a.out,json.loads(a.inventory.read_text()),json.loads(a.calibration.read_text()) if a.calibration else None)

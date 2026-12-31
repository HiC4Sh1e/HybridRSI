"""Resident native K7 adapter and offline replay of synchronized A3 traces."""
import argparse
from contextlib import contextmanager, nullcontext
import json
from pathlib import Path
import time
from uuid import uuid4

from . import profiling
from .coder import coding_agent
from .evolution import evolve, Reject
from .evolve41 import load_version
from .opportunity import analyze, positive
from .report import publish


@contextmanager
def intercept(obj,name,fn):
    had = name in vars(obj)
    original = getattr(obj,name)
    setattr(obj,name,fn)
    try:
        yield
    finally:
        if had:
            setattr(obj,name,original)
        else:
            delattr(obj,name)


def breakdown(samples):
    """Native plan40 lane zero. Last descriptor has no middle stages."""
    stages, layers, sweeps = [0]*7, [0]*41, [0]*2
    for sample in samples:
        if len(sample)!=2:
            raise ValueError("need both sweeps")
        for j,row in enumerate(sample):
            if len(row)!=568 or any(type(v) is not int or v<0 for v in row):
                raise ValueError("invalid K7 ticks")
            for i in range(41):
                t = row[8*i:8*i+8]
                if i==40:
                    t[2:6] = [t[1]]*4
                for k,(a,b) in enumerate(zip(t,t[1:])):
                    if b<a:
                        raise ValueError("non-monotonic K7 ticks")
                    stages[k] += b-a
                    layers[i] += b-a
                    sweeps[j] += b-a
    total = sum(stages)
    if not total:
        raise ValueError("empty K7 ticks")
    def share(xs):
        return [v/total for v in xs]
    return dict(unit="lane0 tick fraction", samples=len(samples), stage=share(stages),
                descriptor=share(layers), sweep=share(sweeps), peak_descriptor=layers.index(max(layers)))


def replay(path, out):
    data = json.loads(path.read_text())
    spots = [dict(name=n,kind="sync_self_us",value=0.,calls=0,fused=n=="direct_launch")
             for n in data["names"]]
    for e in data["events"]:
        if type(e["site"]) is not int or not 0 <= e["site"] < len(spots):
            raise ValueError("unknown trace site")
        h = spots[e["site"]]
        h["value"] += e["duration_us"]
        h["calls"] += 1
    profile = dict(head="unknown",revision=path.stem,hotspots=spots,timeline=data["events"],
        timeline_tokens=data["result"]["tokens"],diagnostic_only=True,
        timeline_unit="us/token synchronized diagnostic",instrumentation="host synchronization at method boundaries")
    report = analyze(profile,out,None)
    publish(out,report,None,{},[],[],dict(replay=True))
    return report


def plan40_ticks(model, test, extended=False):
    """Opt-in only for the K7 86x72 diagnostic ABI. Run separately from timed trials."""
    import torch
    if extended:
        import os, hashlib
        lib = Path("csrc/a3/build/libspec_a3.so").resolve()
        if (hashlib.sha256(lib.read_bytes()).hexdigest()!=os.environ.get("RSI_PROJECT_SHA256")
                or str(lib) not in Path("/proc/self/maps").read_text()):
            raise ValueError("missing or mismatched loaded diagnostic library")
    plan = model.plan40
    program = plan.programs[-1]
    if tuple(program.shape)!=(86,72) or program.dtype!=torch.int64:
        raise ValueError("unsupported plan40 ABI")
    slots = [program[i,63] for i in (40,83)]
    if any(slot.item()!=0 for slot in slots):
        raise ValueError("plan40 diagnostic slot busy")
    ticks = torch.zeros((2,(1368 if os.getenv("RSI_IX_DETAIL") else 888) if extended else 568),dtype=torch.long,device=program.device)
    original = model.verify_eight
    samples = []
    plan.trace_commits = []
    def launch(*args,**kwargs):
        # A graph launch can contain two sweeps, or two launches can form one step.
        ticks.zero_()
        result = original(*args,**kwargs)
        pair = ticks.cpu().tolist()
        if not pair[0][327]>pair[0][0]>0 or (any(pair[1]) and not pair[1][327]>pair[1][0]>0):
            raise ValueError("incomplete K7 sweep trace")
        if len(result)>6 and not any(pair[1]):
            raise ValueError("missing committed suffix")
        samples.append(pair)
        plan.trace_commits.append(len(result))
        return result
    try:
        for slot,row in zip(slots,ticks):
            slot.fill_(row.data_ptr()|(3 if extended else 1))
        with intercept(model,"verify_eight",launch):
            test(0)
    finally:
        for slot in slots:
            slot.zero_()
        torch.npu.synchronize()
    return samples


class Native:
    """test(index) must reset state and validate exact outputs AND commit sequence."""
    head = "default"
    required = {"bindings":1}
    capabilities = dict(tier="graph",resident=True, recapture=False)
    contract = ("Minimize clean TPOT in ms/committed token. Trusted cumulative HOT_METHODS mapping model paths to functions taking old,*args,**kwargs. "
                "For .asc edits use hybridrsi.native_trial outside this resident process. In HOT_METHODS only replace Python methods executed outside captured graphs. Preserve model state and validation. "
                "Use model-relative paths draft, journal8, plan40.run8, verify_eight, commit_native8, "
                "plan40.chain.direct_launch or bindings(model).")

    def __init__(self, model, hi, test, out, scope, tokens, calibration=None, enrich=None, lengths=None, plan40_kernel=None, rank_devices=None):
        if type(tokens) is not int or tokens<=0:
            raise ValueError("need measured decode token count")
        self.rank_devices = rank_devices
        self.plan40_kernel = plan40_kernel
        self.model, self.hi, self.test = model, hi, test
        self.out, self.scope, self.tokens = Path(out), scope, tokens
        self.calibration, self.enrich, self.lengths = calibration, enrich, lengths
        self.current = self.pending = None

    def bind(self, version, seen=None):
        if version is None:
            return nullcontext()
        sites, plan = version
        return sites.bind(plan.bindings,seen=seen)

    def profile(self):
        import os
        return self.probe(dict(probe="MemoryAccess" if os.getenv("RSI_A3_INVENTORY") else "PipeUtilization"))

    def probe(self, target):
        requested = target["probe"]
        metric = "PipeUtilization" if requested in ("Scaling","Distributed") else requested
        with self.bind(self.current):
            clean = self.test(0)
            hw = self.capture(metric,0)
            profile = dict(head=self.head,hotspots=hw.pop("rows"),hardware=hw,
                measured_tpot_ms=clean,metric="TPOT",timeline_unit="us/token",
                workload=dict(tokens=self.tokens,timing_scope="infer"),calibration=self.calibration)
            if self.lengths:
                profile["workload"]["length"] = self.lengths[0]
            if requested=="Scaling" and self.lengths:
                # Index 1 is reserved for validation. Use matched shorter screen cases only.
                for index,n in sorted(self.lengths.items()):
                    if index<2 or not 0<n<self.lengths[0]:
                        continue
                    other = self.capture(metric,index)
                    def key(h):
                        return h["device"],h["name"],h.get("dtype")
                    from collections import Counter
                    counts = Counter(key(h) for h in profile["hotspots"])
                    refs = {key(h):h for h in other["rows"]}
                    unique = Counter(key(h) for h in other["rows"])
                    for h in profile["hotspots"]:
                        k = key(h)
                        if counts[k]==unique[k]==1 and h["calls"]==refs[k]["calls"]:
                            h.setdefault("scaling_samples",[]).append((n,refs[k]["value"]))
            if self.plan40_kernel and requested=="PipeUtilization":
                matches = [h for h in profile["hotspots"] if h["name"]==self.plan40_kernel]
                if len(matches)==1:
                    from .experiment import _write
                    data = plan40_ticks(self.model,self.test)
                    stages = breakdown(data)
                    file = self.out/"captures"/(uuid4().hex+".json")
                    _write(file,dict(head=self.head,scope=self.scope,kernel=self.plan40_kernel,samples=data))
                    matches[0].update(fused=True,stages=dict(stages,source=str(file)))
                else:
                    hw["limitation"] = "missing or ambiguous plan40 kernel"
            if self.enrich:
                self.enrich(profile,target)
            elif (requested=="Distributed" and hw.get("status")!="multi_rank_estimate") or (requested=="Scaling" and not self.lengths):
                hw["limitation"] = "single profiler window only, no dedicated "+requested+" capture"
            if any("fp4_chain" in h["name"] for h in profile["hotspots"]):
                import os
                from .native_evidence import enrich
                from .a3_capacity import discover
                board = os.getenv("RSI_A3_INVENTORY")
                inventory = json.loads(Path(board).read_text()) if board else discover()
                profile["capture_scope"]=self.scope
                if os.getenv("RSI_PROJECT_SHA256"):
                    profile["measurement_scope"]="instrumented diagnostic, not acceptance TPOT"
                samples = None
                if tuple(self.model.plan40.programs[-1].shape)==(86,72):
                    from .experiment import _write
                    samples = plan40_ticks(self.model,self.test,bool(os.getenv("RSI_PROJECT_SHA256")))
                    file = self.out/"captures"/(uuid4().hex+".json")
                    profile["trace_commits"]=self.model.plan40.trace_commits
                    _write(file,dict(head=self.head,scope=self.scope,ticks=samples,trace_commits=profile["trace_commits"]))
                    profile["diag"]=dict(path=str(file))
                    expected=sum(1+int(any(b)) for a,b in samples) if getattr(self.model.plan40,'sweep_mode','full')!='full' else len(samples)
                    if expected!=hw.get("model",{}).get("coverage",{}).get("graph_replays",expected):
                        raise ValueError("probe replay count mismatch")
                enrich(profile,inventory,samples)
            return profile

    def capture(self,metric,index):
        folder = self.out/"captures"/uuid4().hex
        folder.mkdir(parents=True)
        original = self.hi.infer
        captures = []
        def capture(*args,**kwargs):
            handle = profiling.start_probe(folder,metric)
            try:
                return original(*args,**kwargs)
            finally:
                if self.rank_devices:
                    handle.stop()
                    captures.append(profiling.rank_exports(folder,self.rank_devices,self.tokens))
                else:
                    captures.append(profiling.finish_probe(handle,folder,self.tokens))
        with intercept(self.hi,"infer",capture):
            self.test(index)
        if len(captures)!=1 or not captures[0]["rows"]:
            raise RuntimeError("need one exported native infer window")
        return captures[0]

    def trial(self,body,path,row):
        self.pending = None
        row.update(stage="validation")
        try:
            candidate = load_version(body,self.model,path)
            results = []
            for case in (0,1):
                with self.bind(candidate):
                    self.test(case)
                samples = [[],[]]
                for arm in (0,1,1,0):
                    seen = set()
                    with self.bind((self.current,candidate)[arm],seen):
                        ms = self.test(case)
                    if not positive(ms):
                        raise Reject("invalid TPOT")
                    if arm and seen != set(candidate[0].catalog):
                        raise Reject("inactive hot method")
                    samples[arm].append(ms)
                a,b = samples
                results.append(dict(parent=a,candidate=b,gain=1-sum(b)/sum(a)))
            row.update(validation=dict(paired_cases=results,gain=min(r["gain"] for r in results)))
            if any(max(r["candidate"])>=min(r["parent"]) for r in results):
                raise Reject("min_gain")
            row.update(update=dict(tier="graph",witness=candidate[0].capture_calls))
            self.pending = candidate
        except (ValueError, AssertionError, TypeError, AttributeError) as exc:
            raise Reject(str(exc)) from exc

    def restore(self,head):
        if self.head!=head:
            raise RuntimeError("stale native parent")
        self.pending = None

    def commit(self,digest):
        if not self.pending or self.pending[0].revision!=digest:
            raise RuntimeError("stale native trial")
        self.current,self.pending,self.head = self.pending,None,digest


def run(model,hi,test,out,scope,*,tokens,rounds,seconds,provider="current",**kwargs):
    backend = Native(model,hi,test,out,scope,tokens,**kwargs)
    deadline = time.monotonic()+seconds
    def remaining():
        return max(0.,deadline-time.monotonic())
    agent = coding_agent(provider,out,remaining)
    if not agent.single:
        raise ValueError("native loop requires single agent")
    return evolve(backend,agent,out,rounds,remaining)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    traces = sorted(args.folder.glob("trace[0-9]*.json"))
    if not traces:
        parser.error("missing trace files")
    for path in traces:
        replay(path,args.out)
    ticks = args.folder/"native_ticks.json"
    if ticks.exists():
        # Legacy ticks have no head/revision. Never join them to a trace by proximity.
        from .experiment import _write
        _write(args.out/"unlinked_ticks.json",breakdown(json.loads(ticks.read_text())))

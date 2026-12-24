"""One resident TP8 replica. All ranks execute identical transactions."""
import time,copy
from contextlib import contextmanager
import torch
import numpy as np
from hybridinfer.ds41 import BASE,sync
from hybridinfer.ds41_runtime import controls,_Graph
from hybridinfer.ds41_multi_bench import flags,_agree
from .outer import LAYERS,Plan
clock=time.perf_counter

class Inner:
    def __init__(self,w):
        self.w=w
        self.e=w.engine
        self.cache={Plan().variants:"tp8"}
    @contextmanager
    def binding(self,plan,timers=None):
        e=self.e
        old=e.indexed_attn
        temp=copy.copy(old)
        variants=dict(zip(LAYERS,plan.variants))
        def wrap(fn,index):
            def run(*a,**kw):
                layer=a[index].layer
                prev=old.local_variant
                old.local_variant=variants.get(layer,0)
                if timers is not None:
                    start,end=timers[layer]
                    start.record(e.stream)
                try:
                    return fn(*a,**kw)
                finally:
                    if timers is not None:end.record(e.stream)
                    old.local_variant=prev
            return run
        temp.run_fused_hc=wrap(old.run_fused_hc,1)
        temp.run_standalone=wrap(old.run_standalone,0)
        e.indexed_attn=temp
        try:yield
        finally:e.indexed_attn=old
    @torch.inference_mode()
    def ensure(self,p):
        if p.variants in self.cache:return self.cache[p.variants]
        e=self.e
        name=p.key()
        # Seed at the prepared cursor. Never replay a base-position warmup over live prefix KV.
        with self.binding(p):
            self.w.reset(1,"tp8")
            e._graph_step_body()
            sync()
            self.w.reset(1,"tp8")
            sync()
            g=torch.npu.NPUGraph()
            with torch.npu.graph(g,stream=e.stream):e._graph_step_body()
            sync()
            e.reducer.check()
        self.w.graphs[1,name]=_Graph(e,g,e.g_out_pkt.view(1,10))
        self.cache[p.variants]=name
        return name
    def trim(self,keep):
        sync()
        for k,name in list(self.cache.items()):
            if name!="tp8" and k!=keep.variants:
                del self.w.graphs[1,name],self.cache[k]
    @torch.inference_mode()
    def sample(self,p,count):
        name=self.ensure(p)
        graph=self.w.reset(1,name)
        sync()
        data=[]
        dt=[]
        start=last=clock()
        for i in range(p.depth):graph.enqueue(i)
        for i in range(count):
            data.append(graph.read(i))
            now=clock()
            dt.append((now-last)*1000)
            last=now
            if i+p.depth<count:graph.enqueue(i+p.depth)
        self.e.reducer.check()
        return np.stack(data),dt
    def validate(self,pk,ref,n):
        return not _agree(self.e,bool(flags(pk,ref,BASE+n).any()))
    @torch.inference_mode()
    def profile(self,p,count):
        # Separate instrumented eager probe and clean graph timing.
        name=self.ensure(p)
        e=self.e
        def events():return [torch.npu.Event(enable_timing=True) for _ in range(2)]
        timings=[]
        for i in range(3):
            self.w.reset(1,name)
            sync()
            timers={k:events() for k in (*LAYERS,20)}
            start,end=events()
            with self.binding(p,timers):
                start.record(e.stream)
                e._graph_step_body()
                end.record(e.stream)
            sync()
            timings.append([start.elapsed_time(end)]+[timers[k][0].elapsed_time(timers[k][1]) for k in LAYERS])
        graph=self.w.reset(1,name)
        sync()
        a,b=events()
        a.record(e.stream)
        for _ in range(count):graph.graph.replay()
        b.record(e.stream)
        sync()
        device=a.elapsed_time(b)
        pk,dt=self.sample(p,count)
        ctrl=controls(pk)
        t=np.median(timings,axis=0)
        return dict(layer_us={str(k):float(x*1000) for k,x in zip(LAYERS,t[1:])},
            eager_probe_ms=float(t[0]),indexed_fraction=float(min(1,sum(t[1:])/max(.000001,t[0]))),
            graph_ms=device,graph_host_ms=sum(dt),host_fraction=max(0.,min(1.,1-device/sum(dt))),
            accept=float(ctrl[...,2].mean()/5),tpot_ms=sum(dt)/int(ctrl[...,1].sum()))

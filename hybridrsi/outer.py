"""Feedback-only search. Plan describes the DS41 ABI, not a priority list."""
from dataclasses import dataclass
import math
from statistics import median
from .sites import validate_name

LAYERS = (2, 8, 14, 24, 28, 32, 36)
VARIANTS = (0, 3, 2, 4, 5)  # stable tie order for previously unmeasured implementations


@dataclass(frozen=True)
class Plan:
    variants: tuple = (0,) * len(LAYERS)
    depth: int = 2
    bindings: tuple = ()

    def __post_init__(self):
        if (len(self.variants) != len(LAYERS) or any(v not in VARIANTS for v in self.variants)
                or self.depth not in (1, 2)):
            raise ValueError("unsupported binding")

        if tuple(sorted(dict(self.bindings).items())) != self.bindings:
            raise ValueError("unsorted or duplicate site")
        for site, key in self.bindings:
            validate_name(site)
            validate_name(key)

    @property
    def graph_key(self):
        return self.variants, self.bindings

    def key(self):
        return "".join(map(str, self.variants)) + "d" + str(self.depth) + "".join(
            f"+{k}={v}" for k, v in self.bindings)


class Search:
    def __init__(self, base=Plan()):
        self.best=base
        self.seen={base.key()}
        self.reward={}
        self.history=[]
    def propose(self,p):
        if not (math.isfinite(p["host_fraction"]) and 0<=p["host_fraction"]<=1):
            raise ValueError("invalid host measurement")
        costs=[p["layer_us"][str(i)] for i in LAYERS]
        if not all(math.isfinite(x) and x>=0 for x in costs) or sum(costs)<=0:
            raise ValueError("missing layer measurements")
        rank=sorted(range(7),key=lambda j:-costs[j])
        proposals={}
        def add(family,plan,impact,why):
            k=plan.key()
            if k in self.seen:return
            prior=self.reward.get(family,[])
            score=impact*(1+max(-.6,min(.6,10*median(prior))) if prior else 1)/(1+len(prior))**.5
            if k not in proposals or proposals[k][0]<score:
                proposals[k]=(score,family,plan,why)
        h=p["host_fraction"]
        add("pipeline",Plan(self.best.variants,3-self.best.depth),h+.02,
            "test host lookahead depth against measured graph-to-host gap")
        for group in [rank[:1],rank[:2],rank[:4],rank,rank[1:3],rank[-2:],list(range(3)),list(range(3,7))]:
            share=sum(costs[i] for i in group)/sum(costs)
            # Penalize wide changes when only a few layers dominate.
            impact=(1-h)*p["indexed_fraction"]*share/(len(group)**.55)
            for v,factor in [(3,1.),(2,.85),(4,.78),(5,.75),(0,.7)]:
                vs=tuple(v if i in group else x for i,x in enumerate(self.best.variants))
                add(("revert","unused","resident","rows","bracket","splitprobe")[v],
                    Plan(vs,self.best.depth),factor*impact,
                    "measured layer share %.3f, modify %s"%(share,[LAYERS[i] for i in group]))
        return max(proposals.values(),key=lambda x:x[0],default=None)
    def decide(self,proposal,accepted,gain):
        score,family,plan,why=proposal
        self.seen.add(plan.key())
        self.reward.setdefault(family,[]).append(gain if accepted else min(0,gain))
        self.history.append(dict(parent=self.best.key(),candidate=plan.key(),score=score,
                                 reason=why,family=family,accepted=accepted,gain=gain))
        if accepted:self.best=plan

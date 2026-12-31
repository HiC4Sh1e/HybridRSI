from .lookahead7 import Recycle
import torch
class Period( Recycle ):
    def bind(self,p):
        if not p or p[3]<16:return super().bind(p)
        minimum,penalty,cap,mode,bonus=p
        base=super().bind([1,1,7,5,2])
        def propose(prompt,out,block):
            b=base(prompt,out,block)
            s=out[-128:]
            if len(s)<6:return b
            if len(s)>=8:
                ns=[len(set(s[k::2][-10:])) for k in (0,1)]
                if min(ns)==1 and max(ns)>=3:return b
            raw=block.reshape(-1).tolist()
            cand=[]
            for lag in range(1,len(s)):
                length=min(48,len(s)-lag)
                eq=[s[-1-j]==s[-1-j-lag] for j in range(length)]
                if not eq[0] and mode in (16,18,20):continue
                v=(s[-lag:]*7)[:7]
                value=0
                peak=0
                for j,x in enumerate(eq):
                    value+=1 if x else -max(.25,penalty*.5)
                    if mode in (18,19) and j>=lag:break
                    peak=max(peak,value)
                if peak<minimum:continue
                match=sum(int(x==y)/(1+j) for j,(x,y) in enumerate(zip(v,raw[1:])))
                cand.append((peak+bonus*match*.5,-lag,v))
            if not cand:return b
            cand.sort(reverse=True)
            v=cand[0][2]
            if mode>=20:
                for i in range(7):
                    votes={}
                    for score,_,w in cand[:6]:
                        votes[w[i]]=votes.get(w[i],0)+2**(score-cand[0][0])
                    if mode==21:votes[raw[i+1]]=votes.get(raw[i+1],0)+.65
                    v[i]=max(votes,key=votes.get)
            ids=b.reshape(-1).tolist()
            if ids[1:1+cap]==v[:cap]:return b
            ids[1:1+cap]=v[:cap]
            return torch.tensor(ids,device=b.device,dtype=b.dtype).reshape_as(b)
        return propose

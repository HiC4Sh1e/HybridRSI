from .context7 import Context
import torch
class Align(Context):
    def bind(self,p):
        if not p or p[3]<28:return super().bind(p)
        minimum,gap,cap,mode,weight=p
        fallback=super().bind([2,1,5,26,0])
        def propose(prompt,out,block):
            base=fallback(prompt,out,block)
            s=out[-128:]
            if len(s)<6:return base
            if len(s)>=8:
                ns=[len(set(s[k::2][-10:])) for k in (0,1)]
                if min(ns)==1 and max(ns)>=3:return base
            raw=block.reshape(-1).tolist()
            ids=base.reshape(-1).tolist()
            # Local sequence alignment. Gaps model variable-length fields.
            h=s[-28:]
            prev=[0]*len(s)
            penalty=gap+1
            for t in h:
                row=[0]
                for j,u in enumerate(s[:-1]):
                    row.append(max(0,prev[j]+(2 if t==u else -2),prev[j+1]-penalty,row[j]-penalty))
                prev=row
            votes=[]
            for j in range(1,len(s)):
                if prev[j]<2*minimum:continue
                if mode%2==0 and s[j-1]!=s[-1]:continue
                seq=(s[j:]*7)[:7]
                agree=sum((x==y)/(k+1) for k,(x,y) in enumerate(zip(seq,raw[1:])))
                score=prev[j]+weight*agree
                if mode in (30,31):score+=min(7,len(s)-j)*.35
                if mode in (32,33):score+=sum(x==y for x,y in zip(seq,ids[1:]))*.5
                votes.append((score,j,seq))
            if not votes:return base
            seq=max(votes)[-1][:cap]
            if ids[1:1+len(seq)]==seq:return base
            ids[1:1+len(seq)]=seq
            return torch.tensor(ids,device=base.device,dtype=base.dtype).reshape_as(base)
        return propose

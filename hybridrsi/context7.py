from .period7 import Period
import torch
class Context(Period):
    def bind(self,p):
        if not p or p[3]<22:return super().bind(p)
        minimum,anchor,cap,mode,limit=p
        base=super().bind([1,1,7,5,2])
        def propose(prompt,out,block):
            b=base(prompt,out,block)
            if limit and len(out)>limit*16:return b
            raw=block.reshape(-1).tolist()
            ids=b.reshape(-1).tolist()
            if len(out)>=8:
                ns=[len(set(out[k::2][-10:])) for k in (0,1)]
                if min(ns)==1 and max(ns)>=3:return b
            # Freeze a high-confidence periodic prefix.
            s=out[-96:]
            if any(s[-n:]==s[-2*n:-n] for n in range(1,min(16,len(s)//2)+1) if n>=3):return b
            if mode in (22,24,26):
                hist=(prompt[-20:]+out)[-24:]
            else:hist=s[:]
            if mode in (24,25) and b is not block:return b
            if mode in (26,27):ids[1:1+anchor]=raw[1:1+anchor]
            hist+=ids[1:1+anchor]
            candidates=[]
            for seq,indices in ((prompt,self.index[id(prompt)].get(hist[-1],())[-128:]),(s,range(len(s)))):
                for i in indices:
                    if i+1>=len(seq) or seq[i]!=hist[-1]:continue
                    j=1
                    while j<min(len(hist),i+1,24) and seq[i-j]==hist[-1-j]:j+=1
                    if j>=minimum:
                        v=seq[i+1:i+8-anchor]
                        score=sum(x==y for x,y in zip(v,raw[1+anchor:]))
                        candidates.append((j,int(seq is s),score,i,v))
            if not candidates:return b
            v=max(candidates)[-1][:cap]
            ids[1+anchor:1+anchor+len(v)]=v
            return torch.tensor(ids,device=b.device,dtype=b.dtype).reshape_as(b)
        return propose

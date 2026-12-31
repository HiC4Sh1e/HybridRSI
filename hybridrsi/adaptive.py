"""Use only committed tokens for adaptive local draft selection."""
from .proposals import Lookup
from collections import Counter
import torch
class Adaptive(Lookup):
    def bind(self,params):
        if not params or params[3]<4:return super().bind(params)
        minimum,period_min,cap,mode,gate=params
        def propose(prompt,out,block):
            if len(out)<2:return block
            seq=out[-128:]
            raw=block.reshape(-1).tolist()
            assert len(raw)==8 and raw[0]==seq[-1]
            # Keep DSpark in lists with a repeated separator and changing values.
            even,odd=seq[-20::2],seq[-19::2]
            if len(seq)>=8:
                even,odd=seq[::2][-10:],seq[1::2][-10:]
                if gate and min(len(set(even)),len(set(odd)))==1 and max(len(set(even)),len(set(odd)))>=gate+1:
                    return block
            matches=[]
            for lag in range(1,len(seq)):
                n=0
                while n+lag<len(seq) and seq[-1-n]==seq[-1-lag-n]:n+=1
                if n:
                    v=(seq[-lag:]*7)[:7]
                    matches.append((n,lag,v))
            if not matches:return block
            n,lag,v=max(matches,key=lambda t:(t[0],-t[1]))
            if n>=max(1,period_min) and n>=lag//2 and lag<=12:
                result=v
            elif n>=minimum:
                result=v
                if mode==5:
                    result=max((w for m,l,w in matches if m==n),key=lambda w:sum(x==y for x,y in zip(w,raw[1:])))
                elif mode==6:
                    result=[]
                    ctx=seq[:]
                    for i in range(cap):
                        votes=Counter()
                        for j in range(1,len(seq)):
                            k=0
                            while k<min(32,j,len(ctx)) and seq[j-k-1]==ctx[-1-k]:k+=1
                            if k:votes[seq[j]]+=2**min(k,16)
                        if not votes:break
                        tok=votes.most_common(1)[0][0]
                        result.append(tok)
                        ctx.append(tok)
                elif mode==7:
                    result=max(matches,key=lambda t:2*t[0]+sum(a==b for a,b in zip(t[2],raw[1:])))[2]
            else:return block
            result=result[:cap]
            if raw[1:1+len(result)]==result:return block
            raw[1:1+len(result)]=result
            return torch.tensor(raw,device=block.device,dtype=block.dtype).reshape_as(block)
        return propose

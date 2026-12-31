"""Recycle speculative predictions only within a single invocation of generate."""
from .adaptive import Adaptive
import torch
class Recycle(Adaptive):
    def __init__(self,prompts,model):
        super().__init__(prompts)
        self.saved=None
        self.enabled=False
        original=model.commit_native8
        def capture(block,pred,pos,old,remaining):
            if self.enabled:self.saved=pred.reshape(-1).tolist()
            return original(block,pred,pos,old,remaining)
        model.commit_native8=capture
    def bind(self,params):
        self.saved=None
        self.enabled=bool(params and params[3]>=8)
        if not self.enabled:return super().bind(params)
        minimum,skip,cap,mode,threshold=params
        base=super().bind([1,1,7,5,2])
        def propose(prompt,out,block):
            if len(out)==1:
                self.saved=None
                self.last=1
            n=len(out)-self.last
            self.last=len(out)
            b=base(prompt,out,block)
            if not self.saved or not (1<=n<8):return b
            assert len(self.saved)==8 and self.saved[n-1]==out[-1]
            tail=self.saved[n:]
            ids=b.reshape(-1).tolist()
            if mode==9 and b is not block:return b
            if mode==10 and n>minimum:return b
            if mode==11 and n<minimum:return b
            if mode==12 and len(out)>=minimum*8:return b
            if mode==13 and n%2!=minimum%2:return b
            if mode==14:
                if len(out)<6:return b
                if min(len(set(out[-6::2])),len(set(out[-5::2])))!=1:return b
            if threshold and sum(a==v for a,v in zip(ids[1:],tail))<threshold:return b
            if mode==15:
                diff=next((i for i,t in enumerate(tail) if t!=ids[1+i]),len(tail))
                j=diff+skip
            else:j=skip
            replacement=tail[j:j+cap]
            if not replacement or ids[1+j:1+j+len(replacement)]==replacement:return b
            ids[1+j:1+j+len(replacement)]=replacement
            return torch.tensor(ids,device=b.device,dtype=b.dtype).reshape_as(b)
        return propose

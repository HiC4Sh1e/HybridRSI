"""Request-local prefix retrieval. Neither the reference nor earlier responses are inputs."""
from collections import defaultdict, Counter
import torch
class Lookup:
    def __init__(self,prompts):
        self.index={}
        for p in prompts:
            m=defaultdict(list)
            for j,t in enumerate(p):m[t].append(j)
            self.index[id(p)]=m
    def bind(self,params):
        if not params:return None
        minimum,anchor,cap,mode,scope=params
        def propose(prompt,out,block):
            raw=block.reshape(-1).tolist()
            assert len(raw)==8 and raw[0]==out[-1]
            hist=out+raw[1:1+anchor]
            options=[]
            if scope!=1:
                for j in self.index[id(prompt)].get(hist[-1],())[-192:]:
                    if j+1>=len(prompt):continue
                    n=1
                    while n<min(len(hist),j+1,24) and hist[-1-n]==prompt[j-n]:n+=1
                    if n>=minimum: options.append((n,prompt[j+1:j+8-anchor]))
            if scope!=2:
                for j in range(len(out)-1):
                    if out[j]!=hist[-1]:continue
                    n=1
                    while n<min(len(hist),j+1,24) and hist[-1-n]==out[j-n]:n+=1
                    if n>=minimum:
                        seq=out[j+1:]
                        options.append((n+(scope==3), (seq*7)[:7-anchor]))
            if not options:return block
            top=max(n for n,_ in options)
            seqs=[s for n,s in options if n==top]
            if mode==0: result=seqs[-1]
            elif mode==1: result=max(seqs,key=lambda s:sum(1 for a,b in zip(s,raw[1+anchor:]) if a==b))
            else:
                result=[]
                for _ in range(cap):
                    counts=Counter(s[len(result)] for s in seqs if len(s)>len(result) and s[:len(result)]==result)
                    if not counts:break
                    t,c=counts.most_common(1)[0]
                    if mode==3 and c<2:break
                    result.append(t)
            result=result[:cap]
            if not result or raw[anchor+1:anchor+1+len(result)]==result:return block
            raw[anchor+1:anchor+1+len(result)]=result
            return torch.tensor(raw,device=block.device,dtype=block.dtype).reshape_as(block)
        return propose

"""Select consecutive workload pairs by observed shared blocks, without original text."""
import sys,json,hashlib,itertools
from pathlib import Path
src=Path(sys.argv[1])
targets=[6144,16384,65536,131072,262144,524288]
choices={}
h=hashlib.sha256()
traces=rows=0
with src.open("rb") as f:
 for i,line in enumerate(f):
    h.update(line)
    trace=json.loads(line)
    traces+=1
    previous={}
    block=trace["block_size"]
    for group,item in enumerate(trace["requests"]):
     for turn,r in enumerate(item.get("requests",[item])):
        j=[group,turn]
        stream=group if "requests" in item else -1
        prev=previous.get(stream,[])
        rows+=1
        ids=r["hash_ids"]
        common=sum(1 for _ in itertools.takewhile(lambda p:p[0]==p[1],zip(prev,ids)))
        previous[stream]=ids
        n=r["in"]
        hit=min(n//block,common)*block
        if n>524288 or n<4096 or not hit or hit>=n or n-hit>4096 or r["out"]<64:continue
        k=min(targets,key=lambda t:abs(n-t)/t)
        if abs(n-k)>k*.12:continue
        key=(k,i%2)
        if key in choices and abs(choices[key]["n"]-k)<=abs(n-k):continue
        choices[key]=dict(target=k,split="screen" if i%2==0 else "holdout",trace=i,request=j,
            n=n,hit=hit,trace_output=r["out"],output=max(1024,r["out"]),block=block,hash_ids=ids)
expected=src.with_name("SHA256SUMS").read_text().split()[0]
if expected!=h.hexdigest():raise ValueError("wrong trace checksum")
summary=dict(sha256=expected,traces=traces,requests=rows,selected=len(choices))
print(summary)
for k,x in sorted(choices.items()):print(k,x["n"],x["hit"],x["output"])
Path("agentx.json").write_text(json.dumps(dict(**summary,cases=[choices[k] for k in sorted(choices)])))

import os
import hashlib, json
import statistics
import time

# Serialize independent K7 queues before loading any device weights.
if __name__ == "__main__":
    import fcntl
    lock = open(os.environ["RSI_DEVICE_LOCK"], "a")
    import subprocess
    print("waiting for shared K7 device lock",flush=True)
    fcntl.flock(lock, fcntl.LOCK_EX)
    for attempt in range(20):
        info=subprocess.check_output(["npu-smi","info"],text=True)
        rows=[line.split() for line in info.splitlines() if "0000:" in line]
        free={int(r[2]) for r in rows if r[6]=="0" and int(r[10].split("/")[0])<6000}
        if set(map(int,os.environ["ASCEND_RT_VISIBLE_DEVICES"].split(",")))<=free:
            print("K7 acquired group idle",flush=True)
            break
        time.sleep(1)
    else:raise RuntimeError("busy")

import torch
from engine import a3_stream as stream


def prepare(model, args, ids):
    if args.draft_width != 7 or not args.draft_cache or args.serial_verify:
        raise ValueError("use --dspark --draft-width 7 --draft-cache without --serial-verify")
    rounds = int(os.getenv("K7_ROUNDS", "5"))
    if not ids or rounds < 1 or args.tokens < 2 or len(ids)+args.tokens+7 > model.cfg.max_seq_len:
        raise ValueError("check prompt, rounds, --tokens and A3_CONTEXT")
    print("K7 devices",os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),flush=True)
    model.start = time.monotonic()
    chunk=int(os.getenv("A3_PREFILL_CHUNK","512"))
    key=(ids,args.model,model.cfg.max_seq_len,chunk,os.getenv("K7_BATCH_PREFILL"),args.fast_draft,args.fp4_moe)
    cache=os.getenv("K7_CACHE")
    if cache:
        cache=os.path.join(cache,hashlib.sha256(json.dumps(key).encode()).hexdigest()+".pt")
    if cache and os.path.isfile(cache):
        anchor,h,r,history,bank,tails=torch.load(cache,map_location="cpu",weights_only=True)
        from engine.backbone import _rope_table
        if ("rope",False) not in model.shared:
            model.shared[("rope",False)]=_rope_table(model.cfg,False,model.rings.device)
        for i,(ring,kv,_) in model.state.items():
            model.state[i]=(ring,kv,None)
        model.rings.copy_(r)
        model.hash.history.copy_(history)
        model.bank.copy_(bank)
        for i,t in tails.items():
            model.state[i]=(*model.state[i][:2],t.npu())
        seed=anchor,h.npu()
    else:
        anchor=stream.prefill_chunks(model,ids,chunk)
        seed=anchor,model.taps[:,-model.cfg.window_size:].clone()
        if cache:
            tails={i:v[2].cpu() for i,v in model.state.items() if v[2] is not None}
            torch.save((anchor,seed[1].cpu(),model.rings.cpu(),model.hash.history.cpu(),
                        model.bank.cpu(),tails),cache+".tmp")
            os.replace(cache+".tmp",cache)
    print("prefix ready",len(ids),anchor,flush=True)
    rings, history = model.rings.clone(), model.hash.history.clone()
    # Compressed entries after the prefix are overwritten before use.
    state = {i:(r, kv, None if tail is None else tail.clone())
             for i,(r,kv,tail) in model.state.items()}
    return seed,state,history,rings,json.load(open(cache+".129.1.json")),model.bank.cpu().clone()

from pathlib import Path
from hybridinfer.backends.tpot41 import TPOT41Backend


d=Path(os.environ["K7_RESULTS"])
clock=time.monotonic
def benchmark(model,args,ids):
    prompts=[ids,json.load(open(d/'ax1229/ax1.json'))]
    data=[prepare(model,args,p) for p in prompts]
    class Runtime:
        world,start_pos,stop_pos=8,0,81920
        def generate_stream(self,ids,*,max_new_tokens):
            stats={}
            yield stream.generate(model,args,ids,seed=self.seed,metrics=stats),True,stats
    rt=Runtime()
    hi=TPOT41Backend(rt)
    cases=[]
    def test(i):
        rt.seed,state,history,rings,ref,bank=data[i]
        model.rings.copy_(rings)
        model.hash.history.copy_(history)
        model.bank.copy_(bank)
        model.state=dict(state)
        torch.npu.synchronize()
        r=hi.infer(dict(token_ids=prompts[i],max_new_tokens=129))
        s=r["stats"]
        ok=[r["token_ids"],s["commits"]]==ref
        print(time.strftime('%T'),i,s['ms'],ok,len(s['commits']),flush=True)
        if not ok: raise ValueError("reference mismatch")
        cases.append(dict(tpot_ms=s["ms"],token_ids=r["token_ids"],commits=s["commits"],reference_ok=ok,
                          prompt_digest=hashlib.sha256(json.dumps(prompts[i]).encode()).hexdigest()))
    for i in (0,1,0,1):
        test(i)
    lib=Path("csrc/a3/build/libspec_a3.so").resolve()
    if str(lib) not in Path("/proc/self/maps").read_text():
        raise RuntimeError("local library not mapped")
    record=dict(loaded_sha256=hashlib.sha256(lib.read_bytes()).hexdigest(),cases=cases[-2:])
    Path(os.environ["RSI_OUTPUT"]).write_text(json.dumps(record))

if __name__=="__main__":
    stream.main(benchmark)

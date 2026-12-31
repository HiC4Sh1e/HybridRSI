"""Validate host-mediated step boundaries. Never infer device barriers from overlap."""
import sqlite3
from contextlib import closing

def evidence(db):
    if not db.is_file(): raise ValueError('missing CANN database')
    try:
        with closing(sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True)) as c:
            rows=c.execute("""select t.deviceId,t.streamId,t.connectionId,t.startNs,t.endNs,a.startNs,a.endNs,a.globalTid,t.globalTaskId from task t join compute_task_info i using(globalTaskId) join string_ids s on s.id=i.name join cann_api a using(connectionId) where s.value like '%fp4_chain%' order by a.startNs""").fetchall()
            sync=c.execute("""select a.globalTid,a.startNs,a.endNs,a.connectionId from cann_api a join string_ids s on s.id=a.name where s.value='aclrtSynchronizeStream'""").fetchall()
    except sqlite3.Error as e: raise ValueError(str(e)) from e
    if not rows or len(rows)%8 or len({r[2] for r in rows})!=len(rows) or len({r[7] for r in rows})!=1:
        raise ValueError('ambiguous launch IDs/thread')
    groups=[rows[i:i+8] for i in range(0,len(rows),8)]
    proof=[]
    for i,g in enumerate(groups):
        if len({x[0] for x in g})!=8 or [x[0] for x in g]!=[x[0] for x in groups[0]] or any(x[4]<x[5] for x in g):
            raise ValueError((i,[(x[0],x[3]-x[5]) for x in g]))
        a=g[-1]
        if i+1<len(groups):
            candidates=[s for s in sync if s[0]==a[7] and a[6]<=s[1]<=a[4]<=s[2]<=groups[i+1][0][5]]
            if len(candidates)!=1:raise ValueError('ambiguous synchronization at '+str(i))
            proof.append(dict(source=a[2],sync=candidates[0][3],thread=a[7],targets=[x[2] for x in groups[i+1][:-1]]))
    return groups,proof

def shared(groups,tokens,changes):
    # A phase may have multiple correlated witnesses. Count its reduction once.
    per={}
    for phase,us in changes:
        if not 0<=us<float('inf'):raise ValueError('invalid intervention')
        per[phase]=max(per.get(phase,0),us)
    spans=[(min(x[4] for x in g)-max(x[3] for x in g))/1000 for g in groups]
    if min(spans)<=0:raise ValueError('no common interval')
    return dict(common_us_token=sum(spans)/tokens, predicted_us_token=sum(min(s,sum(per.values())) for s in spans)/tokens,
                assumption='shared serial phase only; fixed launch gaps; excludes peer spin and unmeasured overlap')

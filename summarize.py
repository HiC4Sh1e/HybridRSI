"""Read the append-only campaign evidence, including partially complete runs."""
import json,sys,statistics
from pathlib import Path
from collections import Counter
def summarize(path):
    events=[]
    for line in Path(path).read_text().splitlines():
        try:events.append(json.loads(line))
        except json.JSONDecodeError:raise ValueError("partial event, snapshot again")
    def rows(name):return [e for e in events if e["event"]==name]
    elapsed=max(0,events[-1]["time"]-events[0]["time"]) if events else 0
    switches=rows("switch")
    output={"elapsed_since_ready_s":elapsed,"counts":dict(Counter(e["event"] for e in events)),
        "tested":len(rows("decision")),"directions":dict(Counter(e["family"] for e in rows("decision"))),
        "trials_per_hour":3600*len(rows("decision"))/elapsed if elapsed else None,
        "switch_and_witness_ms":statistics.median(s["seconds"] for s in switches)*1000 if switches else None,
        "screen_passed":sum(e["accepted"] for e in rows("decision")),"cases":[]}
    for c in rows("case"):
        def get(event):return [x for x in rows(event) if x.get("tag")==c["tag"]]
        a=get("prefill")
        b=get("request")
        g=[x for x in get("gate") if x["stage"]=="final"]
        final=g[-1]["verdict"]["cases"][0] if g else None
        baseline=[x["tpot"] for x in get("sample") if x["stage"]=="AA"]
        baseline_only = (len(b) == 1 and b[0].get("baseline_only") is True) or (
            len(b) == 2 and b[0].get("plan") == b[1].get("plan"))
        complete = (len(b) == 2 or baseline_only) and all(r["match"] for r in b) and not get("reject_full")
        comparable = (complete and not baseline_only and all(r.get("plan") for r in b)
                      and b[0]["tokens_s"] > 0)
        output["cases"].append(dict(tag=c["tag"],n=c["n"],hit=c["hit"],prefix_hit=c["hit"]/c["n"],
            prefill=a,baseline_tpot_ms=statistics.mean(baseline) if baseline else None,
            final_ab=final,request=b,complete=complete,baseline_only=baseline_only,
            request_speedup=b[1]["tokens_s"]/b[0]["tokens_s"] if comparable else None))
    return output
if __name__=="__main__":print(json.dumps(summarize(sys.argv[1]),indent=2))

"""Cold native trial. Supply a trusted runner that emits one JSON record per process."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from statistics import mean
from .experiment import _write
from .opportunity import positive

LIB = Path("csrc/a3/build/libspec_a3.so")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def exports(path):
    lines = subprocess.check_output(["nm","-D","--defined-only",str(path)],text=True)
    return {r.split()[-1] for r in lines.splitlines() if " T " in r}


def compare(rows):
    if len(rows)!=4 or any(len(r)!=2 for r in rows):
        raise ValueError("require ABBA on two cases")
    results=[]
    for col in zip(*rows):
        for r in col:
            if not positive(r["tpot_ms"]) or not r["token_ids"] or not r["commits"] or r["reference_ok"] is not True:
                raise ValueError("invalid reference or TPOT")
            if any(r[k]!=col[0][k] for k in ("token_ids","commits","prompt_digest")):
                raise ValueError("output or workload mismatch")
        a,b=[col[i]["tpot_ms"] for i in (0,3)],[col[i]["tpot_ms"] for i in (1,2)]
        results.append(dict(parent=a,candidate=b,gain=1-mean(b)/mean(a),saved_us=1000*(mean(a)-mean(b)),
                            separated=max(b)<min(a)))
    if rows[0][0]["prompt_digest"]==rows[0][1]["prompt_digest"]:
        raise ValueError("duplicate validation case")
    return dict(cases=results,eligible=all(r["separated"] for r in results))


def feedback(report,record):
    if any(record[key]!=report[key] for key in ("head","revision")):
        raise ValueError("stale feedback")
    guidance=report["native_guidance"]
    selected=next(row for row in guidance["queue"] if row["target"]==record["target"])
    outcome=("failed" if record.get("error") or not record.get("baseline_intact") else
             "build_only" if not record.get("cases") else "review" if record["eligible"] else "rejected")
    return dict(selected=selected,trial=record,outcome=outcome,next_action={
        "failed":"Inspect failure before retrying", "build_only":"No speed claim. Collect matching diagnostic or clean ABBA",
        "review":"Repeat independently before promotion", "rejected":"Revisit cause and compare predicted and measured savings"}[outcome])


def trial(root,out,report,patch,target,runner=None,predicted_us=None):
    root,out=root.resolve(),out.resolve()
    queue=report["native_guidance"]["queue"]
    if target not in [r["target"] for r in queue]:
        raise ValueError("unattributed native change")
    out.mkdir(parents=True,exist_ok=False)
    before=digest(root/LIB)
    record=dict(revision=report["revision"],head=report["head"],target=target,baseline=before,
                patch=digest(patch),eligible=False)
    try:
        for arm in ("A","B"):
            for folder in ("csrc","engine","hybridinfer","3rdparty"):
                shutil.copytree(root/folder,out/arm/folder)
        b=out/"B"
        def apply(*args):
            return subprocess.check_output(["git","apply",*args,str(patch.resolve())],cwd=b,text=True,env=dict(os.environ,GIT_CEILING_DIRECTORIES=str(out)))
        apply("--check")
        files=[r.split("\t")[-1] for r in apply("--numstat").splitlines()]
        if target.split("::")[0] not in files or any(not f.startswith("csrc/a3/") or not f.endswith(".asc") for f in files):
            raise ValueError("patch must address selected native source")
        apply()
        subprocess.run(["bash","csrc/a3/build.sh"],cwd=b,env=dict(os.environ,KERNEL_ONLY="1"),check=True)
        record["candidate"]=digest(b/LIB)
        symbols=exports(root/LIB)
        if not symbols or symbols!=exports(b/LIB) or record["candidate"]==before:
            raise ValueError("export mismatch or unchanged library")
        record["exports_checked"]=len(symbols)
        if runner:
            rows=[]
            for arm in "ABBA":
                cwd=out/arm
                raw=subprocess.check_output([str(runner.resolve())],cwd=cwd,text=True)
                row=json.loads(raw)
                if row["loaded_sha256"]!=digest(cwd/LIB):
                    raise ValueError("wrong loaded library")
                rows.append(row["cases"])
                _write(out/("run%d.json"%len(rows)),row)
            record.update(compare(rows))
            if predicted_us is not None:
                record.update(prediction_us=predicted_us,residual_us=record["cases"][0]["saved_us"]-predicted_us)
    except Exception as exc:
        record["error"]=str(exc)
        raise
    finally:
        record["baseline_intact"]=digest(root/LIB)==before
        if not record["baseline_intact"]:
            record["eligible"]=False
        _write(out/"trial.json",record)
        _write(out/"agent_feedback.json",feedback(report,record))
    return record


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    for key in ("root","out","report","patch"):
        parser.add_argument(key,type=Path)
    parser.add_argument("target")
    parser.add_argument("--runner",type=Path)
    parser.add_argument("--predicted-us",type=float)
    args=parser.parse_args()
    args.report=json.loads(args.report.read_text())
    print(trial(**vars(args)))

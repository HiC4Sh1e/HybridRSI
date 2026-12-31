"""One live CodingAgent conversation per evolve run. No nested model invocation."""
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time
from uuid import uuid4

from .experiment import _write
from .timing import active_timer

PHASES = ("read", "write", "compile", "tool_wait")


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def current(folder, remaining):
    root = Path(folder)

    def respond(q):
        target = root / (q["id"] + ".json")
        task = root / "task.json"
        _write(task, dict(q, remaining_seconds=max(0, remaining())))
        marker = root / (q["id"] + ".phase")
        timer = active_timer.get()
        phase = None
        try:
            with ExitStack() as stack:
                while remaining() > 0 and not (root / "stop").exists():
                    if target.is_file():
                        return load(target)
                    if timer:
                        current_phase = load(marker) if marker.exists() else None
                        if current_phase in PHASES and current_phase != phase:
                            stack.close()
                            phase = current_phase
                            stack.enter_context(timer.measure(q["action"] + "_" + phase))
                    time.sleep(.2)
                return {"stop": True}
        finally:
            marker.unlink(missing_ok=True)
            task.unlink(missing_ok=True)
    return respond


def pending(root):
    path = root / "task.json"
    # Windows may report access denied briefly while an answered task
    # is being unlinked. Never hide persistent permission failures.
    for attempt in range(8):
        try:
            q = load(path)
            break
        except FileNotFoundError:
            return None
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(.01*(attempt+1))
    if (root / (q["id"] + ".json")).exists() or (root / "stop").exists():
        return None
    return q


def submit(root, key, answer):
    from .council import ROLES
    q = pending(root)
    if not q or q["id"] != key:
        raise ValueError("stale or answered request")
    if not isinstance(answer, dict):
        raise ValueError("expected an object")
    for k, expected in (("head", q["head"]), ("revision", q["profile"]["revision"])):
        if answer.get(k, expected) != expected:
            raise ValueError("stale " + k)
        answer[k] = expected
    if not answer.get("stop"):
        if q["action"] == "analyze":
            from .opportunity import validate
            if (set(answer) - set(q["response"]) - {"head", "revision", "tokens_used"} or
                    type(answer.get("site")) is not int or
                    not 0 <= answer["site"] < len(q["profile"]["hotspots"])):
                raise ValueError("select a measured site without code")
            for field in ("name","why","mechanism","alternative","falsify"):
                if not isinstance(answer.get(field),str) or not answer[field].strip():
                    raise ValueError("missing " + field)
            validate(answer, q["profile"])
        elif q["action"] == "review":
            if set(answer) - {"head", "revision", "votes", "choose", "reason", "tokens_used"}:
                raise ValueError("review cannot submit edits")
            votes = answer.get("votes")
            if not isinstance(votes, dict) or set(votes) != set(ROLES):
                raise ValueError("review each role or explicitly abstain")
            for v in votes.values():
                if not isinstance(v, dict) or set(v) - {"native_review","stop","site","confidence","why","name","probe","partner","gain_us","cost_s","requires","fused","mechanism","alternative","falsify","reduction"}:
                    raise ValueError("analysis accepts attribution only")
                if v.get("stop"):
                    if not isinstance(v.get("why"),str) or not v["why"].strip():
                        raise ValueError("each abstaining reviewer must explain why")
                    continue
                if (type(v.get("site")) is not int or not 0 <= v["site"] < len(q["profile"]["hotspots"])
                        or not isinstance(v.get("why"), str) or not v["why"].strip()
                        or not isinstance(v.get("name"), str) or not 0 < len(v["name"].strip()) <= 80
                        or type(v.get("confidence")) not in (int,float) or not 0 <= v["confidence"] <= 1):
                    raise ValueError("invalid review evidence")
                if not all(isinstance(v.get(k),str) and v[k].strip()
                           for k in ("mechanism","alternative","falsify")):
                    raise ValueError("state mechanism, alternative and falsify for each proposal")
                from .opportunity import validate
                validate(v, q["profile"])
            if "choose" in answer and (answer["choose"] not in ROLES or
                    votes[answer["choose"]].get("stop") or not str(answer.get("reason") or "").strip()):
                raise ValueError("choose a supported role and explain why")
        elif "probe" in answer:
            from .opportunity import METRICS
            if (not q.get("how_probe_available") or answer["probe"] not in (*METRICS,"KernelStages","Roofline")
                    or not isinstance(answer.get("why"),str) or not answer["why"].strip()
                    or (answer["probe"]=="Roofline" and not isinstance(answer.get("work"),dict))
                    or (answer["probe"]=="KernelStages" and not isinstance(answer.get("source"),str))):
                raise ValueError("invalid HOW probe")
        elif (not isinstance(answer.get("why"), str) or not answer["why"].strip()
              or (not answer.get("reprofile") and not answer.get("probe") and not isinstance(answer.get("source"), str))):
            raise ValueError("explain the edit or resampling request")
    # Atomic no-clobber publication even with concurrent submitters.
    tmp = root / (uuid4().hex + ".reply")
    _write(tmp, answer)
    try:
        os.link(tmp, root / (key + ".json"))
    finally:
        tmp.unlink(missing_ok=True)
    return dict(submitted=key, action=q["action"])


def commands(sub):
    for name in ("watch", "status", "stop", "submit", "inspect", "phase"):
        p = sub.add_parser(name, help=name + " a current-session evolve run")
        p.add_argument("run", type=Path)
        if name == "phase":
            p.add_argument("id")
            p.add_argument("phase", choices=PHASES)
        if name == "inspect":
            p.add_argument("--site", type=int)
            p.add_argument("--capture", help="inspect a saved profiling revision after the run")
        if name == "watch":
            p.add_argument("--timeout", type=float, default=30)
        if name == "submit":
            p.add_argument("id")
            group = p.add_mutually_exclusive_group(required=True)
            group.add_argument("--reply", type=Path)
            group.add_argument("--source", type=Path)
            group.add_argument("--reprofile", action="store_true")
            p.add_argument("--why")
            p.add_argument("--combine", action="append", default=[])
            p.add_argument("--changed-layer", type=int, action="append", default=[])


def command(args):
    root = args.run.resolve(strict=True)
    if args.action == "phase":
        q = pending(root)
        if not q or q["id"] != args.id or args.phase not in PHASES:
            raise ValueError("invalid or stale phase")
        _write(root / (q["id"] + ".phase"), args.phase)
        return dict(id=args.id, phase=args.phase)
    if args.action == "inspect":
        if getattr(args, "capture", None):
            from uuid import UUID
            revision = UUID(args.capture).hex
            folder = root / "profiles" / revision
            if args.site is None:
                return load(folder/"agent_context.json")
            q = dict(id=None, profile=load(folder/"performance_report.json"))
        else:
            q = pending(root)
        if not q:
            raise ValueError("no open task")
        if args.site is None:
            return q
        report = q["profile"]
        if "report_path" in report:
            report = load(Path(report["report_path"]))
        sites = report["hotspots"]
        if not 0 <= args.site < len(sites):
            raise ValueError("unknown site")
        site = sites[args.site]
        result = dict(id=q["id"], revision=q["profile"]["revision"], site=args.site, evidence=site)
        facts = report.get("opportunities", {})
        if facts.get("targets"):
            result["opportunity"] = facts["targets"][args.site]
            timeline = facts.get("timeline") or {}
            result["dependencies"] = timeline.get("dependencies")
            result["coverage"] = timeline.get("coverage")
        path = Path(site.get("file") or "")
        line = site.get("line")
        if path.is_absolute() and path.suffix == ".py" and path.is_file() and line:
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            result["context"] = {str(i+1): lines[i] for i in range(max(0,line-6), min(len(lines),line+20))}
        return result
    if args.action == "submit":
        if args.reply:
            return submit(root, args.id, load(args.reply))
        answer = dict(why=args.why, combines=args.combine, changed_layers=getattr(args,"changed_layer",[]))
        if args.source:
            answer["source"] = args.source.read_text(encoding="utf-8-sig")
        else:
            answer["reprofile"] = True
        return submit(root, args.id, answer)
    if args.action == "stop":
        if not (root / "head.json").exists() and not (root / "board.json").exists():
            raise ValueError("unknown run")
        (root / "stop").touch()
        return dict(stop_requested=True)
    end = time.monotonic() + getattr(args, "timeout", 0)
    while True:
        if (root / "summary.json").exists():
            return dict(done=True, summary=load(root / "summary.json"))
        if (root / "error.json").exists():
            return dict(done=True, error=load(root / "error.json"))
        q = pending(root)
        if q:
            return dict(done=False, task=str(root / "task.json"), id=q["id"], action=q["action"],
                        head=q["head"], attempt=q["attempt"], direction=q["direction"],
                        revision=q["profile"]["revision"], contract=q["contract"], goal=q.get("goal"),
                        coverage=q["profile"].get("opportunities",{}).get("coverage"),
                        dependencies=(q["profile"].get("opportunities",{}).get("timeline") or {}).get("dependencies"),
                        report_path=q["profile"].get("report_path"),
                        leads=[t["site"] for t in q["profile"].get("leads",[])],
                        phase=q.get("phase"), skills=list(q.get("skills",{})),
                        joint=(q["profile"].get("opportunities",{}).get("timeline") or {}).get("joint",[])[:5],
                        hotspots=q["profile"]["hotspots"][:8], repair=q.get("repair_error"),
                        hardware=q["profile"].get("hardware"),
                        counter_sites=[i for i, site in enumerate(q["profile"]["hotspots"])
                                       if site.get("counters")])
        if time.monotonic() >= end:
            return dict(done=False, board=load(root / "board.json") if (root / "board.json").exists() else None)
        time.sleep(.2)

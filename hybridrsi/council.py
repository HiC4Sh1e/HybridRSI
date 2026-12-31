"""Parallel analysis only. The arbiter never accepts code from reviewers."""
import ast
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import subprocess
from uuid import uuid4

from .opportunity import rank, skill, validate
from .experiment import _digest, _write

CATEGORIES = ("schedule","spec_graph","comm_compile","model_layer","kernel_attn",
              "kernel_moe","kernel_norm","kv_memory")
ROLES = {
    "compute": "Inspect operator and model source. Identify redundant compute or memory traffic.",
    "runtime": "Inspect launches, scheduling, collective stalls, rank skew and KV state.",
    "communication": "Inspect rank skew, exposed communication and synchronization. Preserve collective order.",
    "model": "Inspect model layers, layouts, KV and fusion opportunities.",
    "explorer": "Challenge the current attribution. Examine token yield and cross-module causes. "
                "Propose a new named direction when the existing ones do not fit.",
}


def mindie(remaining):
    # Only a fixed knowledge query goes to the CLI. No user source or tokens.
    try:
        p = subprocess.run(["mindie-agent", "kb", "query",
                            "Ascend NPU profiling decode HCCL NPUGraph",
                            "--intent", "reference", "--navigation-only",
                            "--token-budget", "1000", "--json"], capture_output=True,
                           timeout=max(.1, min(15, remaining())), check=True,
                           text=True, encoding="utf-8")
        reply = json.loads(p.stdout)
        if reply.get("outcome") != "succeeded":
            return {"unavailable": "knowledge query failed"}
        return {"reference": reply["payload"]["cards"][:5]}
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        return {"unavailable": str(exc)[:240]}


class Directions:
    @staticmethod
    def register(name):
        if not isinstance(name, str) or not name.strip() or len(name) > 80:
            raise ValueError("invalid direction")
        return "_".join(name.casefold().split())

    @staticmethod
    def feedback(row):
        stage = next((row[k] for k in ("holdout","validation","confirm","screen")
                      if isinstance(row.get(k),dict)), {})
        case = (stage.get("cases") or [{}])[0]
        gain = case.get("gain",stage.get("worst_case_gain",stage.get("gain")))
        interval = case.get("paired_ci95") or stage.get("ci95")
        if row.get("accepted"):
            cause = "verified"
        elif row.get("temporary"):
            cause = "provisional"
        elif row.get("stage")=="switch":
            cause = "inactive"
        elif "correctness" in row.get("stage","") or "mismatch" in row.get("lesson",""):
            cause = "correctness"
        elif set(case.get("rejections",[]))-{"min_gain"}:
            cause = "slo"
        elif row.get("local"):
            cause = "local_only"
        elif (interval and interval[0] > 0 and row.get("floor",0) > .002
              and interval[0] <= row["floor"]):
            cause = "noise_floor"
        elif interval:
            cause = "regression" if interval[1]<0 else "small_gain" if interval[0]>0 else "uncertain"
        else:
            cause = "unmeasured" if gain is None else "rejected"
        action = {"noise_floor":"stabilize_baseline","regression":"change_mechanism","local_only":"check_overlap",
                  "uncertain":"resample_or_probe","inactive":"check_dispatch",
                  "correctness":"repair_semantics","slo":"investigate_tail",
                  "small_gain":"confirm_increment","verified":"reprofile",
                  "provisional":"verify_chain"}.get(cause,"reassess")
        return dict(cause=cause, recommended_action=action, measured_gain=gain, interval=interval)

    def analyze(self, agent, request, out, remaining):
        profile = request["profile"]
        if os.getenv("RSI_MINDIE") == "1":
            request["mindie"] = mindie(remaining)
        request.update(phase="WHERE", skill=skill("optimization-target-selection"), categories=CATEGORIES,
                       hypothesis_skill=skill("optimization-hypothesis"), failure_skill=skill("failure-attribution"), response=dict(
            site="index in profile.hotspots", name="existing direction or new stable name",
            why="observed cause, predicted improvement and falsification test",
            confidence="0..1, based on the measurement",
            mechanism="stable cause/action independent of tuning parameters",
            alternative="competing explanation", falsify="measurement which disproves this cause",
            reduction="optional local fractional reduction up to 0.5",
            gain_us="optional conditional end-to-end microseconds saved per objective unit",
            cost_s="optional total development and validation seconds",
            fused="optional boolean, true for a source-confirmed fused kernel, cite dispatch in why",
            requires="list of indispensable profile.opportunities.routes keys, missing triggers probe",
            partner="optional second site index", probe="optional required counter metric"))
        if profile.get("native_guidance",{}).get("queue"):
            request["response"]["native_review"]="Map every queued target string to a decision and justification. Use native_trial for .asc edits."
        if request.get("goal", {}).get("phase") == "adapt":
            request.update(skill=skill("functional-validation"),
                           phase="FUNCTIONAL", categories=["functional"])
        batch = None
        if getattr(agent, "current_review", False):
            batch = agent(dict(request, action="review", roles=ROLES,
                         response=dict(votes={role: request["response"] for role in ROLES},
                                       choose="optional supported role", reason="why override scoring"),
                         instruction="Inspect evidence independently for each role. Explain abstentions in why. Each proposal needs mechanism, alternative and falsify. "
                         "Abstain individually with stop=true. Optionally select choose=role with reason."))
            if batch.get("stop"):
                batch = {"votes": {}}

        def review(role):
            q = deepcopy(request)
            q.update(role=role, id=uuid4().hex, instruction=ROLES.get(role, "Select a single target or joint pair. Use the goal and measured evidence, not a fixed score. Cite the predicted effect and how to disprove it.") +
                     " Use a measured site. Propose a new direction if the categories miss the bottleneck. Analyze only. No source or edits. Abstain with stop=true if unsupported.")
            try:
                ans = batch["votes"].get(role) if batch is not None else agent(q)
                if not ans or ans.get("stop"):
                    why = (ans or {}).get("why")
                    return dict(role=role, abstained=True, status="abstained" if why else "unreported",
                                why=str(why or "")[:500])
                if (ans.get("head", request["head"]) != request["head"] or
                        ans.get("revision", profile["revision"]) != profile["revision"]):
                    raise ValueError("stale analysis")
                if any(k in ans for k in ("source", "edits", "patch")):
                    raise ValueError("analyst attempted to edit")
                site, why = ans["site"], ans["why"]
                confidence = ans.get("confidence", .5)
                if (type(site) is not int or not 0 <= site < len(profile["hotspots"])
                        or not isinstance(why, str) or not why.strip()
                        or type(confidence) not in (int, float) or not 0 <= confidence <= 1):
                    raise ValueError("invalid measured attribution")
                validate(ans, profile)
                return dict(role=role, **{k:ans[k] for k in ("native_review","partner","gain_us","cost_s","probe","requires","fused","mechanism","alternative","falsify","reduction") if k in ans},
                            site=site, why=why, confidence=confidence,
                            name=ans.get("name", "model_layer"), evidence=profile["hotspots"][site])
            except Exception as exc:
                return dict(role=role, status="error", error=str(exc)[:500])
        single = getattr(agent, "single", False)
        if single:
            votes = [review("agent")]
        else:
            with ThreadPoolExecutor(max_workers=len(ROLES)) as pool:
                votes = list(pool.map(review, ROLES))
        # Each reviewer sees the same measurements and history.
        for vote in votes:
            if "site" in vote:
                try:
                    vote["name"] = self.register(vote["name"])
                except ValueError as exc:
                    vote["error"] = str(exc)
        valid = [v for v in votes if "site" in v and "error" not in v]
        for v in valid:
            rank(v, request)
            if single:
                v.update(priority=0, basis="agent_selection")
            elif v["roi"] is not None:
                v.update(priority=v["roi"], basis="us_per_second")
            elif v["predicted_us"] is not None:
                v.update(priority=v["predicted_us"]*v["probability"], basis="expected_us")
            else:
                v.update(priority=v["probability"], basis="qualitative")
        eligible = [v for v in valid if not v["cooling"] or v.get("needs_evidence")]
        from .goals import constrain
        goal = request.get("goal") or {}
        focus_blocked = bool(goal.get("strict") and eligible and goal.get("phase") != "adapt")
        eligible = constrain(eligible, profile, goal)
        ranked = sorted(eligible, key=lambda v: (not v.get("needs_evidence"), v["roi"] is not None,
                                               v["predicted_us"] is not None, v["priority"],
                                               v["confidence"]), reverse=True)
        unique = {}
        for v in ranked:
            unique.setdefault(v["hypothesis"],v)
        ranked = list(unique.values())
        # Give an untested alternative one turn after repeated non-promotions.
        history = request.get("history",[])
        exploring = len(history)>=3 and len(history)%4==3 and not any(
            r["accepted"] or r.get("outcome")=="temporary" for r in history[-3:])
        if exploring and not single:
            unseen = next((v for v in ranked if not v.get("needs_evidence") and
                          not any(r.get("hypothesis")==v["hypothesis"] for r in history)),None)
            if unseen:
                ranked.remove(unseen)
                ranked.insert(0,unseen)
                unseen["selection_reason"] = "untested alternative after three failures"
        winner = ranked[0] if ranked else None
        mode = "single" if single else "session_batch" if batch is not None else "parallel_requests"
        if batch and batch.get("choose"):
            choice = next((v for v in eligible if v["role"] == batch["choose"]),None)
            if choice and batch.get("reason") and not choice.get("needs_evidence"):
                winner = choice
                winner["selection_reason"] = batch["reason"]
        result = dict(focus_blocked=focus_blocked and not eligible, head=request["head"], revision=profile["revision"], votes=votes,
                      independent_requests=batch is None, overrides=bool(batch and batch.get("choose")),
                      abstentions=sum(v.get("status")=="abstained" for v in votes),
                      errors=sum("error" in v for v in votes),
                      mode=mode, distinct=len(ranked), cooling=[v["hypothesis"] for v in valid if v["cooling"]],
                      ranking=[v["role"] for v in ranked], winner=winner, mindie=request.get("mindie"))
        _write(out / ("analysis-" + profile["revision"] + ".json"), result)
        if not valid and any("error" in v for v in votes):
            raise ValueError("no valid analysis, inspect analysis report")
        return result


def preflight(body, why, required, seen):
    """Static checks for trusted modules. Never import user code during preflight."""
    if not body.strip() or not isinstance(why, str) or not why.strip():
        raise ValueError("empty or unexplained edit")
    tree = ast.parse(body)
    compile(tree, "<candidate>", "exec")
    key = _digest(ast.dump(tree, include_attributes=False))
    if key in seen:
        raise ValueError("duplicate candidate AST")
    if required:
        funcs = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
        if required == {"bindings": 1} and "bindings" not in funcs:
            table = next((ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign)
                          and any(isinstance(t,ast.Name) and t.id=="HOT_METHODS" for t in n.targets)), None)
            if (isinstance(table,dict) and table and all(isinstance(k,str) and
                    all(p.isidentifier() and not p.startswith("__") for p in k.split("."))
                    and ((isinstance(v,str) and v in funcs) or
                         (isinstance(v,dict) and set(v)=={"library","sha256","symbol"} and
                          all(isinstance(s,str) and s for s in v.values())))
                    for k,v in table.items())):
                required = {}
        for name, count in required.items():
            if name not in funcs:
                raise ValueError("missing entry point " + name)
            args = funcs[name].args
            pos = len(args.args) + len(args.posonlyargs)
            if (pos-len(args.defaults) > count or (pos < count and not args.vararg)
                    or None in args.kw_defaults):
                raise ValueError("incompatible signature " + name)
        for node in tree.body:
            if isinstance(node, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
                continue
            if isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr)):
                try:
                    ast.literal_eval(node.value)
                    continue
                except (TypeError, ValueError):
                    pass
            raise ValueError("move executable module initialization into a function")
    return key


def experiences(out, scope):
    """Read outcomes only; never execute or automatically promote archived code."""
    if not scope:
        return []
    root = Path(os.getenv("RSI_MEMORY") or out.parent / "experience") / _digest(scope)
    root.mkdir(exist_ok=True, parents=True)
    records = []
    for path in sorted(root.glob("*.json"), reverse=True)[:12]:
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
            if (row["scope"] == scope and isinstance(row["lesson"]["direction"]["name"], str)
                    and 0 < len(row["lesson"]["direction"]["name"].strip()) <= 80):
                records.append(row["lesson"])
        except (OSError, ValueError, TypeError, KeyError):
            continue
    return records


def remember(out, scope, row):
    import time
    if not scope:
        return
    root = Path(os.getenv("RSI_MEMORY") or out.parent / "experience") / _digest(scope)
    lesson = {k: row[k] for k in ("parent", "candidate", "stage", "accepted", "why",
                                 "lesson", "feedback", "direction", "hypothesis", "target_key", "strategy", "cost_s", "outcome", "local", "forecast") if k in row}
    _write(root / f"{time.time_ns()}-{uuid4().hex}.json", dict(scope=scope, lesson=lesson))


def diagnose(before, after, history):
    attempts = [row for row in history if row["profile"] == before["revision"]]
    result = dict(parent=before["head"], head=after["head"], prior=before["revision"],
                  revision=after["revision"], attempts=len(attempts),
                  stages=[row["stage"] for row in attempts if not row["accepted"]],
                  stagnated=len(attempts) >= 3 and not any(r["accepted"] for r in attempts))
    if result["stagnated"]:
        result["review"] = ("Re-examine the assumed bottleneck. Compare alternative causes "
                            "and explain which observation distinguishes them.")
    if (before.get("workload") == after.get("workload") and
            all(r.get(k, 0) > 0 for r in (before, after) for k in
                ("per_round_ms", "committed_per_round", "measured_tpot_ms"))):
        # t1/y1 - t0/y0 = (t1-t0)/y0 + t1*(1/y1 - 1/y0)
        t0, t1 = before["per_round_ms"], after["per_round_ms"]
        y0, y1 = before["committed_per_round"], after["committed_per_round"]
        result.update(delta_tpot_ms=after["measured_tpot_ms"] - before["measured_tpot_ms"],
                      round_time_component_ms=(t1-t0)/y0, yield_component_ms=t1*(1/y1-1/y0))
    return result

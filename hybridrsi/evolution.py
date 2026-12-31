"""Two-stage coding agent and single-writer, versioned experiment loop."""
from copy import deepcopy
from hashlib import sha256
from math import prod
import json
from pathlib import Path
import time
from uuid import uuid4

from . import goals, updates
from .report import record_trial
from .journal import append_round
from .timing import Timing
from .opportunity import analyze, how, positive
from .coder import coding_agent
from .experiment import _write, _digest
from .council import Directions, preflight, experiences


class Reject(Exception):
    """Recoverable failure. The backend must still be able to restore the parent."""



def evolve(backend, agent, output, rounds, remaining, leader=lambda f: f()):
    try:
        return _evolve(backend, agent, output, rounds, remaining, leader)
    except Exception as exc:
        if agent is not None:
            _write(Path(output) / "error.json", {"error": str(exc), "type": type(exc).__name__})
        raise


def _evolve(backend, agent, output, rounds, remaining, leader):
    """All ranks follow the same state transitions. Only root accesses the agent."""
    out = Path(output)
    started = time.monotonic()
    timing = Timing(out / "timing.jsonl" if agent is not None else None)
    if hasattr(backend, "timing"):
        backend.timing = timing
    history, seen = [], set()
    pool = {}
    consumed_traces = set()

    def shortlist():
        # Prefer locally measured candidates. All combinations require a new full trial.
        return sorted((x for x in pool.values() if x["parent"] == head),
                      key=lambda x: (not x.get("latent"), -x["gain"]))[:4]
    council = Directions()
    scope = getattr(backend, "scope", None)
    memory = leader(lambda: experiences(out, scope))
    goal = getattr(backend, "goal", {})
    previous_kv = {}
    from .report import publish
    context = None
    capabilities = getattr(backend, "capabilities", {})
    analysis = None
    repairs = exhausted = resamples = 0
    suffix = ""
    repair_error = None
    rejected_sources = set()
    how_probes = set()
    previous_edit = None
    head, source = "default", ""
    report = direction = None
    failures = 0
    failure_direction = None
    last_profile = None

    def save(name, value):
        leader(lambda: _write(out / name, value))

    def board(phase):
        save("board.json", dict(phase=phase, head=head, attempts=len(history),
             revision=report and report["revision"], direction=direction, failures=failures,
             repairs=repairs, scope=scope))

    def ask(action):
        board("analysis" if action == "analyze" else "repair" if repair_error else "edit")
        def request():
            payload = dict(goal=goal, goal_skills=goals.skills(goal) if goal else {}, id=uuid4().hex, action=action, head=head, accepted_source=source,
                           last_milestone=milestones[-1] if milestones else None,
                           scope=scope, formal_head=formal["head"], temporary_depth=len(chain), profile=report, direction=direction, attempt=failures + 1,
                           history=[{k: row[k] for k in ("parent", "candidate", "profile", "refinement",
                               "source_id", "stage", "accepted", "why", "lesson", "feedback", "next", "hypothesis", "target_key", "strategy", "cost_s", "outcome", "local", "forecast")}
                               for row in history], previous_edit=previous_edit, experience=memory,
                           pool=[{k:v for k,v in x.items() if k != "source"} for x in shortlist()],
                           contract=backend.contract)
            if getattr(agent, "single", False):
                payload["_context"] = context
            if action == "analyze":
                return council.analyze(agent, payload, out, lambda: max(0, analysis_deadline - time.monotonic()))
            payload.update(role="writer", phase="HOW", skills=how(direction, payload["profile"]["hotspots"]), reviews=analysis["votes"], repair_error=repair_error,
                           pool=shortlist(),
                           instruction="Check mechanism, alternative and falsification against the actual dispatch. Record changed_layers for local tests. Implement the selected direction. Preserve accepted changes. "
                           "Optionally combine compatible pool sources and cite their IDs in combines.",
                           response={"changed_layers":"list of actually changed layer IDs for local probes", "source":"cumulative git diff" if getattr(backend, "extension", "") == ".patch" else "complete Python module", "why":"change and prediction", "combines":"optional list of candidate IDs"})
            if goal.get("phase") == "adapt":
                payload["skills"] = payload["goal_skills"]
            else:
                payload["skills"].update(payload["goal_skills"])
            payload["how_probe_available"] = (report["revision"] not in how_probes
                                              and hasattr(backend,"probe"))
            if payload["how_probe_available"]:
                payload["response"]["probe"] = ("Optional Roofline (work: dtype, flops, bytes, basis for whole site), Memory, MemoryAccess, PipeUtilization, L2Cache, "
                    "Distributed or Scaling instead of source. KernelStages requires diagnostic source "
                    "with bindings and read_stages() returning a per-rank stage,duration_us CSV path.")
            answer = agent(deepcopy(payload))
            if answer and (answer.get("head", head) != head or
                           answer.get("revision", report["revision"]) != report["revision"]):
                raise ValueError("stale writer response")
            return answer
        try:
            with timing.measure("analysis" if action == "analyze" else "repair" if repair_error else "edit"):
                return leader(request)
        except Exception:
            if chain:
                settle(discard=True)
            raise

    def verify_parent():
        current = json.loads((out / "head.json").read_text(encoding="utf-8"))
        if current["head"] != head:
            raise RuntimeError("baseline changed on disk")
        if source and sha256((out / current["path"]).read_bytes()).hexdigest() != head:
            raise RuntimeError("parent source changed on disk")

    def collect(probe=None):
        from .profiling import attach
        nonlocal last_profile, context
        phase = "probe" if probe else "profile"
        board(phase)
        with timing.measure(phase):
            profile = backend.probe(probe) if probe and hasattr(backend,"probe") else backend.profile()
        if probe:
            profile["probe_request"] = dict(site=probe["site"], metric=probe["probe"],
                                            supported=hasattr(backend, "probe"), prior=report["revision"],
                                            prior_evidence=probe["evidence"], why=probe["why"],
                                            requires=probe.get("requires",[]), missing=probe.get("missing_routes",[]))
        if profile["head"] != head or not profile["hotspots"]:
            raise RuntimeError("empty or stale profile")
        with timing.measure("attribution"):
            profile = leader(lambda: analyze(attach(profile, out, scope, consumed_traces), out, scope))
        profile["revision"] = leader(lambda: uuid4().hex)
        for t in profile["opportunities"]["targets"]:
            t["observation_id"] = _digest([profile["revision"],t["observation_id"]])
        if last_profile is not None:
            from .council import diagnose
            from .report import compare_targets
            if history:
                comparison = compare_targets(last_profile, profile, history[-1])
                if comparison:
                    profile["target_delta"] = comparison
                    save(f"rounds/R{len(history)-1:04}/local_metrics.json",comparison)
            profile["transition"] = diagnose(last_profile, profile, history)
            save(f"feedback-{len(history)}{suffix}.json", profile["transition"])
        context = leader(lambda: publish(out, profile, scope, goal, history, shortlist(), capabilities))
        if last_profile is None:
            save("initial_baseline.json", {k:profile[k] for k in (
                "head","revision","measured_tpot_ms","baseline_ms","workload","metric") if k in profile})
        last_profile = profile
        save(f"profile-{len(history)}{suffix}.json", profile)
        return profile

    def initialize():
        out.mkdir(exist_ok=True, parents=True)
        with (out / "head.json").open("x", encoding="utf-8") as f:
            json.dump(dict(head=head), f)
    leader(initialize)
    save("runtime_capabilities.json", capabilities)
    if goal:
        save("goal.json", goal)
    formal = dict(head=head)
    formal_source = source
    chain = []
    milestones = []
    save("formal.json", formal)

    def settle(discard=False):
        nonlocal head, source, formal, formal_source, report, direction, failures, previous_edit, repairs, repair_error
        verify = remaining()>0 and not discard
        record = dict(parent=formal["head"],candidate=head,chain=[r["candidate"] for r in chain],
                      hypotheses=[r["hypothesis"] for r in chain])
        def check():
            verify_parent()
            if formal_source and sha256((out/formal["path"]).read_bytes()).hexdigest()!=formal["head"]:
                raise RuntimeError("checkpoint source changed")
        leader(check)
        start = time.monotonic()
        with timing.measure("milestone"):
            backend.settle(record, verify)
        record["trial_seconds"] = leader(lambda: time.monotonic() - start)
        if record["accepted"]:
            formal = dict(head=head,path=chain[-1]["path"],parent=formal["head"])
            formal_source = source
            save("formal.json", formal)
        else:
            head,source = formal["head"],formal_source
        save("head.json",formal)
        record["feedback"] = council.feedback(record)
        milestones.append(record)
        save(f"milestone-{len(milestones)}.json",record)
        leader(lambda: append_round(out, len(milestones), record, milestone=True))
        chain.clear()
        pool.clear()
        save("pool.json",[])
        save("branch.json",dict(formal=formal["head"],chain=[]))
        if backend.head != head:
            raise RuntimeError("milestone and resident version differ")
        failures = repairs = 0
        report = direction = previous_edit = repair_error = None

    while not getattr(backend, "complete", False) and len(history) + exhausted + resamples < rounds and remaining() > 0:
        if chain and (remaining()<120 or leader(time.monotonic)-chain_start>=900):
            settle()
            if remaining()<=0:
                break
        timing.attempt = len(history) + 1
        if direction is None:
            if report is None:
                report = collect()
            else:
                report = dict(report, reused_revision=report["revision"], revision=leader(lambda: uuid4().hex))
                report.pop("how_probe",None)
                last_profile = report
                save(f"profile-{len(history)}-reuse.json", report)
            if remaining() <= 0:
                break
            try:
                analysis_deadline = time.monotonic() + remaining()
                analysis = ask("analyze")
            except Exception:
                board("analysis_failed")
                raise
            direction = analysis["winner"]
            if direction and direction.get("needs_evidence") and remaining() > 0:
                if report.get("probe_request"):
                    save("insufficient.json", dict(direction=direction, revision=report["revision"]))
                    break
                suffix = f"-probe{len(history)}-{resamples}-{exhausted}"
                report = collect(direction)
                if remaining() <= 0:
                    break
                analysis = ask("analyze")
                direction = analysis["winner"]
                if direction and direction.get("needs_evidence"):
                    save("insufficient.json", dict(direction=direction, revision=report["revision"]))
                    break
            if not direction:
                if analysis.get("focus_blocked"):
                    save("insufficient.json", dict(reason="no measured target in strict scope", goal=goal,
                                                   revision=report["revision"]))
                    break
                if analysis["cooling"] and not report.get("blocked"):
                    report["blocked"] = analysis["cooling"]
                    resamples += 1
                    continue
                break
            if failure_direction != direction["hypothesis"] or direction.get("refinement"):
                failures = 0
            failure_direction = direction["hypothesis"]
            save(f"direction-{len(history)}{suffix}.json", direction)
        if remaining() <= 0:
            break
        try:
            if not repairs:
                edit_start = time.monotonic()
            edit = ask("edit")
        except Exception:
            board("writer_failed")
            raise
        if not edit or edit.get("stop") or remaining() <= 0:
            break
        if "probe" in edit:
            from .opportunity import METRICS
            metric = edit["probe"]
            revision = report["revision"]
            if (revision in how_probes or not hasattr(backend,"probe") or
                    metric not in (*METRICS,"KernelStages","Roofline") or not edit.get("why")):
                save("insufficient.json",dict(reason="invalid or exhausted HOW probe",revision=revision))
                break
            how_probes.add(revision)
            if metric == "Roofline":
                from .roofline import assess
                evidence = assess(report,direction["site"],edit.get("work"))
            elif metric == "KernelStages":
                if not hasattr(backend,"diagnose_kernel") or not edit.get("source"):
                    save("insufficient.json",dict(reason="missing diagnostic backend or source"))
                    break
                diagnostic = edit["source"]
                path = out / ("diagnostic-"+revision+".py")
                leader(lambda: path.write_bytes(diagnostic.encode()))
                rejected_sources.add(sha256(diagnostic.encode()).hexdigest())
                try:
                    seen.add(preflight(diagnostic,edit["why"],getattr(backend,"required",None),set()))
                except (ValueError,SyntaxError,TypeError):
                    pass
                with timing.measure("kernel_probe"):
                    evidence = backend.diagnose_kernel(diagnostic,path)
                evidence = leader(lambda:evidence)
            elif leader(lambda: bool(getattr(agent,"single",False))):
                # A new capture can reorder or replace sites. Rebuild both views before selecting again.
                suffix = f"-how-{revision}"
                report = collect(dict(direction,probe=metric,why=edit["why"]))
                how_probes.add(report["revision"])
                evidence = dict(new_revision=report["revision"], report_path=context["report_path"])
            else:
                with timing.measure("how_probe"):
                    fresh = backend.probe(dict(direction,probe=metric))
                if fresh["head"] != head:
                    raise RuntimeError("stale diagnostic")
                evidence = leader(lambda:analyze(fresh,out,scope))
            report["how_probe"] = dict(metric=metric,why=edit["why"],revision=revision,
                                       site=direction["site"],result=evidence)
            save("how-"+revision+".json",report["how_probe"])
            if context is not None and leader(lambda: bool(getattr(agent, "single", False))):
                # Reconsider the selected site with the additional evidence before writing.
                analysis_deadline = time.monotonic() + remaining()
                analysis = ask("analyze")
                direction = analysis["winner"]
                if not direction or direction.get("needs_evidence"):
                    save("insufficient.json", dict(reason="HOW evidence unresolved", revision=revision))
                    break
                if direction["hypothesis"] != failure_direction:
                    failures, previous_edit = 0, None
                    failure_direction = direction["hypothesis"]
                save(f"direction-{len(history)}-after-{revision}.json", direction)
            continue
        if edit.get("reprofile"):
            resamples += 1
            save(f"resample-{resamples}.json", dict(revision=report["revision"], why=edit["why"]))
            suffix = f"-resample{resamples}"
            direction = report = previous_edit = repair_error = None
            repairs = failures = 0
            continue
        body = edit.get("source", "")
        if not isinstance(body, str):
            body = ""
        digest = sha256(body.encode()).hexdigest()
        index = len(history)
        try:
            with timing.measure("preflight"):
                combines = edit.get("combines", [])
                layers = edit.get("changed_layers",[])
                if not isinstance(layers,list) or any(type(x) not in (str,int) or not str(x).isdigit() for x in layers):
                    raise ValueError("invalid changed_layers")
                valid = {x["candidate"] for x in shortlist()}
                if not isinstance(combines, list) or not all(isinstance(k, str) and k in valid for k in combines):
                    raise ValueError("unknown or stale combination")
                if digest in rejected_sources:
                    raise ValueError("duplicate rejected source")
                if hasattr(backend, "preflight"):
                    key = backend.preflight(body, edit.get("why"), seen)
                else:
                    key = preflight(body, edit.get("why"), getattr(backend, "required", None), seen)
        except (ValueError, SyntaxError, TypeError, RecursionError) as exc:
            repairs += 1
            previous_edit, repair_error = body, str(exc)
            rejected_sources.add(digest)
            save(f"repair-{index}-{repairs}{suffix}.json", dict(error=repair_error, source=body,
                 parent=head, revision=report["revision"], direction=direction["name"]))
            if repairs >= 3:
                exhausted += 1
                suffix = f"-retry{exhausted}"
                report = direction = previous_edit = repair_error = None
                failures = repairs = 0
            continue
        repairs, repair_error = 0, None
        seen.add(key)
        path = out / (f"candidate-{index}" + getattr(backend, "extension", ".py"))
        row = dict(goal=goal, capture=context["revision"], parent=head, candidate=digest, changed_layers=list(map(str,layers)), combines=combines, path=path.name, profile=report["revision"],
                   direction=direction, refinement=direction["refinement"], attempt=failures + 1, why=edit.get("why") or "",
                   strategy=direction["name"], hypothesis=direction["hypothesis"], target_key=direction["target_key"],
                   local=None, accepted=False, stage="prepare")
        row["changeset"] = updates.plan(backend, body, direction)
        def archive():
            verify_parent()
            with path.open("xb") as f:
                f.write(body.encode())
        leader(archive)
        save("pending.json", row)
        try:
            trial_start = time.monotonic()
            board("trial")
            with timing.measure("trial"):
                updates.transaction(backend, body, path, row)
            row["stage"] = "commit"
            def verify_commit():
                verify_parent()
                if sha256(path.read_bytes()).hexdigest() != digest:
                    raise RuntimeError("staged source changed")
            try:
                leader(verify_commit)
            except Exception:
                with timing.measure("rollback"):
                    backend.restore(head)
                raise
            with timing.measure("commit"):
                if chain and not row.get("temporary"):
                    raise RuntimeError("provisional branch bypassed milestone")
                if row.get("temporary"):
                    backend.checkpoint()
                backend.commit(digest)
            head, source = digest, body
            version = dict(head=head, path=path.name, parent=row["parent"])
            if row.get("temporary"):
                if not chain:
                    chain_start = leader(time.monotonic)
                chain.append(row)
                save("branch.json",dict(formal=formal["head"],chain=[r["candidate"] for r in chain]))
                row.update(stage="temporary", lesson="awaiting cumulative validation", next="profile")
                version.update(temporary=True, formal_head=formal["head"])
            else:
                row.update(accepted=True, lesson="verified improvement", next="profile")
                if "functional" in row:
                    row["lesson"] = "functional progress: " + row["functional"]["detail"]
                formal, formal_source = version, source
                save("formal.json",formal)
            failures = 0
            save("head.json", version)
        except Reject as exc:
            previous_edit = body
            row.pop("temporary",None)
            row.update(lesson=str(exc), next="edit")
            failures += 1
            try:
                with timing.measure("rollback"):
                    backend.restore(head)
                # Compare only after the clean parent was restored successfully.
                samples = row.get("local_samples")
                if samples and row["stage"] in ("screen","confirm","holdout","validation"):
                    before, after = samples["before"], samples["after"]
                    if (len(before)==len(after)>=3 and all(map(positive, before+after))
                            and max(after)<min(before)):
                        row["local"] = dict(gain=1-sum(after)/sum(before), boundary=samples["boundary"])
                        row["next"] = "reselect"
            except Exception as error:
                row.update(fatal=str(error), next="abort")
                raise
            if failures >= 3 or direction.get("refinement"):
                failures = 0
                row["next"] = "profile"
        except Exception as exc:
            row.update(fatal=str(exc), next="abort")
            raise
        finally:
            row["trial_seconds"] = leader(lambda: time.monotonic() - trial_start)
            row["head"] = head
            if hasattr(backend, "kv_stats"):
                row["kv"] = {k:v-previous_kv.get(k,0) for k,v in backend.kv_stats.items()}
                previous_kv = backend.kv_stats.copy()
            row["source_id"] = _digest(body)
            if "fatal" not in row:
                row["cost_s"] = leader(lambda: time.monotonic()-edit_start)
                row["outcome"] = "temporary" if row.get("temporary") else "promoted" if row["accepted"] else "latent" if row["local"] else "rejected"
                row["feedback"] = council.feedback(row)
                row["feedback"]["mechanism"] = direction.get("mechanism",direction["name"])
                gain = row["feedback"]["measured_gain"]
                name = direction["name"]
                ms = report.get("measured_tpot_ms", report.get("baseline_ms"))
                row["forecast"] = dict(predicted_us=direction["predicted_us"],
                    observed_gain=gain, predicted_cost_s=direction["predicted_cost_s"],
                    approximate_us=1000*ms*gain if positive(ms) and gain is not None else None)
                if row["forecast"]["approximate_us"] is not None and direction["predicted_us"] is not None:
                    row["forecast"]["error_us"] = row["forecast"]["approximate_us"] - direction["predicted_us"]
                if row["accepted"] or row.get("temporary"):
                    pool.clear()
                elif row["local"]:
                    pool["latent:"+digest] = dict(parent=head, candidate=digest, source=body,
                        gain=gain or 0., latent=True, local=row["local"], target_key=row["target_key"],
                        direction=name, why=row["why"])
                elif (row["stage"] in ("screen", "confirm", "validation", "holdout")
                      and not any(set(c.get("rejections",[]))-{"min_gain"}
                                  for c in row.get(row["stage"],{}).get("cases",[]))
                      and gain is not None and gain > pool.get(direction["hypothesis"], {}).get("gain", 0)):
                    pool[direction["hypothesis"]] = dict(parent=head, candidate=digest, gain=gain, source=body,
                                      direction=name, why=row["why"])
                keep = {x["candidate"] for x in shortlist()}
                pool = {k:v for k,v in pool.items() if v["candidate"] in keep}
                save("pool.json", shortlist())
            leader(lambda: record_trial(out, scope, index, row))
            history.append(row)
            board(row["next"])
        if chain:
            estimated = 1-prod(1-(r["feedback"]["measured_gain"] or 0.) for r in chain)
            if (len(chain)>=5 or estimated>=.005 or leader(time.monotonic)-chain_start>=900
                    or remaining()<120):
                settle()
        if row["next"] == "profile":
            direction = report = previous_edit = None
        elif row["next"] == "reselect":
            # The restored baseline is unchanged. Review combinations with the same measurements.
            direction = previous_edit = None
    if chain:
        settle()
    if not getattr(backend, "complete", False) and (history or exhausted or resamples) and report is None and remaining() > 0:
        report = collect()
    promoted = {r["candidate"] for r in [*history,*milestones] if r["accepted"]}
    result = dict(output=str(out), head=head, attempts=len(history), milestones=len(milestones),
                  accepted=len(promoted), provisional=sum(bool(r.get("temporary")) for r in history))
    elapsed = leader(lambda: time.monotonic() - started)
    result.update(elapsed_s=elapsed, trials_per_hour=3600*len(history)/max(elapsed, 1e-9))
    result.update(repairs_exhausted=bool(exhausted), preflight_cycles=exhausted, resamples=resamples)
    board("preflight_exhausted" if exhausted and not history else "finished")
    result.update(leader(lambda: dict(reported_tokens=getattr(agent, "tokens", 0),
                                     unmetered_calls=getattr(agent, "unmetered", None))))
    save("audit.json", dict(scope=scope, versions=[r["candidate"] for r in history if r["candidate"] in promoted],
         directions={name:dict(trials=len(rows), successes=sum(r["candidate"] in promoted for r in rows),
                         failures=[r["lesson"] for r in rows if not r["accepted"] and not r.get("temporary")])
                     for name in sorted({r["strategy"] for r in history})
                     if (rows := [r for r in history if r["direction"]["name"] == name])},
         analysts=[v["role"] for v in analysis["votes"]]
                  if analysis else []))
    if hasattr(backend, "kv_stats"):
        result["kv"] = backend.kv_stats.copy()
    result["timing"] = leader(timing.summary)
    if hasattr(backend, "complete"):
        result.update(complete=backend.complete, project=str(backend.project), passed=backend.steps[:backend.progress])
    if hasattr(backend, "functional_check"):
        result["adaptation"] = json.loads((out / "adapt" / "summary.json").read_text(encoding="utf-8"))
    save("summary.json", result)
    return result


class PolicyBackend:
    capabilities = dict(tier="policy", resident=True, supports=["infer policy"])
    restart = False
    required = {"infer": 2, "selftest": 0}
    contract = ("Minimize request latency. Supply selftest() returning True and "
                "infer(engine, request) preserving all outputs and state.")

    def __init__(self, service, train, validation):
        self.service = service
        self.train, self.validation = train, validation
        self.pid = service.status()["pid"]
        self.head = "default"
        self.metric = "request-ms"
        if service._active.spec.factory == "hybridrsi.vllm_ascend:create":
            self.metric = "tpot-ms"
            self.contract = self.contract.replace("request latency", "mean per-request TPOT")
        self.expected = [service._active.call("trial", requests=data, path=None)["digest"]
                         for data in (train, validation)]

    def profile(self):
        baseline = self.service._active.call("trial", path=None, requests=self.train, repeats=3)
        report = self.service._active.call("profile", requests=self.train)
        if baseline["metric"] != self.metric:
            raise RuntimeError("unexpected measurement objective")
        if baseline["digest"] != self.expected[0]:
            raise RuntimeError("baseline changed before profiling")
        report["baseline_ms"] = sum(baseline["ms"])/len(baseline["ms"])
        report["metric"] = baseline["metric"]
        report["workload"] = [dict(input_tokens=len(req.get("token_ids", [])),
                                   max_new_tokens=req.get("max_new_tokens")) for req in self.train]
        if report["digest"] != self.expected[0]:
            raise RuntimeError("baseline changed")
        return report

    def trial(self, body, path, row):
        from .replay import measure
        from .runtime import WorkerError
        s = self.service
        try:
            row["stage"] = "noise"
            aa = measure(s, None, self.expected[0], self.train, 6, 0, metric=self.metric)
            floor = row["floor"] = max(.002, *map(abs, aa["ci95"]))
            row["stage"] = "witness"
            self.install(path, row)
            for i, (stage, data) in enumerate([("screen", self.train),
                                                ("validation", self.validation)]):
                row["stage"] = stage
                row[stage] = measure(s, None, self.expected[i], data, 6 + 2*i, floor,
                                     row["candidate"], switched=True, restart=self.restart, metric=self.metric, parent_id=self.head)
                if not row[stage]["passed"]:
                    raise Reject(stage + " failed gain or tail gate")
        except (WorkerError, ValueError) as exc:
            raise Reject(str(exc)) from exc

    def install(self, path, row):
        row["update"] = self.service.verified_apply(
            path.resolve(), self.head, self.train + self.validation, digest=row["candidate"])
        row["update"]["tier"] = "policy"

    def check(self, head):
        status = self.service.status()
        if status["pid"] != self.pid or not status["healthy"] or status["policy"] != head:
            raise RuntimeError("resident baseline lost")

    def commit(self, digest):
        self.check(digest)
        self.head = digest

    def restore(self, head):
        if self.service.status()["policy"] != head:
            self.service.undo()
        self.check(head)


def local(spec, train, validation, name, rounds, seconds, writer=None, *, project=False, goal=None, verifier=None):
    from .runtime import Supervisor
    if (not train or not validation or rounds < 1 or seconds <= 0
            or set(map(_digest, train)) & set(map(_digest, validation))):
        raise ValueError("need separate workloads and positive budgets")
    out = Path(spec.root).resolve() / ".hybridrsi" / "evolve" / uuid4().hex
    out.mkdir(parents=True)
    end = time.monotonic() + seconds

    def remaining():
        return 0 if (out / "stop").exists() else end - time.monotonic()

    import sys
    _write(out / "board.json", {"phase": "starting"})
    print(f"HybridRSI run: {out}", file=sys.stderr, flush=True)
    try:
        provider = coding_agent(name, out, remaining, writer)
        goal = goal or goals.plan()
        adaptation = None
        if goal["mode"] != "optimize" or goal.get("tp"):
            if not verifier:
                raise ValueError("target topology or adaptation requires --verify trusted_check.py")
            from .adaptation import Adaptation
            from .project import snapshot
            from dataclasses import replace
            folder = out / "adapt"
            folder.mkdir()
            adaptation = Adaptation(snapshot(spec, folder), goal, verifier, remaining)
            if goal["mode"] == "optimize" and not adaptation.complete:
                raise ValueError("target is not ready, use adapt_and_optimize")
            result = evolve(adaptation, provider, folder, rounds, remaining)
            rounds -= result["attempts"] + result["preflight_cycles"] + result["resamples"]
            if not adaptation.complete or goal["mode"] == "adapt" or rounds <= 0 or remaining() <= 0:
                _write(out / "board.json", dict(phase="finished", adaptation=result))
                _write(out / "summary.json", result)
                return result
            spec = replace(spec, root=str(adaptation.project))
            project = True
        backend_class = PolicyBackend
        if project:
            from .project import ProjectBackend, snapshot
            spec = snapshot(spec, out)
            backend_class = ProjectBackend
        with Supervisor(spec, timeout=min(seconds, 600)) as resident:
            backend = backend_class(resident, train, validation)
            backend.goal = dict(goal, phase="optimize")
            if adaptation:
                backend.functional_check = adaptation
            import platform
            backend.scope = dict(engine=spec.factory, config=_digest(spec.config),
                                 machine=platform.machine(), platform=platform.system(),
                                 workload=_digest([train, validation]), metric=backend.metric,
                                 implementation=sha256((Path(spec.root) / "adapter.py").read_bytes()).hexdigest()
                                 if (Path(spec.root) / "adapter.py").exists() else str(spec.root))
            if project:
                backend.scope.update(implementation=backend.base, tier="method")
            if goal.get("text") or goal.get("tp") or goal.get("focus"):
                backend.scope["goal"] = backend.goal
            return evolve(backend, provider, out, rounds, remaining)
    except Exception as exc:
        if not (out / "error.json").exists():
            _write(out / "error.json", {"error": str(exc), "type": type(exc).__name__})
        raise

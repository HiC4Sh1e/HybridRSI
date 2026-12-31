"""One full evidence archive per capture, with a bounded agent view."""
from .experiment import _write


def publish(out, report, scope, goal, history, pool, capabilities):
    if "inventory" in report:
        from .native_evidence import advise
        advise(report)
    revision = report["revision"]
    root = out / "profiles" / revision
    facts = report["opportunities"]
    timeline = facts.get("timeline") or {}
    joint = timeline.get("joint", [])
    targets = facts["targets"]
    opportunities = [dict(t, evidence=h) for t,h in zip(targets, report["hotspots"])]
    recent = [{k:r.get(k) for k in ("candidate","strategy","lesson","feedback","outcome")}
              for r in history[-6:]]
    full = dict(report, scope=scope, goal=goal, capabilities=capabilities, history=recent,
                candidates=[{k:v for k,v in c.items() if k != "source"} for c in pool])
    _write(root / "performance_report.json", full)
    # Diverse leads, not a weighted ranking. Keep original IDs in all views.
    leads = {i for p in joint[:4] for i in p["sites"]}
    for route in facts.get("routes",{}).values():
        leads.update(route["examples"][:1])
    for key in ("headroom_us","rank_gap_us","peer_gap_us","historical_gap_us","duration_us"):
        rows = [t for t in targets if t.get(key) is not None]
        leads.update(t["site"] for t in sorted(rows,key=lambda t:-t[key])[:3])
    simulated = [t for t in targets if t.get("simulation")]
    leads.update(t["site"] for t in sorted(simulated,
                 key=lambda t:-t["simulation"]["savings_us"][1])[:5])
    leads.update([t["site"] for t in targets if t.get("fusion") or t.get("scaling") or t.get("signals")][:4])
    context = {k:full[k] for k in ("measurement_scope","capture_scope","inventory","native_guidance","diagnostic_only","instrumentation","revision","head","goal","capabilities","baseline_ms",
               "measured_tpot_ms","metric","file","start","project","original","transition","probe_request",
               "passed","history","candidates","committed_per_round","target_delta") if k in full}
    if isinstance(report.get("workload"),dict):
        context["workload"] = {k:v for k,v in report["workload"].items()
                               if k in ("length","batch_size","prefix_hit_rate","tokens","timing_scope")}
    context["capacity"] = facts.get("capacities",{})
    catalog = [{k:h[k] for k in ("name","kind","site","value","ms","self_ms","communication","detail") if k in h}
               for h in report["hotspots"]]
    for i,entry in enumerate(catalog):
        if len(entry.get("name") or "") > 128:
            entry["name"] = entry["name"][:128]
    context["catalog_size"] = len(catalog)
    if len(catalog) > 64:
        # Keep IDs stable for inspect and submission, omit long-tail labels.
        catalog = [h if i < 32 or i in leads else {} for i,h in enumerate(catalog)]
    context["capture_status"] = {k:v for k,v in report.get("hardware",{}).items()
                                 if k in ("limitation","status","timeline_error","dependency_error","timeline_status")}
    context.update(hotspots=catalog, leads=[opportunities[i] for i in sorted(leads)],
                   opportunities=dict(routes=facts.get("routes"),coverage=facts.get("coverage"), units=facts.get("units"),
                       timeline=dict(coverage=timeline.get("coverage"),graph={k:v for k,v in timeline.get("graph",{}).items() if k not in ("edges","path_preview")},joint=joint[:8], scenarios=timeline.get("scenarios",[])[:66], dependencies=timeline.get("dependencies"))),
                   report_path=str((root/"performance_report.json").resolve()))
    _write(root / "agent_context.json",context)
    return context


def compact(request):
    context = request.pop("_context", None)
    if not context:
        return
    profile = request["profile"]
    direction = request.get("direction") or {}
    view = dict(context)
    view["revision"] = profile["revision"]
    for k in ("blocked","reused_revision"):
        if k in profile:
            view[k] = profile[k]
    if "how_probe" in profile:
        probe = profile["how_probe"]
        result = probe["result"]
        if "hotspots" in result:
            result = dict(coverage=result.get("opportunities",{}).get("coverage"),
                          file="how-"+probe["revision"]+".json")
        view["how_probe"] = dict(probe,result=result)
    view["selected"] = [dict(profile["opportunities"]["targets"][i], evidence=profile["hotspots"][i])
                        for i in (direction.get("site"),direction.get("partner")) if i is not None]
    request.update(profile=view, history=request["history"][-8:])
    # Keep historical hypotheses without embedding past hardware traces.
    request["experience"] = [{**r, "direction":{k:r["direction"].get(k)
                              for k in ("name","mechanism","why")}} for r in request["experience"]]


def compare_targets(before, after, row):
    """Do not attribute a parent trace to a rejected or reverted candidate."""
    if row["parent"] != before["head"] or row["candidate"] != after["head"]:
        return None
    facts = after["opportunities"]["targets"]
    results = []
    for i in row["changeset"]["targets"]:
        prior = before["opportunities"]["targets"][i]
        matches = [t for t in facts if t["key"] == prior["key"]]
        old = before["hotspots"][i]
        entry = dict(site=i, key=prior["key"], status="unmatched")
        # A resident method is compiled under a digest-specific virtual filename.
        # Only correlate the exact entry point in the two matching worker profiles.
        if (not matches and row["changeset"].get("tier") == "method" and
                old.get("name") == "infer" and old.get("file") == before.get("file") and
                old.get("line") == before.get("start") and
                before.get("workload") == after.get("workload") and
                after.get("file") == "<rsi-" + row["candidate"] + ">"):
            matches = [t for t,h in zip(facts, after["hotspots"])
                       if h.get("name") == "infer" and h.get("file") == after["file"]
                       and h.get("line") == after.get("start")]
            entry["mapping"] = "verified_method"
        if len(matches) == 1:
            target = matches[0]
            current = after["hotspots"][target["site"]]
            a,b = prior.get("duration_us"), target.get("duration_us")
            if (a and b and old.get("calls")==current.get("calls") and
                    before.get("timeline_unit")==after.get("timeline_unit")):
                entry.update(status="observed", before_us=a, after_us=b, gain=1-b/a)
        results.append(entry)
    return dict(candidate=row["candidate"], before=before["revision"], after=after["revision"],
                targets=results, interpretation="profile delta, not a causal or promotion test")


def record_trial(out, scope, index, row):
    """Only rank zero writes. One synchronization for the complete trial archive."""
    from .journal import append_round
    from .council import remember
    folder = out/"rounds"/f"R{index:04}"
    _write(out/f"decision-{index}.json", row)
    _write(folder/"decision.json", row)
    _write(folder/"changeset.json", row["changeset"])
    receipt = row.get("update") or dict(status="no_receipt", stage=row["stage"])
    _write(folder/"hot_update.json", receipt)
    _write(folder/"benchmark.json", {k:row[k] for k in
           ("initial_screen","screen","confirm","holdout","validation","local") if k in row})
    _write(folder/"attribution_feedback.json", row.get("feedback",{}))
    _write(folder/"correctness.json", {k:v for k,v in row.items() if k.endswith("_outputs")}
           | {"witness":receipt.get("witness"), "functional":row.get("functional")})
    _write(folder/"timing.json", {k:row.get(k) for k in ("trial_seconds","cost_s")})
    append_round(out, index, row)
    if "fatal" not in row:
        remember(out, scope, row)
    (out/"pending.json").unlink(missing_ok=True)

"""Launch with python campaign.py in the leased container."""

import os, sys, time, json, random
from pathlib import Path
from hybridrsi.outer import Plan, Search
from hybridrsi.experiment import evaluate_replays
from hybridrsi.control import Board, aggregate, tp_plan
from time import perf_counter as clock


def requested_output(case):
    count = case["output"]
    if type(count) is not int or count < 1:
        raise ValueError("expected positive AgentX output tokens")
    return max(1024, count)


def proxy(c):
    out = []
    for h in c["hash_ids"]:
        rng = random.Random(str(c["trace"]) + ":" + str(h))
        out.extend(rng.randrange(1000, 30000) for _ in range(c["block"]))
    if len(out) != c["n"]:
        raise ValueError("missing trace blocks")
    return out


def create_worker(torch, create, model_dir):
    # HybridInfer restores TPOT41's inference-mode KV journal in place
    # during the extra graph captures in create().
    with torch.inference_mode():
        return create(dict(model_dir=model_dir, batch_sizes=[1], capture_reindex=False))


def main():
    if "LOCAL_RANK" not in os.environ:
        from start import _discover_runtime_env

        os.execve(
            sys.executable,
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc-per-node=8",
                str(Path(__file__).resolve()),
            ],
            _discover_runtime_env(),
        )
    import torch, torch_npu
    import numpy as np
    import torch.distributed as dist
    from hybridrsi.inner41 import Inner
    from hybridinfer.ds41 import sync, digest
    from hybridinfer.ds41_runtime import create, controls

    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    out = Path(os.environ["RESULTS"])
    deadline = int(os.environ["END"])
    manual = os.getenv("RSI_AGENT") == "1"
    board = Board(out, deadline - 65, "tp8") if manual and rank == 0 else None
    w = None

    def log(event, **kw):
        if board and event == "gate":
            board.update("measure", event=event, gate=kw)
        elif board and event in (
            "case",
            "prefill",
            "mismatch",
            "request",
            "switch",
            "early_eos",
            "reject_full",
        ):
            board.update("prefill" if event == "case" else "measure", event=event, detail=kw)
        if not rank:
            with (out / "events.jsonl").open("a") as f:
                print(
                    json.dumps(dict(event=event, time=time.time(), **kw), allow_nan=False), file=f
                )

    def share(value):
        data = json.dumps(value).encode() if not rank else b""
        z = torch.tensor([len(data)], device=w.engine.device, dtype=torch.int32)
        dist.broadcast(z, 0)
        x = torch.tensor(
            list(data) if not rank else [0] * int(z.item()),
            device=w.engine.device,
            dtype=torch.int32,
        )
        dist.broadcast(x, 0)
        return json.loads(bytes(x.cpu().tolist()))

    def left():
        stop = Path("stop").exists() or (board and board.stopping())
        return share(0 if stop else int(deadline - time.time()))

    try:
        start = clock()
        w = create_worker(torch, create, os.environ["DS41_MODEL"])
        sync()
        backend = Inner(w)
        log(
            "ready",
            seconds=clock() - start,
            device=torch.npu.get_device_name(rank),
            free_gib=torch.npu.mem_get_info()[0] / 2**30,
        )
        cases = json.loads(Path("agentx.json").read_text())["cases"]
        epoch = 0
        if manual:
            cases = cases[: int(os.getenv("RSI_CASE_LIMIT", len(cases)))]
        completed = 0
        while left() > 180:
            epoch += 1
            progressed = False
            selected = {}
            for c in cases:
                n = c["n"]
                remaining = left()
                if remaining <= 0:
                    break
                if remaining < n / 95 + 100:
                    continue
                progressed = True
                tag = "%d-%s-%d" % (epoch, c["split"], c["target"])
                ids = proxy(c)
                sig = digest(ids)
                log("case", tag=tag, n=n, hit=c["hit"], input_digest=sig,
                    trace_output=c.get("trace_output", c["output"]), output_tokens=requested_output(c))
                start = clock()
                w.pin(ids[: c["hit"]])
                sync()
                prefix = clock() - start
                start = clock()
                hits = w.prepare([ids])
                anchor = int(w.starts[0][1].item())
                sync()
                if hits != [c["hit"]]:
                    raise ValueError("wrong prefix")
                log("prefill", tag=tag, prefix_s=prefix, first_token_ms=(clock() - start) * 1000)
                count = 32
                ref = backend.sample(Plan(), count)[0]
                if not backend.validate(ref, ref, n):
                    raise ValueError("invalid TP8 packet")
                commits = [
                    int(x) for v, k in zip(ref[:, 0], controls(ref)[:, 0, 1]) for x in v[4 : 4 + k]
                ]
                if w.engine.eos_id in [anchor, *commits]:
                    log("early_eos", tag=tag)
                    continue
                actual = digest([anchor, *commits])

                def compare(a, b, pairs, threshold, stage):
                    records = []
                    for rep in range(pairs):
                        pair = [None, None]
                        for order in range(2):
                            arm = (rep + order) % 2
                            plan = (a, b)[arm]
                            pk, dt = backend.sample(plan, count)
                            if not backend.validate(pk, ref, n):
                                log("mismatch", tag=tag, plan=plan.key())
                                if not arm:
                                    raise RuntimeError("incumbent drift")
                                return False, -1.0, 1.0
                            row = dict(
                                case="agentx",
                                length=n,
                                batch_size=1,
                                tokens=len(commits),
                                accuracy=1,
                                passed=True,
                                input_digest=sig,
                                output_digest=actual,
                                checked_tokens=count * 6,
                                prefix_hit_rate=hits[0] / n,
                                tpot_ms=sum(dt) / len(commits),
                                p95_ms=float(np.percentile(dt, 95)),
                                timing_scope="graph+D2H, p95 per round",
                            )
                            pair[arm] = dict(
                                model="DS41-1017",
                                device="950DT",
                                topology="TP8",
                                rep=rep,
                                order=order,
                                passed=True,
                                accuracy=1,
                                results=[row],
                            )
                            log(
                                "sample",
                                tag=tag,
                                stage=stage,
                                arm=arm,
                                plan=plan.key(),
                                rep=rep,
                                order=order,
                                ms=dt,
                                tokens=len(commits),
                                tpot=row["tpot_ms"],
                                digest=actual,
                            )
                        records.append(pair)
                    verdict = (
                        evaluate_replays(records, dict(min_gain=threshold, max_p95_growth=0.05))
                        if not rank
                        else None
                    )
                    result = share(verdict)
                    log("gate", tag=tag, stage=stage, a=a.key(), b=b.key(), verdict=result)
                    return (
                        result["screen_passed"],
                        result["worst_case_gain"],
                        max(map(abs, result["cases"][0]["paired_ci95"])),
                    )

                def switch(p):
                    start = clock()
                    backend.ensure(p)
                    packet, _ = backend.sample(p, count)
                    ok = backend.validate(packet, ref, n)
                    log("switch", tag=tag, plan=p.key(), ok=ok, seconds=clock() - start)
                    return ok

                base = Plan()
                _, _, noise = compare(base, base, 6, 0, "AA")
                threshold = min(1.0, max(0.002, noise))
                if c["split"] == "screen":
                    if board:
                        board.update("screen", rejected=0, tag=tag, head=base.key())
                    refresh = True
                    s = Search()
                    for i in range(20):
                        if left() < 80:
                            break
                        if refresh or not manual:
                            if board:
                                board.update("profiling", head=s.best.key())
                            local = backend.profile(s.best, count)
                            local["host_fraction"] = float(local["host_fraction"])
                            with (out / f"profile-{rank}.jsonl").open("a") as f:
                                print(json.dumps(dict(tag=tag, i=i, profile=local)), file=f)
                            values = torch.tensor(
                                [
                                    local["graph_ms"],
                                    local["graph_host_ms"],
                                    local["accept"],
                                    local["indexed_fraction"],
                                    local["host_fraction"],
                                    local["tpot_ms"],
                                    *local["layer_us"].values(),
                                ],
                                device=w.engine.device,
                                dtype=torch.float32,
                            )
                            parts = [torch.empty_like(values) for _ in range(8)]
                            dist.all_gather(parts, values)
                            rows = []
                            for part in parts:
                                a = part.cpu().tolist()
                                rows.append(
                                    dict(
                                        graph_ms=a[0],
                                        graph_host_ms=a[1],
                                        accept=a[2],
                                        indexed_fraction=a[3],
                                        host_fraction=a[4],
                                        tpot_ms=a[5],
                                        layer_us=dict(zip(local["layer_us"], a[6:])),
                                    )
                                )
                            profile = share(aggregate(rows) if not rank else None)
                            profile["head"] = s.best.key()
                            refresh = False
                        prop = s.propose(profile)
                        if manual:
                            choice = share(
                                board.wait(
                                    s.best.key(),
                                    [prop[2].key()] if prop else [],
                                    profile=profile,
                                    seen=sorted(s.seen),
                                    target_ms=float(os.getenv("RSI_TARGET_MS", "1")),
                                    gap_ms=profile["tpot_ms"]
                                    - float(os.getenv("RSI_TARGET_MS", "1")),
                                    min_gain=threshold,
                                    suggestion=prop[3] if prop else "inspect trace",
                                )
                                if board
                                else None
                            )
                            op = choice["op"]
                            if op in ("stop", "expired"):
                                if board:
                                    board.finish("stopped" if op == "stop" else "expired")
                                return
                            if op == "next":
                                break
                            if op == "profile":
                                refresh = True
                                continue
                            proposed = tp_plan(choice["candidate"])
                            if proposed.key() in s.seen:
                                if board:
                                    board.update("duplicate", refused=choice)
                                continue
                            prop = (0.0, "external", proposed, choice["why"])
                        if not prop:
                            break
                        p = prop[2]
                        log(
                            "propose",
                            tag=tag,
                            i=i,
                            profile=profile,
                            parent=s.best.key(),
                            candidate=p.key(),
                            why=prop[3],
                            direction=prop[1],
                        )
                        ok, gain = False, -1.0
                        if switch(p):
                            ok, gain, _ = compare(s.best, p, 6, threshold, "screen")
                            if ok:
                                ok, gain, _ = compare(s.best, p, 8, threshold, "confirm")
                        s.decide(prop, ok, gain)
                        if not switch(s.best):
                            raise RuntimeError("restore failed")
                        backend.trim(s.best)
                        log("decision", tag=tag, i=i, **s.history[-1])
                        if board:
                            board.decision(ok, s.best.key(), dict(s.history[-1], id=choice["id"]))
                        if manual:
                            refresh = share(board.state["refresh"] if board else None)
                    selected[c["target"]] = s.best
                if left() <= 0:
                    break
                best = selected.get(c["target"], base)
                if not switch(best):
                    selected[c["target"]] = best = base
                    if not switch(base):
                        raise RuntimeError("baseline restore failed")
                if best != base:
                    ok, _, _ = compare(base, best, 10, threshold, "final")
                    if not ok:
                        selected[c["target"]] = base
                        best = base
                # Separate end-to-end single-request calls. Match tested lookahead depth.
                reference = None
                for plan in [base, best]:
                    sync()
                    t = clock()
                    answer = w.infer(
                        dict(
                            token_ids=ids,
                            max_new_tokens=requested_output(c),
                            plan=backend.ensure(plan),
                            depth=plan.depth,
                        ),
                        ignore_eos=True,
                    )
                    sync()
                    secs = clock() - t
                    seq = answer["token_ids"]
                    if len(seq) != requested_output(c):
                        raise RuntimeError("incomplete fixed-output request")
                    if reference is None:
                        reference = seq
                    log(
                        "request",
                        tag=tag,
                        plan=plan.key(),
                        seconds=secs,
                        tokens=len(seq),
                        tokens_s=len(seq) / secs,
                        card_s_per_token=8 * secs / max(len(seq), 1),
                        match=seq == reference,
                    )
                    if seq != reference:
                        selected[c["target"]] = base
                        log("reject_full", tag=tag)
                backend.trim(base)
                completed += 1
                if board:
                    board.update(
                        "verified" if seq == reference else "rejected",
                        head=best.key() if seq == reference else base.key(),
                    )
            if not progressed:
                break
            if manual:
                break
        log("finished", remaining=left())
        if board:
            terminal = (
                "stopped"
                if board.stopping() or Path("stop").exists()
                else ("finished" if completed == len(cases) and completed else "expired")
            )
            board.finish(terminal, completed=completed, planned=len(cases))
    except BaseException as exc:
        if board:
            board.finish("failed", error=str(exc))
        raise
    finally:
        if w:
            w.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()

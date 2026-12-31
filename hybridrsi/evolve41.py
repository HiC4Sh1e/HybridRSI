"""Single resident DS41 replica. Only trusted, capture-safe method replacements."""
import cProfile
from hashlib import sha256
import json
import os
from pathlib import Path
import pickle
import pstats
import sys
import time
from uuid import uuid4

from .control import aggregate
from .coder import coding_agent
from .evolution import evolve, Reject
from .experiment import _write, evaluate_replays, arm_order, replay_floor
from .outer import Plan
from .rank_decode import agree, max_elapsed
from .sites import Sites
from .timing import Timing


def native_dispatch(original, spec):
    """Trusted, versioned library with an unchanged, explicitly declared ctypes ABI."""
    import ctypes
    path = Path(spec["library"]).resolve(strict=True)
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != spec["sha256"] or digest not in path.name:
        raise ValueError("use a content-addressed library with matching sha256 in its filename")
    if not isinstance(original, ctypes._CFuncPtr) or original.argtypes is None:
        raise ValueError("missing native function signature")
    library = ctypes.CDLL(str(path))
    replacement = getattr(library, spec["symbol"])
    replacement.argtypes = original.argtypes
    replacement.restype = original.restype
    def dispatch(previous, *args):
        return replacement(*args)
    return dispatch


def load_version(body, engine, path=None):
    key = sha256(body.encode()).hexdigest()
    # Triton JIT needs a real source path for inspect.getsourcelines.
    filename = str(path.resolve()) if path else f"<{key}>"
    if path and path.read_bytes() != body.encode():
        raise ValueError("rank-local source mismatch")
    namespace = {"__name__": "_rsi_" + key, "__file__": filename}
    exec(compile(body, namespace["__file__"], "exec"), namespace)
    if "precompile" in namespace:
        namespace["precompile"](engine)
    if "HOT_METHODS" in namespace:
        entries = {}
        for path_name, replacement in namespace["HOT_METHODS"].items():
            owner = engine
            *fields, attr = path_name.split(".")
            for field in fields:
                owner = getattr(owner, field)
            fn = (native_dispatch(getattr(owner, attr), replacement)
                  if isinstance(replacement, dict) else namespace[replacement])
            entries[path_name] = owner, attr, fn
    else:
        entries = namespace["bindings"](engine)
    if not entries:
        raise ValueError("no methods to recapture")
    option = "v" + key
    catalog = {name: (owner, attr, {option: fn})
               for name, (owner, attr, fn) in entries.items()}
    sites = Sites(catalog, key)
    if "read_stages" in namespace:
        sites.read_stages = namespace["read_stages"]
    plan = Plan(bindings=tuple((name, option) for name in sorted(catalog)))
    return sites, plan


def workload(cases, length, proxy):
    targets = sorted({c["target"] for c in cases})
    for target in targets:
        if length and target != int(length):
            continue
        rows = {c["split"]: c for c in cases if c["target"] == target}
        if {"screen", "holdout"} <= rows.keys():
            pair = [(rows[k], proxy(rows[k])) for k in ("screen", "holdout")]
            if pair[0][1] == pair[1][1]:
                raise ValueError("identical screen and holdout")
            return pair
    raise ValueError("need a matched screen and holdout pair")


def device_spans(step, stream, event_factory, sync, limit=512):
    """Eager, inclusive stream spans for observed model calls, never benchmark samples."""
    spans, live = [], {}

    def record(frame, event, arg):
        if event == "return" and id(frame) in live:
            live.pop(id(frame)).record(stream)
        if event != "call" or len(spans) >= limit:
            return
        module = frame.f_globals.get("__name__", "")
        if not module.startswith(("engine.", "hybridinfer.", "_rsi_")):
            return
        code = frame.f_code
        start, end = event_factory(), event_factory()
        spans.append(((code.co_filename, code.co_firstlineno, code.co_name), start, end))
        live[id(frame)] = end
        start.record(stream)

    previous = sys.getprofile()
    try:
        sys.setprofile(record)
        step()
    finally:
        sys.setprofile(previous)
    sync()
    totals = {}
    for key, start, end in spans:
        f, line, method = key
        entry = totals.setdefault(key, dict(kind="inclusive_stream_us", file=f, line=line,
                                            method=method, value=0., calls=0))
        entry["value"] += start.elapsed_time(end)*1000
        entry["calls"] += 1
    return dict(truncated=len(spans) >= limit,
                rows=sorted(totals.values(), key=lambda x: -x["value"])[:40])


class Replica:
    capabilities = dict(tier="graph", resident=True, supports=["bindings", "HOT_METHODS", "ctypes same ABI", "precompile", "graph recapture"])
    required = {"bindings": 1}
    contract = (
        "Minimize DS41 TP8 graph+D2H ms/committed token. Return a full module defining "
        "bindings(engine) -> {site_name: (owner_instance, method_name, replacement)}. "
        "Alternatively define HOT_METHODS mapping engine-relative dotted method paths to replacement function names (strings). "
        "For an unchanged ctypes ABI use a descriptor {library,sha256,symbol} as the value, "
        "with the full library digest in its filename. "
        "replacement(original_bound_method, *args, **kwargs) must be capture-safe, "
        "preserve stream, shapes, packet, KV and collective ordering. Pure factory only. "
        "Only methods executed by engine._graph_step_body are eligible. Python timings "
        "are host evidence. Inclusive eager spans can overlap or include launch gaps. "
        "Hardware counters are duration-weighted over valid calls. Treat hypotheses as leads only. "
        "Check coverage, shape and rank. Verify changes with clean paired replays. "
        "Preserve all prior useful changes. For Triton-Ascend use a module-level @triton.jit kernel, "
        "and optional precompile(engine) before capture. No input mutation or collectives in precompile. "
        "No CUDA assumptions. Report compilation cost as part of the measured update.")

    def __init__(self, inner, pair, rank, share, log):
        self.inner, self.pair, self.rank = inner, pair, rank
        self.share, self.log = share, log
        self.head, self.plan, self.sites = "default", Plan(), inner.sites
        self.device = inner.e.device
        self.current = None
        self.references = {}
        self.count = 32
        self.timing = Timing(None)
        self.snapshot_root = self.metric = None
        self.saved = set()
        self.reference_keys = {}
        self.resident_key = None
        self.kv_stats = dict(resident=0, restored=0, cold=0, invalid=0)
        self.distributed = False
        self.scale_lengths = []
        self.calibration = {}
        self.scale_cache = {}
        self.auto_scale = False
        self.anchor = None
        self.incremental = True

    def prefix_key(self, ids):
        # Only the immutable prefill prefix is shareable across decode bindings.
        cache = getattr(self.inner.w, "cache", None)
        identity = getattr(cache, "identity", None)
        scope = getattr(self, "scope", {})
        return sha256(json.dumps([identity, scope, ids], sort_keys=True, default=str,
                                 separators=(",", ":")).encode()).hexdigest()

    def ensure_prefix(self, index, ids, split):
        key = self.prefix_key(ids)
        cache = getattr(self.inner.w, "cache", None)
        hit = self.current == index and self.resident_key == key
        error = None
        if hit and callable(getattr(cache, "match", None)):
            try:
                hit = cache.match(ids) == len(ids)
            except Exception as exc:
                error = exc
        # One rank missing the prefix forces all ranks through pin/restore.
        try:
            agree([key, hit], device=self.device, error=error)
        except RuntimeError as exc:
            if str(exc) != "inconsistent decode update across ranks":
                raise
            agree(key, device=self.device)
            hit = False
        if hit:
            self.kv_stats["resident"] += 1
            return
        if self.reference_keys.get(index) != key:
            self.references.pop(index, None)
        self.pin(ids, split)
        self.reference_keys[index] = key
        self.current, self.resident_key = index, key

    def pin(self, ids, split):
        w = self.inner.w
        root = self.snapshot_root
        key = self.prefix_key(ids)
        start = time.monotonic()
        if root:
            agree([key, key in self.saved], device=self.device)
        if root and key in self.saved:
            with self.timing.measure("prefix_restore"):
                error = fatal = None
                try:
                    w.load_prefixes([(root / key, ids)])
                    if w.cache.match(ids) != len(ids):
                        raise ValueError("incomplete prefix restore")
                except (ValueError, KeyError, TypeError, OSError, EOFError, pickle.UnpicklingError) as exc:
                    error = exc
                except Exception as exc:
                    # Do not recover from a device/runtime fault. Every rank must stop.
                    fatal = exc
                agree(key, device=self.device, error=fatal)
                try:
                    agree(key, device=self.device, error=error)
                except RuntimeError as exc:
                    if not str(exc).startswith("decode update refused"):
                        raise
                    # Every rank discards partial state before collective prefill.
                    w.unpin()
                    self.saved.remove(key)
                    self.kv_stats["invalid"] += 1
                    self.log("snapshot_invalid", split=split, reason=str(exc))
                else:
                    self.kv_stats["restored"] += 1
                    self.log("prefix_restore", split=split, seconds=time.monotonic()-start)
                    return
        with self.timing.measure("prefix_pin"):
            w.pin(ids)
        self.kv_stats["cold"] += 1
        self.log("prefix_pin", split=split, seconds=time.monotonic()-start)
        if root and ids:
            start = time.monotonic()
            with self.timing.measure("prefix_store"):
                # Native store includes TP barriers and atomic rank files.
                w.cache.store(root / key)
                self.saved.add(key)
            self.log("prefix_store", split=split, seconds=time.monotonic()-start)

    def counters(self, slow):
        from .profiling import start_probe, finish_probe
        batch = self.trace_root / (self.share(uuid4().hex) if self.distributed else uuid4().hex)
        folder = batch / str(self.rank)
        capture = {} if self.distributed else None
        probe = None
        data = dict(status="unavailable", rows=[])
        if self.distributed or self.rank == slow:
            try:
                probe = start_probe(folder, self.metric)
            except Exception as exc:
                data.update(error=str(exc)[:300])
        # Align the measurement start even when profiler setup is asymmetric.
        if self.distributed:
            import torch.distributed as dist
            dist.barrier()
        # Every rank executes the same replay even if the profiler is unavailable.
        try:
            if not self.witness(self.plan):
                raise RuntimeError("counter replay drift")
        finally:
            if probe is not None:
                try:
                    data = finish_probe(probe, folder, self.meta["tokens"], expected_replays=self.count,capture=capture)
                except Exception as exc:
                    data.update(status="export_failed", error=str(exc)[:300])
        if self.distributed:
            from .distributed_trace import combine
            from .experiment import _write
            import torch.distributed as dist
            try:
                if data.get("timeline_status") == "graph_estimate":
                    capture.update(rank=self.rank,rows=data["rows"],tokens=self.meta["tokens"],
                                   coverage=data["model"]["coverage"])
                    _write(batch/f"rank-{self.rank}.json", capture)
            except OSError as exc:
                data["export_error"] = str(exc)
            dist.barrier()
            if self.rank == slow:
                try:
                    data["model"] = combine(batch,slow,self.meta["tokens"],dist.get_world_size())
                    data["timeline_status"] = "multi_rank_estimate"
                except (OSError,ValueError,TypeError,KeyError,IndexError) as exc:
                    data["distributed_error"] = str(exc)[:240]
        return dict(data, rank=slow, requested=self.metric)

    def prepare(self, index):
        from hybridinfer.ds41 import digest, sync
        from hybridinfer.ds41_runtime import controls
        c, ids = self.pair[index]
        w = self.inner.w
        self.ensure_prefix(index, ids[:c["hit"]], c["split"])
        with self.timing.measure("suffix_prepare"):
            hits = w.prepare([ids])
            sync()
        agree(hits, device=self.device)
        if hits != [c["hit"]]:
            raise RuntimeError("prefix mismatch")
        if index not in self.references:
            packet, _ = self.inner.sample(Plan(), self.count)
            anchor = int(w.starts[0][1].item())
            commits = [int(x) for v, k in zip(packet[:, 0], controls(packet)[:, 0, 1])
                       for x in v[4:4+k]]
            agree([anchor, digest(commits), digest(ids)], device=self.device)
            if (not commits or w.engine.eos_id in [anchor, *commits]
                    or not self.inner.validate(packet, packet, c["n"])):
                raise RuntimeError("invalid reference")
            self.references[index] = (packet.copy(), dict(
                case=c["split"], length=c["n"], batch_size=1, tokens=len(commits),
                input_digest=digest(ids), output_digest=digest([anchor, *commits]),
                checked_tokens=self.count * 6, prefix_hit_rate=hits[0]/c["n"],
                timing_scope="graph+D2H, p95 per round", passed=True, accuracy=1))
        self.ref, self.meta = self.references[index]

    def witness(self, plan):
        packet, _ = self.inner.sample(plan, self.count)
        return self.inner.validate(packet, self.ref, self.meta["length"])

    def profile(self):
        import torch
        import torch.distributed as dist
        self.prepare(0)
        if not self.witness(self.plan):
            raise RuntimeError("incumbent drift")
        local = self.inner.profile(self.plan, self.count, (self.ref, self.meta["length"]))
        # Separate Python probe from both the device probe and the clean graph.
        probe = cProfile.Profile()
        with torch.inference_mode(), self.inner.binding(self.plan):
            self.inner.w.reset(1, "tp8")
            probe.runcall(self.inner.e._graph_step_body)
        from hybridinfer.ds41 import sync
        sync()
        with torch.inference_mode(), self.inner.binding(self.plan):
            self.inner.w.reset(1, "tp8")
            spans = device_spans(self.inner.e._graph_step_body, self.inner.e.stream,
                                 lambda: torch.npu.Event(enable_timing=True), sync)
        host = [dict(kind="python_self_ms", file=f, line=line, method=name,
                     value=own*1000, calls=calls)
                for (f, line, name), (_, calls, own, _, _) in pstats.Stats(probe).stats.items()
                if own > 0]
        host.sort(key=lambda x: -x["value"])
        # Fixed-size numeric reduction; no pickle collectives.
        keys = ["graph_ms", "graph_host_ms", "accept", "indexed_fraction",
                "host_fraction", "tpot_ms", "eager_probe_ms"]
        layers, sites = sorted(local["layer_us"]), sorted(local["site_us"])
        values = torch.tensor([float(local[k]) for k in keys] +
                              [local["layer_us"][k] for k in layers] +
                              [local["site_us"][k] for k in sites], device=self.device)
        parts = [torch.empty_like(values) for _ in range(8)]
        dist.all_gather(parts, values)
        rows = []
        for part in parts:
            v = part.tolist()
            rows.append(dict(zip(keys, v), layer_us=dict(zip(layers, v[len(keys):])),
                             site_us=dict(zip(sites, v[len(keys)+len(layers):]))))
        report = aggregate(rows)
        report.pop("inspect", None)
        slow = report["critical_graph_rank"]
        # The rank with the longest graph can differ from the host reading tokens.
        # Broadcast bounded diagnostic JSON, never pickled Python objects.
        hardware = None
        if self.metric:
            with self.timing.measure("hardware_probe"):
                hardware = self.counters(slow)
        raw = json.dumps([spans, host[:40], hardware], allow_nan=False).encode() if self.rank == slow else b""
        size = torch.tensor([len(raw)], dtype=torch.int32, device=self.device)
        dist.broadcast(size, slow)
        buffer = torch.tensor(list(raw) if self.rank == slow else [0]*int(size.item()),
                              dtype=torch.int32, device=self.device)
        dist.broadcast(buffer, slow)
        spans, host, hardware = json.loads(bytes(buffer.cpu().tolist()))
        for i, metrics in enumerate(rows):
            self.log("rank_profile", rank=i, metrics=metrics, head=self.head)
        hotspots = [dict(kind=k, value=report[k]) for k in
                    ("host_fraction", "indexed_fraction", "accept", "graph_ms", "tpot_ms")]
        for kind in ("layer_us", "site_us"):
            hotspots.extend(dict(kind=kind, site=k, value=v)
                            for k, v in report[kind].items() if v > 0)
        if hardware:
            if "model" in hardware:
                report["timeline_unit"] = "us/token"
                model = hardware["model"]
                offset = len(hotspots)
                model["sites"] = {int(i)+offset:v for i,v in model["sites"].items()}
                from .routes import remap
                remap(model,offset)
                for pair in model["joint"] + model.get("scenarios",[]):
                    pair["sites"] = [i+offset for i in pair["sites"]]
            hotspots.extend(hardware.pop("rows"))
            report["hardware"] = hardware
        # Gate timings come from rank zero, independently of the slowest graph rank.
        report.update(head=self.head, ranks=rows, workload=self.meta,
                      measurement_rank=0, measured_tpot_ms=rows[0]["tpot_ms"],
                      committed_per_round=self.meta["tokens"]/self.count,
                      probe_rank=slow, per_round_ms=rows[0]["graph_host_ms"]/self.count,
                      graph_skew_ms=max(x["graph_ms"] for x in rows)-min(x["graph_ms"] for x in rows),
                      spans_truncated=spans["truncated"],
                      hotspots=hotspots + spans["rows"] + host)
        report.update(self.calibration)
        if self.scale_lengths and self.head not in self.scale_cache and (not self.auto_scale or self.head=="default"):
            from .scaling import measure
            with self.timing.measure("scaling"):
                points = measure(self,self.scale_lengths)
                for point in points:
                    names = sorted(point["layer_us"])
                    durations = torch.tensor([point["layer_us"][k] for k in names],device=self.device)
                    dist.all_reduce(durations,op=dist.ReduceOp.MAX)
                    point["layer_us"] = dict(zip(names,durations.tolist()))
                self.scale_cache[self.head] = self.share(points)
        if self.head in self.scale_cache:
            report["scaling_samples"] = self.scale_cache[self.head]
            report["scaling_boundary"] = "max rank layer medians, rank zero TPOT"
        self.log("profile", profile=report)
        return report

    def probe(self, target):
        old = self.metric, self.distributed, self.scale_lengths, self.auto_scale
        try:
            metric = target["probe"]
            self.distributed = metric == "Distributed"
            if metric == "Scaling":
                self.auto_scale = False
                n = self.pair[0][0]["n"]
                self.scale_lengths = self.scale_lengths or [n//4,n//2]
                self.scale_cache.pop(self.head,None)
            else:
                self.metric = "PipeUtilization" if self.distributed else metric
            return self.profile()
        finally:
            self.metric,self.distributed,self.scale_lengths,self.auto_scale = old

    def diagnose_kernel(self, body, path):
        from .kernel_probe import diagnose
        return diagnose(self,body,path)

    def switch(self, body, row):
        start = time.perf_counter()
        error = manifest = None
        try:
            with self.timing.measure("load_precompile"):
                sites, plan = load_version(body, self.inner.e, getattr(self, "candidate_path", None))
            # Exercise installation/removal before anyone enters graph capture.
            with sites.bind(plan.bindings):
                pass
            manifest = [sites.revision, plan.key(),
                        [(name, type(owner).__qualname__, attr)
                         for name, (owner, attr, _) in sorted(sites.catalog.items())]]
        except Exception as exc:
            error = exc
        try:
            agree(manifest, device=self.device, error=error)
        except RuntimeError as exc:
            if not str(exc).startswith(("decode update refused", "inconsistent decode")):
                raise
            raise Reject(self.share(str(error or exc))) from exc
        self.inner.sites = sites
        # A device or collective fault during capture invalidates the process group.
        with self.timing.measure("graph_capture"):
            self.inner.ensure(plan)
        ok = self.witness(plan) and plan.graph_key not in self.inner.inactive
        elapsed = max_elapsed(start, self.device)
        row["update"] = dict(tier="graph", seconds=elapsed, witness=ok, plan=plan.key())
        row["update"].update(pid=os.getpid(), revision=sites.revision, capture=sites.capture_calls,
                             bindings=manifest[2], evidence_scope="local capture and packet witness")
        self.log("switch", **row["update"])
        if not ok:
            raise Reject("inactive binding or incorrect packet")
        self.pending = (sites, plan)

    def compare(self, other, count, floor, stage):
        import numpy as np
        pairs = []
        for rep in range(count):
            pair = [None, None]
            for order, j in enumerate(arm_order(rep)):
                p = (self.plan, other)[j]
                pk, dt = self.inner.sample(p, self.count)
                if not self.inner.validate(pk, self.ref, self.meta["length"]):
                    if not j or other == self.plan:
                        raise RuntimeError("baseline changed during replay")
                    raise Reject("candidate packet mismatch")
                result = dict(self.meta, tpot_ms=sum(dt)/self.meta["tokens"],
                              p95_ms=float(np.percentile(dt, 95)))
                pair[j] = dict(model="DS41-1017", device="950DT", topology="TP8",
                               rep=rep, order=order, passed=True, accuracy=1, results=[result])
                self.log("sample", stage=stage, plan=p.key(), rep=rep, order=order, ms=dt,
                         result=result)
            pairs.append(pair)
        gates = dict(min_gain=floor, max_p95_growth=.05, max_tail_violation_rate=.25)
        verdict = self.share(evaluate_replays(pairs, gates) if not self.rank else None)
        self.log("gate", stage=stage, verdict=verdict)
        return verdict

    def local_pair(self, candidate, layer):
        import torch
        import torch.distributed as dist
        samples = {}
        # Replay the same prefix and compare the maximum across ranks for each eager sample.
        try:
            self.prepare(0)
            for label, sites, plan in (("before",self.sites,self.plan),
                                       ("after",self.pending[0],candidate)):
                self.inner.sites = sites
                data = self.inner.profile(plan, self.count, (self.ref, self.meta["length"]))
                values = torch.tensor(data["layer_samples_us"][layer],device=self.device)
                dist.all_reduce(values, op=dist.ReduceOp.MAX)
                samples[label] = values.tolist()
        finally:
            self.inner.sites = self.pending[0]
        return dict(samples, boundary="eager indexed layer "+layer+" max rank")

    def trial(self, body, path, row):
        row["stage"] = "switch"
        self.candidate_path = path
        with self.timing.measure("switch"):
            self.switch(body, row)
        _, candidate = self.pending
        self.validate_candidate(candidate, row, self.incremental)

    def validate_candidate(self, candidate, row, exploratory):
        from hybridinfer.ds41 import digest
        for index, (c, ids) in enumerate(self.pair):
            split = c["split"]
            row["stage"] = split + "_correctness"
            if index:
                self.prepare(index)
            if not self.witness(candidate):
                raise Reject("incorrect packet on " + split)
            with self.timing.measure(split + "_full_request"):
                outputs = []
                for plan in (self.plan, candidate):
                    answer = self.inner.w.infer(dict(token_ids=ids, max_new_tokens=c["output"],
                                                     plan=self.inner.ensure(plan), depth=plan.depth))
                    outputs.append(answer["token_ids"])
                row[split+"_outputs"] = [digest(seq) for seq in outputs]
                agree(row[split+"_outputs"], device=self.device)
                if not outputs[0] or outputs[0] != outputs[1]:
                    raise Reject("full request mismatch on " + split)
            self.prepare(index)
            row["stage"] = split + "_AA"
            with self.timing.measure(split + "_AA"):
                aa = self.compare(self.plan, 6, 0, split + "_AA")
            row[split+"_noise"] = aa["cases"][0]["paired_ci95"]
            floor = replay_floor(aa["cases"][0])
            row[split+"_floor"] = floor
            noise = max(map(abs,row[split+"_noise"]))
            if exploratory and not index:
                row["exploration_floor"] = noise
            for stage, count in ([("screen", 6), ("confirm", 8)] if not index else [("holdout", 10)]):
                row["stage"] = stage
                with self.timing.measure(stage):
                    threshold = noise if exploratory and not index else floor
                    row[stage] = self.compare(candidate, count, threshold, stage)
                    first = row[stage]["cases"][0]
                    if (exploratory and stage=="screen" and first.get("rejections")==["min_gain"]
                            and first.get("gain",0)>threshold and first["paired_ci95"][0]<=threshold):
                        # One fresh, longer screen. Never pick the better of the two.
                        row["initial_screen"] = row[stage]
                        row[stage] = self.compare(candidate, 12, threshold, "screen_retry")
                if not row[stage]["screen_passed"]:
                    reasons = row[stage]["cases"][0]["rejections"]
                    site = row.get("direction",{}).get("evidence",{})
                    if (exploratory and reasons==["min_gain"] and site.get("kind")=="layer_us"
                            and str(site["site"]) in row.get("changed_layers",[])):
                        with self.timing.measure("local_probe"):
                            row["local_samples"] = self.local_pair(candidate, site["site"])
                    raise Reject(stage + " rejected " + str(reasons))
            if exploratory and not index and (self.anchor is not None or any(
                    noise < row[k]["cases"][0]["paired_ci95"][0] <= floor for k in ("screen","confirm"))):
                row["temporary"] = True
                break
        self.prepare(0)
        if not self.witness(candidate):
            raise Reject("final screen witness failed")

    def checkpoint(self):
        if self.anchor is None:
            self.anchor = self.head, self.plan, self.sites

    def settle(self, record, verify):
        """Rebuild the pinned formal graph before comparing the whole branch."""
        challenger = self.head, self.plan, self.sites
        self.head, self.plan, self.sites = self.anchor
        self.inner.sites = self.sites
        self.prepare(0)
        if not self.witness(self.plan) or self.plan.graph_key in self.inner.inactive:
            raise RuntimeError("formal checkpoint no longer reproducible")
        try:
            if not verify:
                raise Reject("budget exhausted or review aborted")
            self.inner.sites = challenger[2]
            self.validate_candidate(challenger[1],record,False)
        except Reject as exc:
            self.restore(self.head)
            record.update(accepted=False,lesson=str(exc))
        else:
            self.head, self.plan, self.sites = challenger
            self.inner.trim(self.plan)
            record.update(accepted=True,lesson="cumulative improvement verified")
        self.anchor = None

    def commit(self, digest):
        sites, plan = self.pending
        agree([self.head, digest, plan.key()], device=self.device)
        if sites.revision != digest:
            raise RuntimeError("stale staged code")
        self.inner.trim(plan)
        self.sites, self.plan, self.head = sites, plan, digest
        self.pending = None

    def restore(self, head):
        self.inner.sites = self.sites
        self.pending = None
        self.prepare(0)
        if self.head != head or not self.witness(self.plan):
            raise RuntimeError("failed to restore incumbent")
        self.inner.trim(self.plan)


def run(inner, cases, proxy, out, deadline, rank, share, log):
    pair = workload(cases, os.getenv("RSI_LENGTH"), proxy)
    rounds = int(os.getenv("RSI_ROUNDS", "20"))
    if rounds < 1:
        raise ValueError("positive attempt budget required")
    root = out / "evolve"
    if not rank:
        root.mkdir(exist_ok=False)
    session = share(uuid4().hex)
    sequence = 0

    def remaining():
        if Path("stop").exists() or (root / "stop").exists():
            return 0
        return deadline - time.time() - 65

    # A coding turn can outlast the HCCL watchdog. Poll a shared local file
    # instead of parking non-leader ranks in a device collective.
    def leader(fn):
        nonlocal sequence
        sequence += 1
        path = root / (session + ".reply")
        if not rank:
            try:
                reply = dict(seq=sequence, value=fn())
            except Exception as exc:
                reply = dict(seq=sequence, error=repr(exc))
            _write(path, reply)
        while True:
            if path.exists():
                reply = json.loads(path.read_text(encoding="utf-8"))
                if reply["seq"] == sequence:
                    break
            if time.time() >= deadline:
                raise TimeoutError("leader lost")
            time.sleep(.1)
        share(None)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["value"]

    agent = None

    def connect():
        nonlocal agent
        writer = os.environ["RSI_CODER"]
        agent = coding_agent(os.getenv("RSI_ANALYST") or writer, root, remaining, writer)

    leader(connect)
    backend = Replica(inner, pair, rank, share, log)
    from .goals import plan
    goal = leader(lambda: plan(os.getenv("RSI_GOAL"), focus=os.getenv("RSI_FOCUS"),
                               strict=os.getenv("RSI_STRICT_FOCUS") == "1"))
    if goal["tp"] not in (None, 8) or goal["mode"] != "optimize":
        raise ValueError("DS41 resident runner is TP8 only. Adapt the engine before launch.")
    backend.goal = dict(goal, phase="optimize", tp=8)
    backend.incremental = share(os.getenv("RSI_INCREMENTAL","1")=="1")
    from .experiment import _digest
    import torch
    backend.scope = dict(device=torch.npu.get_device_name(rank), topology="TP8", batch=1,
                         model=_digest(os.environ["DS41_MODEL"]), metric="graph+D2H/tokens",
                         workload=_digest(pair), plugin=inner.sites.revision)
    if goal["text"] or goal["focus"]:
        backend.scope["goal"] = backend.goal
    hardware_id = share(os.getenv("RSI_HARDWARE_ID"))
    if hardware_id:
        backend.scope["environment"] = hardware_id
    backend.metric = share(os.getenv("RSI_AIC_METRICS", "PipeUtilization"))
    backend.trace_root = root / "traces"
    if backend.metric and backend.metric not in {"PipeUtilization", "Memory", "L2Cache", "MemoryAccess"}:
        raise ValueError("unsupported RSI_AIC_METRICS")
    from .hardware import calibrate
    def calibration():
        base = Path(os.getenv("RSI_MEMORY") or root.parent/"experience")/"performance"
        try:
            return calibrate(base,backend.scope,backend.device)
        except (OSError,ValueError,RuntimeError) as exc:
            return dict(error=str(exc)[:240])
    if share(os.getenv("RSI_CALIBRATE","1")) == "1":
        info = leader(calibration)
        backend.calibration = dict(hardware_profile=info,calibration=info.get("calibration",{}))
        backend.scope["calibration_id"] = info.get("key")
    backend.distributed = share(os.getenv("RSI_DISTRIBUTED","1")) == "1"
    lengths = share(os.getenv("RSI_SCALE_LENGTHS","auto"))
    if lengths == "auto":
        backend.auto_scale = True
        n = pair[0][0]["n"]
        if share(remaining() > 900) and n >= 16384:
            backend.scale_lengths = [n//4,n//2]
    else:
        backend.scale_lengths = [int(x) for x in lengths.split(",") if x][:2]
    cache = getattr(inner.w, "cache", None)
    supported = all(callable(getattr(owner, name, None)) for owner, name in (
        (cache, "store"), (cache, "match"), (inner.w, "load_prefixes"), (inner.w, "unpin")))
    cache_path = share(os.getenv("RSI_PREFIX_DIR"))
    if not cache_path and share(os.getenv("RSI_KV_REUSE", "auto") == "auto" and supported):
        cache_path = str(root)
    if cache_path:
        import tempfile
        def allocate():
            base = Path(cache_path).resolve(strict=True)
            return tempfile.mkdtemp(prefix="rsi-", dir=base)
        agree([session, backend.scope, getattr(cache, "identity", None)],
              device=backend.device, error=None if supported else ValueError("missing snapshot API"))
        backend.snapshot_root = Path(leader(allocate))
    try:
        result = evolve(backend, agent, root, rounds, lambda: share(int(remaining())), leader)
    finally:
        if backend.snapshot_root and not rank:
            import shutil
            shutil.rmtree(backend.snapshot_root, ignore_errors=True)
    log("finished", **result)
    return result

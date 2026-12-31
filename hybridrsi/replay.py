"""Offline, single-owner policy evolution. Only load reviewed workspace code."""
import cProfile
from copy import deepcopy
from contextlib import contextmanager
import inspect
import math
import pstats
from statistics import median
import textwrap
import time
from uuid import uuid4

from .experiment import _digest, _interval, arm_order


@contextmanager
def checkpoint(engine):
    """The backend must include all mutable inference state in this snapshot."""
    state = deepcopy(engine.export_state())
    try:
        yield
    finally:
        try:
            engine.import_state(deepcopy(state))
            if engine.health() is not True or _digest(engine.export_state()) != _digest(state):
                raise ValueError("state changed")
        except Exception as exc:
            # Escape the worker's recoverable command handler. Never reuse poisoned state.
            raise SystemExit("checkpoint restoration failed") from exc


def replay(engine, fn, requests, repeats=1, profiler=None):
    timings, evidence = [], []
    metric = getattr(engine, "measurement_metric", "request-ms")
    sync = getattr(engine, "synchronize", lambda: None)
    for _ in range(repeats):
        with checkpoint(engine):
            sync()
            data = deepcopy(requests)
            start = time.perf_counter()
            if profiler:
                profiler.enable()
            try:
                if metric == "tpot-ms":
                    results, latency = [], []
                    for r in data:
                        engine.last_request_metrics = {}
                        results.append(fn(engine, r))
                        value = engine.last_request_metrics.get("tpot_ms")
                        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                            raise ValueError("missing per-request TPOT")
                        latency.append(value)
                else:
                    results = [fn(engine, r) for r in data]
                sync()
            finally:
                if profiler:
                    profiler.disable()
            timings.append(sum(latency)/len(latency) if metric == "tpot-ms" else (time.perf_counter() - start) * 1000)
            for row in results:
                if not isinstance(row, dict) or not row.get("token_ids"):
                    raise ValueError("missing output tokens")
            evidence.append(_digest([results, engine.export_state()]))
    if len(set(evidence)) != 1:
        raise ValueError("nondeterministic output or state")
    return dict(digest=evidence[0], ms=timings, metric=metric)


def profile(engine, policy, requests):
    fn, head = policy
    target = engine.infer if head == "default" else fn
    src, start = inspect.getsourcelines(target)
    filename = inspect.getsourcefile(target)
    profiler = cProfile.Profile()
    sample = replay(engine, fn, requests, 3, profiler)
    rows = []
    for (file, line, name), (_, calls, own, cumulative, _) in pstats.Stats(profiler).stats.items():
        rows.append(dict(file=file, line=line, name=name, calls=calls,
                         self_ms=own*1000, cumulative_ms=cumulative*1000))
    return dict(head=head, last_request=getattr(engine, "last_request_metrics", None), nonce=uuid4().hex, digest=sample["digest"],
                source=textwrap.dedent("".join(src)), file=filename, start=start,
                hotspots=sorted(rows, key=lambda row: -row["self_ms"]))


def measure(supervisor, path, digest, requests, pairs, floor, candidate_id=None, *, switched=False, restart=False, metric="request-ms", parent_id=None):
    arms = [[], []]
    for i in range(pairs):
        for j in arm_order(i):
            worker = supervisor._previous if restart and not j else supervisor._active
            sample = worker.call("trial", path=path if j else None, requests=requests,
                                 repeats=3, previous=switched and not restart and not j)
            if sample["metric"] != metric:
                raise ValueError("measurement metric changed")
            if switched and not restart and parent_id is not None:
                if sample["policy"] != (candidate_id if j else parent_id):
                    raise ValueError("unexpected resident version during paired replay")
            if j and path and sample["policy"] != candidate_id:
                raise ValueError("candidate file drift")
            if sample["digest"] != digest:
                raise ValueError("output, prefix or post-request state mismatch")
            arms[j].append(sample["ms"])
    a, b = [[median(batch) for batch in arm] for arm in arms]
    interval = _interval(a, b)
    # Bound frequent stalls as well as central tendency.
    spikes = sum(max(y) > 1.05 * max(x) for x, y in zip(*arms))
    return dict(ms=arms, metric=metric, ci95=interval, gain=1-sum(b)/sum(a), spikes=spikes,
                passed=interval[0] > floor and spikes * 3 < pairs)

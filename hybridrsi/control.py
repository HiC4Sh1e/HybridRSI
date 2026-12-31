"""Mode A: local single-writer board, versioned requests and auditable receipts."""

import json
import os
import threading
import time
from pathlib import Path
from uuid import uuid4

from .experiment import _write
from .outer import LAYERS, Plan

FINAL = {"finished", "stopped", "failed", "expired"}
BOARD = "shared_board.json"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def status(root):
    s = read(root / BOARD)
    age = time.time() - s["progress_at"]
    s["progress_age_s"] = round(age, 1)
    if s["stage"] not in FINAL:
        s["remaining_s"] = max(0, int(s["deadline"] - time.time()))
        if time.time() - s["heartbeat"] > 45:
            s["alert"] = "heartbeat lost: inspect worker and lease"
        elif s["stage"] == "waiting":
            s["alert"] = "agent decision required"
        elif age > (1800 if s["stage"] in ("load", "prefill") else 180):
            s["alert"] = "no stage progress: inspect logs before retry"
    return s


def submit(root, op, candidate="", why="", expected=None):
    s = status(root)
    if s["stage"] in FINAL:
        raise ValueError("session ended")
    if op != "stop" and (s["stage"] != "waiting" or expected != s["revision"]):
        raise ValueError("refresh board before submitting")
    if op == "try" and not (candidate and why.strip()):
        raise ValueError("supply candidate and hypothesis")
    rid = uuid4().hex
    _write(
        root / "inbox" / f"{time.time_ns()}-{rid}.json",
        dict(id=rid, op=op, revision=s["revision"], candidate=candidate, why=why),
    )
    return rid


def tp_plan(key):
    if len(key) != 9 or key[7] != "d":
        raise ValueError("expected seven variant digits followed by d1 or d2")
    return Plan(tuple(map(int, key[:7])), int(key[8]))


def guidance(profile, rejected):
    """Hints only. Never dispatch a trial without an external hypothesis."""
    if rejected >= 3:
        return "Review rejected hypotheses and inspect source before changing direction"
    if "host_self_ms" in profile:
        hot = profile["host_self_ms"]
        if not hot:
            return "Check profiler coverage and package paths"
        _, file, line, fn = hot[0]
        return f"Inspect {file}:{line} {fn} for per-request work and launch overhead; verify with clean pairs"
    if profile["accept"] < 0.6:
        return "Check draft acceptance and committed token counts before tuning graph latency"
    if profile["host_fraction"] > profile["indexed_fraction"]:
        return "Compare pipeline depths while holding all layer choices fixed"
    layer = profile["hot_layer"]
    rank = profile["skew"][layer]["rank"]
    return (
        f"Isolate indexed attention at layer {layer}, inspect rank {rank} and verify across ranks"
    )


_PROFILE_FIELDS = ("graph_ms", "graph_host_ms", "accept", "indexed_fraction", "host_fraction", "tpot_ms")


def pack_profile(row):
    return [row[k] for k in _PROFILE_FIELDS] + [row["layer_us"][str(i)] for i in LAYERS]


def unpack_profile(values):
    n = len(_PROFILE_FIELDS)
    return dict(zip(_PROFILE_FIELDS, values[:n], strict=True),
                layer_us=dict(zip(map(str, LAYERS), values[n:], strict=True)))


def aggregate(rows):
    if len(rows) != 8:
        raise ValueError("missing rank")
    slow = max(range(8), key=lambda i: rows[i]["graph_ms"])
    result = dict(rows[slow])
    result["layer_us"] = {}
    result["skew"] = {}
    for layer in map(str, LAYERS):
        x = [r["layer_us"][layer] for r in rows]
        result["layer_us"][layer] = max(x)
        result["skew"][layer] = dict(low=min(x), mean=sum(x) / 8, high=max(x), rank=x.index(max(x)))
    result["critical_graph_rank"] = slow
    result["hot_layer"] = max(result["layer_us"], key=result["layer_us"].get)
    result["inspect"] = (
        "engine/ops_attn.py"
        if result["indexed_fraction"] >= result["host_fraction"]
        else "hybridinfer/ds41_runtime.py"
    )
    if result["accept"] < 0.6:
        result["inspect"] = "engine/backbone.py: DSpark acceptance"
    return result


class Board:
    def __init__(self, root, deadline, backend):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "inbox").mkdir(mode=0o700)
        self.lock = threading.Lock()
        self.closed = threading.Event()
        self.state = dict(
            pid=os.getpid(),
            deadline=deadline,
            backend=backend,
            revision=0,
            head=None,
            rejected=0,
            rounds=0,
        )
        self.update("load")
        threading.Thread(target=self._pulse, daemon=True).start()

    def _pulse(self):
        while not self.closed.wait(8):
            with self.lock:
                self.state["heartbeat"] = time.time()
                _write(self.root / BOARD, self.state)

    def update(self, stage, **changes):
        with self.lock:
            now = time.time()
            self.state.update(stage=stage, heartbeat=now, progress_at=now, **changes)
            if stage in FINAL:
                self.closed.set()
            _write(self.root / BOARD, self.state)
            with (self.root / "ledger.jsonl").open("a", encoding="utf8") as f:
                print(json.dumps(self.state, ensure_ascii=False, allow_nan=False), file=f)

    def finish(self, stage="finished", **changes):
        self.update(stage, **changes)
        for path in self.root.glob("inbox/*.json"):
            path.rename(path.with_suffix(".expired"))

    def decision(self, accepted, head, result):
        streak = 0 if accepted else self.state["rejected"] + 1
        self.update(
            "decision",
            head=head,
            rounds=self.state["rounds"] + 1,
            rejected=streak,
            last=result,
            accepted=accepted,
            advice="change direction and inspect sources" if streak >= 3 else "review evidence",
            refresh=accepted or streak % 3 == 0,
        )

    def stopping(self):
        for path in self.root.glob("inbox/*.json"):
            try:
                if read(path).get("op") == "stop":
                    return True
            except (ValueError, AttributeError):
                continue
        return False

    def wait(self, head, options, **evidence):
        until = min(self.state["deadline"], time.time() + int(os.getenv("RSI_MAX_WAIT", "240")))
        if "profile" in evidence:
            if evidence["profile"]["head"] != head:
                raise ValueError("profile belongs to another head")
            evidence["direction"] = guidance(evidence["profile"], self.state["rejected"])
        self.update(
            "waiting",
            head=head,
            revision=self.state["revision"] + 1,
            options=options,
            reply_by=until,
            **evidence,
        )
        while time.time() < until:
            files = sorted(self.root.glob("inbox/*.json"))
            if self.stopping():
                return {"op": "stop"}
            for path in files:
                try:
                    c = read(path)
                    op = c["op"]
                    if op != "stop" and c["revision"] != self.state["revision"]:
                        raise ValueError("stale revision")
                    if op not in ("stop", "profile", "try", "next"):
                        raise ValueError("unknown action")
                    if op == "try":
                        if not c["why"].strip():
                            raise ValueError("missing hypothesis")
                        if self.state["backend"] == "tp8":
                            tp_plan(c["candidate"])
                            if c["candidate"] in self.state.get("seen", []):
                                raise ValueError("duplicate plan")
                        elif self.state["backend"] == "source":
                            if c["candidate"] in self.state["seen"]:
                                raise ValueError("duplicate source")
                        elif c["candidate"] not in options:
                            raise ValueError("invalid candidate")
                    path.rename(path.with_suffix(".received"))
                    self.update("dispatch", request=c)
                    return c
                except (KeyError, ValueError, TypeError, AttributeError) as exc:
                    path.rename(path.with_suffix(".rejected"))
                    self.update(
                        "waiting",
                        revision=self.state["revision"] + 1,
                        refused=dict(file=path.name, error=str(exc)),
                    )
            time.sleep(0.5)
        return {"op": "expired"}

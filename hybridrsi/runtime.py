"""Trusted local administration. Model execution stays in a spawned process."""
from __future__ import annotations

import hashlib
import importlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time
from dataclasses import dataclass, field
from threading import Lock, RLock
from typing import Any, Protocol


class Engine(Protocol):
    def health(self) -> bool: ...
    def infer(self, request: dict) -> Any: ...


class WorkerError(RuntimeError):
    """Worker refused a command or its transport failed."""


@dataclass(frozen=True)
class EngineSpec:
    root: str
    factory: str = "adapter:create"
    config: dict = field(default_factory=dict)


def _send(pipe, obj):
    pipe.send_bytes(json.dumps(obj, allow_nan=False, ensure_ascii=False).encode("utf-8"))


def _receive(pipe):
    return json.loads(pipe.recv_bytes())


def _source(root: Path, location: str):
    """Load one reviewed file. Keep it independent from the interpreter import cache."""
    path = (root / location).resolve()
    if not path.is_relative_to(root) or path.suffix != ".py":
        raise ValueError("policy must be a Python file inside the engine root")
    body = path.read_bytes()
    namespace = {"__file__": str(path), "__name__": "_hybridrsi_policy"}
    exec(compile(body, str(path), "exec"), namespace)
    if not callable(namespace.get("selftest")) or namespace["selftest"]() is not True:
        raise ValueError("policy did not pass selftest()")
    return namespace, hashlib.sha256(body).hexdigest()


def _policy(root: Path, location: str):
    namespace, digest = _source(root, location)
    if not callable(namespace.get("infer")):
        raise ValueError("policy requires infer()")
    return namespace["infer"], digest


def load_decode(root, path):
    """Prepare a reviewed update locally, including on an externally managed DS41 rank."""
    namespace, digest = _source(Path(root).resolve(strict=True), path)
    keys = ("graph", "draft_width", "propose", "verify", "head", "sample", "verify_step")
    return {key: namespace[key] for key in keys if key in namespace}, digest


def _worker(pipe, spec):
    # Keep the JSONL admin channel free of Python and native library logging.
    os.dup2(sys.stderr.fileno(), 1)
    sys.stdout = sys.stderr
    engine = None
    try:
        root = Path(spec.root).resolve(strict=True)
        os.chdir(root)
        sys.path.insert(0, str(root))
        sys.dont_write_bytecode = True
        sys.pycache_prefix = str(root / ".hybridrsi" / f"pycache-{os.getpid()}")
        if spec.factory == "hybridinfer.adapter:create" and spec.config.get("device") == "cpu":
            os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
        module, name = spec.factory.split(":", 1)
        engine = getattr(importlib.import_module(module), name)(spec.config)
        if not callable(engine.infer) or engine.health() is not True:
            raise ValueError("engine startup health check failed")
        policy = (lambda obj, req: obj.infer(req), "default")
        previous = None
        _send(pipe, {"ok": True, "value": os.getpid()})
        while True:
            req = _receive(pipe)
            op = req["op"]
            try:
                if op == "exit":
                    break
                if op == "infer":
                    result = policy[0](engine, req["request"])
                elif op in ("profile", "trial", "verified_apply"):
                    from .replay import profile, replay
                    requests = req["requests"]
                    if not requests:
                        raise ValueError("empty witness")
                    if op == "profile":
                        result = profile(engine, policy, requests)
                    elif op == "trial":
                        arm = _policy(root, req["path"]) if req["path"] else policy
                        if req.get("previous"):
                            if previous is None:
                                raise ValueError("no previous policy")
                            arm = previous
                        result = replay(engine, arm[0], requests, req.get("repeats", 1))
                        result["policy"] = arm[1]
                    else:
                        if policy[1] != req["base"]:
                            raise ValueError("stale policy")
                        if req.get("method"):
                            from .updates import load_method
                            if hashlib.sha256(req["patch"].encode()).hexdigest() != req["digest"]:
                                raise ValueError("patch digest mismatch")
                            candidate = load_method(engine, root, req["method"], req["digest"])
                        else:
                            candidate = _policy(root, req["path"])
                        if candidate[1] != req["digest"] or candidate[1] == policy[1]:
                            raise ValueError("changed or duplicate candidate")
                        reference = replay(engine, policy[0], requests)
                        probe = replay(engine, candidate[0], requests)
                        if reference["digest"] != probe["digest"]:
                            raise ValueError("candidate witness mismatch")
                        if req["deadline"] is not None and time.perf_counter() >= req["deadline"]:
                            raise ValueError("update deadline exceeded")
                        previous, policy = policy, candidate
                        result = dict(policy=policy[1], witness=probe["digest"], pid=os.getpid())
                elif op in ("apply_decode", "undo_decode"):
                    if not callable(getattr(engine, "decode_status", None)):
                        raise ValueError("engine does not support decode updates")
                    if op == "apply_decode":
                        hooks, digest = load_decode(root, req["path"])
                        engine.apply_decode(hooks, digest, req["probe"])
                    else:
                        engine.undo_decode()
                    result = True
                elif op == "apply":
                    candidate = _policy(root, req["path"])
                    if engine.health() is not True:
                        raise RuntimeError("unhealthy engine")
                    previous, policy = policy, candidate
                    result = policy[1]
                elif op == "undo":
                    if previous is None:
                        raise RuntimeError("no policy to restore")
                    policy, previous = previous, None
                    result = policy[1]
                elif op == "export":
                    export = getattr(engine, "export_state", None)
                    result = {"supported": bool(export), "state": export() if export else None}
                elif op == "import":
                    engine.import_state(req["state"])
                    result = True
                elif op == "status":
                    result = {"pid": os.getpid(), "policy": policy[1],
                              "healthy": engine.health() is True, "factory": spec.factory}
                    if callable(getattr(engine, "decode_status", None)):
                        result["decode"] = engine.decode_status()
                else:
                    raise ValueError(f"unknown command {op}")
                _send(pipe, {"ok": True, "value": result})
            except Exception as exc:
                _send(pipe, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    except (EOFError, BrokenPipeError):
        pass
    except BaseException as exc:
        _send(pipe, {"ok": False, "error": f"{type(exc).__name__}: {exc}"})
    finally:
        pipe.close()
        close = getattr(engine, "close", None)
        if close:
            close()


class _Handle:
    def __init__(self, spec, timeout):
        context = mp.get_context("spawn")
        self.spec, self.timeout = spec, timeout
        self.pipe, child = context.Pipe()
        self.process = context.Process(target=_worker, args=(child, spec))
        self.process.start()
        child.close()
        try:
            self._reply()
        except BaseException:
            self.close()
            raise

    def _reply(self):
        if not self.pipe.poll(self.timeout):
            # A delayed reply must never become the answer to the next request.
            self.close()
            raise WorkerError("worker timed out, process stopped")
        try:
            message = _receive(self.pipe)
        except (EOFError, OSError) as exc:
            raise WorkerError("worker disconnected") from exc
        if not message["ok"]:
            raise WorkerError(message["error"])
        return message["value"]

    def call(self, op, **kwargs):
        if not self.process.is_alive() or self.pipe.closed:
            raise WorkerError("worker is not running")
        try:
            _send(self.pipe, {"op": op, **kwargs})
        except OSError as exc:
            raise WorkerError("worker disconnected") from exc
        return self._reply()

    def close(self):
        if not self.pipe.closed:
            try:
                if self.process.is_alive():
                    _send(self.pipe, {"op": "exit"})
            except OSError:
                pass
            self.pipe.close()
        self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=2)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()


class Supervisor:
    """One active worker and at most one previous generation for explicit rollback.

    Preparing the next engine does not block inference. The request lock is
    held across snapshot export, import, validation and the final swap.
    """

    def __init__(self, spec: EngineSpec, timeout=120):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("timeout must be positive")
        self.timeout = timeout
        self._change, self._request = Lock(), RLock()
        self._active = _Handle(spec, timeout)
        self._previous = None
        self.generation = 1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def infer(self, request):
        with self._request:
            return self._active.call("infer", request=request)

    def status(self):
        with self._request:
            return {**self._active.call("status"), "generation": self.generation,
                    "rollback_available": self._previous is not None}

    def apply(self, path):
        with self._change, self._request:
            self._active.call("apply", path=path)
            return self.status()

    def undo(self):
        with self._change, self._request:
            self._active.call("undo")
            return self.status()

    def verified_apply(self, path, base, requests, budget=None, digest=None, *, method=None):
        """One exclusive, witnessed policy replacement on a checkpointable engine."""
        if budget is not None and (not math.isfinite(budget) or budget <= 0):
            raise ValueError("update budget must be positive")
        with self._change, self._request:
            start = time.perf_counter()
            deadline = start + budget if budget is not None else None
            worker = self._active
            candidate = (Path(worker.spec.root) / path).resolve()
            if method is None and not candidate.is_relative_to(Path(worker.spec.root).resolve()):
                raise ValueError("candidate outside workspace")
            digest = digest or hashlib.sha256(candidate.read_bytes()).hexdigest()
            old_timeout = worker.timeout
            try:
                # Bound a stuck hook. Unknown delivery must fence the worker.
                if deadline is not None:
                    worker.timeout = min(old_timeout, max(.001, deadline - time.perf_counter() + .1))
                receipt = worker.call("verified_apply", path=os.fspath(path), base=base,
                                      digest=digest, requests=requests, deadline=deadline,
                                      method=method, patch=candidate.read_bytes().decode() if method else None)
                if deadline is not None and time.perf_counter() >= deadline:
                    worker.call("undo")
                    raise WorkerError("late receipt, update reverted")
            finally:
                worker.timeout = old_timeout
            receipt["seconds"] = time.perf_counter() - start
            return receipt

    def _decode_change(self, op, budget=None, **args):
        if budget is not None and (not math.isfinite(budget) or budget <= 0):
            raise ValueError("update budget must be positive")
        if not self._change.acquire(False):
            raise WorkerError("worker busy")
        try:
            if not self._request.acquire(False):
                raise WorkerError("worker busy")
            start = time.perf_counter()
            original = self._active.timeout
            try:
                if budget is not None:
                    self._active.timeout = min(original, budget + .1)
                self._active.call(op, **args)
                try:
                    result = self.status()
                    if op == "apply_decode":
                        elapsed = time.perf_counter() - start
                        if budget is not None and elapsed >= budget:
                            raise WorkerError("decode budget exceeded")
                        if not result["healthy"]:
                            raise WorkerError("decode health check failed")
                        result["update_seconds"] = elapsed
                except Exception:
                    if op == "apply_decode":
                        try:
                            self._active.call("undo_decode")
                        except WorkerError:
                            self._active.close()
                            raise
                    raise
                return result
            finally:
                self._active.timeout = original
                self._request.release()
        finally:
            self._change.release()

    def apply_decode(self, path, probe, budget=None):
        return self._decode_change("apply_decode", budget=budget, path=os.fspath(path), probe=probe)

    def undo_decode(self):
        return self._decode_change("undo_decode")

    def _transfer(self, target, transfer):
        if transfer:
            snap = self._active.call("export")
            if not snap["supported"]:
                raise WorkerError("no export_state(), use transfer=false for a fresh session")
            target.call("import", state=snap["state"])
        if not target.call("status")["healthy"]:
            raise WorkerError("candidate rejected by health check")

    def restart(self, spec=None, *, transfer=True, keep_previous=True, probe=None):
        with self._change:
            # Drop the oldest standby before staging. Peak residency is two.
            with self._request:
                if self._previous is not None:
                    self._previous.close()
                    self._previous = None
            candidate = _Handle(spec or self._active.spec, self.timeout)
            try:
                if probe is not None:
                    answer = candidate.call("infer", request=probe["request"])
                    if answer != probe["expected"]:
                        raise WorkerError("candidate probe mismatch")
                with self._request:
                    self._transfer(candidate, transfer)
                    old = self._active
                    self._active = candidate
                    self._previous = old if keep_previous else None
                    self.generation += 1
            except BaseException:
                candidate.close()
                raise
            if not keep_previous:
                old.close()
            return self.status()

    def rollback(self, *, transfer=True):
        with self._change, self._request:
            if self._previous is None:
                raise WorkerError("no previous generation")
            self._transfer(self._previous, transfer)
            old = self._active
            self._active, self._previous = self._previous, None
            self.generation += 1
            old.close()
            return self.status()

    def close(self):
        with self._change, self._request:
            self._active.close()
            if self._previous:
                self._previous.close()
                self._previous = None


def serve(spec, timeout):
    """Local JSON lines on stdin/stdout. This is not a network service."""
    with Supervisor(spec, timeout) as supervisor:
        print(json.dumps({"ok": True, "value": supervisor.status()}), flush=True)
        for line in sys.stdin:
            try:
                command = json.loads(line)
                op = command.pop("op")
                if op == "exit":
                    break
                if op == "restart" and "spec" in command:
                    command["spec"] = EngineSpec(**command["spec"])
                if op not in {"status", "infer", "apply", "undo", "apply_decode", "undo_decode",
                              "restart", "rollback", "verified_apply"}:
                    raise ValueError("unknown operation")
                result = getattr(supervisor, op)(**command)
                message = {"ok": True, "value": result}
            except Exception as exc:
                message = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            print(json.dumps(message, ensure_ascii=False), flush=True)

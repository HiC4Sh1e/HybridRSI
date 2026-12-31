"""Trusted local providers, correlated inbox replies and a read-only Codex CLI."""
import json
import os
from pathlib import Path
import subprocess
import threading
import time

from .experiment import _write


def _provider(name, folder, remaining):
    """Trusted local callback, file exchange, or explicitly selected Codex CLI."""
    folder = Path(folder)
    if name == "current":
        from .session import current
        return current(folder, remaining)
    if name not in ("inbox", "codex"):
        module = Path(name).resolve()
        code = compile(module.read_bytes(), str(module), "exec")
        def load():
            namespace = {"__name__": "_rsi_provider", "__file__": str(module)}
            exec(code, namespace)
            return namespace["respond"]
        writer = load()
        def dispatch(q):
            # Avoid sharing Python module globals between analysts and the writer.
            if q["action"] == "analyze" and q.get("role") != "agent":
                return load()(q)
            return writer(q)
        return dispatch

    def respond(request):
        key = request["id"]
        target = folder / f"{key}.json"
        channel = "request.json" if request["action"] == "edit" else "request-" + request["role"] + ".json"
        _write(folder / channel, request)
        limit = time.monotonic() + min(remaining(), 240 if request["action"] == "analyze" else remaining())
        if name == "codex":
            prompt = (
                "Follow the assigned HybridRSI role. Read the local implementation as needed. "
                "Do not edit files or run benchmarks. Return only one JSON object. "
                "Use the request response schema. For analysis follow the WHERE skill and optional forecast/probe fields. "
                "Analyze the latest measured hotspots and prior failures. For edit, return the "
                "cumulative source or diff required by the contract, retaining accepted changes. Never change "
                "weights, global state, collectives, output semantics or evaluation. "
                "Do not hardcode outputs. If infeasible return {\"stop\":true}.\n"
                + json.dumps(request, ensure_ascii=False))
            if request.get("goal", {}).get("phase") == "adapt":
                prompt = prompt.replace("global state, collectives,", "global state,")
            try:
                proc = subprocess.run(["codex", "exec", "--sandbox", "read-only", "--ephemeral", "--json",
                                "--output-last-message", str(target.resolve()), "-"],
                               input=prompt, text=True, encoding="utf-8", check=True,
                               timeout=max(1, limit - time.monotonic()), stdout=subprocess.PIPE)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("Codex provider timed out") from exc
            if not target.is_file():
                raise RuntimeError("Codex produced no final message")
        while not target.exists():
            if remaining() <= 0 or time.monotonic() >= limit or (folder / "stop").exists():
                return {"stop": True}
            time.sleep(.25)
        answer = json.loads(target.read_text(encoding="utf-8-sig"))
        if not isinstance(answer, dict):
            raise ValueError("provider must return a JSON object")
        if name == "codex":
            uses = [event["usage"] for line in proc.stdout.splitlines()
                    if line.startswith("{") and (event := json.loads(line)).get("usage")]
            answer.pop("tokens_used", None)
            if uses:
                answer["tokens_used"] = sum(u.get("input_tokens", 0) + u.get("output_tokens", 0)
                                        for u in uses)
        return answer
    return respond


def coding_agent(name, folder, remaining, writer=None):
    # Explicit per-role providers can coexist with the current conversation as sole writer.
    from .council import ROLES
    providers = json.loads(os.getenv("RSI_REVIEWERS") or "{}")
    if not isinstance(providers,dict) or (providers and (set(providers)!=set(ROLES) or
                      any(not isinstance(p,str) or not p or p=="current" for p in providers.values()))):
        raise ValueError("RSI_REVIEWERS needs one non-current provider for each role")
    reviewers = {r:_provider(p,folder,remaining) for r,p in providers.items()}
    analyze = _provider(name, folder, remaining)
    edit = _provider(writer, folder, remaining) if writer and writer != name else analyze
    lock = threading.Lock()
    limit = int(os.getenv("RSI_TOKEN_BUDGET") or 0)
    if limit and "current" in (name, writer):
        raise ValueError("current conversation has no automatic token meter; use time and round budgets")
    if limit < 0:
        raise ValueError("negative token budget")

    def dispatch(q):
        with lock:
            if limit and dispatch.tokens >= limit:
                return {"stop": True}
        provider = edit if q["action"] == "edit" else reviewers.get(q.get("role"),analyze)
        if dispatch.single:
            from .report import compact
            compact(q)
        result = provider(q)
        if result:
            used = result.get("tokens_used")
            if used is not None and (type(used) is not int or used < 0):
                raise ValueError("invalid token usage")
            with lock:
                dispatch.tokens += used or 0
                dispatch.unmetered += int(used is None)
                if limit and used is None and not result.get("stop"):
                    raise ValueError("token budget requires tokens_used from the provider")
        return result

    dispatch.single = not reviewers
    dispatch.current_review = False
    dispatch.tokens = dispatch.unmetered = 0
    return dispatch

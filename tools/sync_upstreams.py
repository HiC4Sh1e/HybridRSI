"""Refresh independent, read-only sources. Never run upstream code or touch the engine."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import getproxies, proxy_bypass

SOURCES = {
    "RSInfer": "https://github.com/open-agent-infra/RSInfer.git",
    "RedRSI-Serve": "https://github.com/redai-studio/RedRSI-Serve.git",
    "mindie-agent": "https://github.com/mindie-agent/mindie-agent.git",
    "DeepInfer": "https://github.com/deepseek-ai/DeepInfer.git",
}


@lru_cache(maxsize=1)
def git_environment() -> dict[str, str]:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never")
    # Git for Windows can miss the desktop proxy in scheduled sessions.
    # Keep the system setting local to Git, respecting explicit overrides.
    if os.name == "nt" and not any(k in env for k in ("HTTPS_PROXY", "ALL_PROXY")):
        proxy = getproxies().get("https")
        if proxy and not proxy_bypass("github.com"):
            env["HTTPS_PROXY"] = proxy
    return env


def git(cwd: Path, *args: str) -> str:
    cmd = ["git", "-c", "core.hooksPath=" + os.devnull, "-c", "submodule.recurse=false", *args]
    result = subprocess.run(cmd, cwd=cwd, env=git_environment(), timeout=300, capture_output=True,
                            text=True, encoding="utf8", errors="replace")
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"git {args[0]} failed")
    return result.stdout.strip()


def sync(root: Path, name: str, url: str) -> dict:
    target = root / name
    if target.is_symlink() or target.resolve().parent != root.resolve():
        raise ValueError("refusing linked checkout")
    if not target.exists():
        git(root, "clone", "--depth", "1", "--no-tags", "--", url, name)
    if not (target/".git").is_dir() or git(target, "remote", "get-url", "origin") != url:
        raise ValueError("unexpected repository or origin")
    if git(target, "status", "--porcelain"):
        raise ValueError("local changes preserved; sync skipped")
    head = git(target, "ls-remote", "--symref", "origin", "HEAD").splitlines()
    ref = next(line.split()[1] for line in head if line.startswith("ref: refs/heads/"))
    branch = ref.removeprefix("refs/heads/")
    if git(target, "branch", "--show-current") != branch:
        raise ValueError("checkout is not on the upstream default branch")
    before = git(target, "rev-parse", "HEAD")
    upstream = "refs/remotes/origin/" + branch
    git(target, "fetch", "--no-tags", "--no-recurse-submodules", "origin", ref + ":" + upstream)
    after = git(target, "rev-parse", upstream)
    if before != after:
        git(target, "merge-base", "--is-ancestor", before, after)
        git(target, "merge", "--ff-only", "--no-edit", after)
    if git(target, "rev-parse", "HEAD") != after:
        raise RuntimeError("verification failed")
    return dict(origin=url, branch=branch, commit=after, changed=before != after)


def run(root: Path, due: bool = False) -> int:
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "sources.json"
    now = datetime.now(timezone.utc)
    if due and manifest.exists():
        old = json.loads(manifest.read_text(encoding="utf8"))
        origins = {name: row.get("origin") for name, row in old.get("sources", {}).items()}
        if (old.get("ok") and origins == SOURCES
                and now < datetime.fromisoformat(old["time"]) + timedelta(days=3)):
            print("Not due yet")
            return 0
    report = {"time": now.isoformat(), "ok": True, "sources": {}}
    for name, url in SOURCES.items():
        try:
            report["sources"][name] = sync(root, name, url)
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, StopIteration) as exc:
            report["sources"][name] = {"error": str(exc) or "default branch unavailable"}
            report["ok"] = False
    encoded = json.dumps(report, indent=2, ensure_ascii=False)
    with tempfile.NamedTemporaryFile("w", dir=root, encoding="utf8", delete=False) as f:
        f.write(encoded + "\n")
    os.replace(f.name, manifest)
    print(encoded)
    return int(not report["ok"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2]/"upstream")
    parser.add_argument("--if-due", action="store_true", help="skip within 72 hours of last success")
    opts = parser.parse_args()
    sys.exit(run(opts.root.resolve(), opts.if_due))

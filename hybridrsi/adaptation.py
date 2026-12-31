"""Functional milestones before starting a resident service."""
import json
from pathlib import Path
import subprocess
import sys

from .evolution import Reject
from .project import ProjectBackend, fingerprint


class Adaptation(ProjectBackend):
    capabilities = dict(tier="adapt", resident=False)
    contract = ("Return a cumulative Git unified diff against profile.original. Inspect profile.project. "
                "Fix the first failing functional check. Only engine Python files. Do not edit checks, "
                "fake topology or change output semantics. Performance is not a functional gate.")

    def __init__(self, spec, goal, check, remaining):
        self.spec = spec
        self.original = self.project = Path(spec.root)
        self.active = self.base = fingerprint(self.original)
        self.head = "default"
        self.goal = dict(goal, phase="adapt")
        self.check_path = Path(check).resolve(strict=True)
        self.remaining = remaining
        self.scope = dict(engine=spec.factory, goal=self.goal, implementation=self.base,
                          verifier=fingerprint_file(self.check_path))
        self.steps = (["topology"] if goal.get("tp") else []) + ["startup","correctness","stability"]
        self.progress, self.detail = self.check_tree(self.original)
        self.verify()

    @property
    def complete(self):
        return self.progress == len(self.steps)

    def check_tree(self, tree):
        if fingerprint_file(self.check_path) != self.scope["verifier"]:
            raise RuntimeError("verifier changed")
        run = subprocess.run([sys.executable, "-B", "-X", "utf8", str(self.check_path), str(tree), json.dumps(self.goal)],
                             cwd=tree, capture_output=True, encoding="utf-8", timeout=max(.01,self.remaining()))
        if run.returncode:
            raise RuntimeError("verifier failed: " + run.stderr[-1000:])
        result = json.loads(run.stdout)
        if not isinstance(result,dict):
            raise ValueError("invalid verifier response")
        for i, step in enumerate(self.steps):
            if step == "topology":
                if type(result.get("tp")) is int and result["tp"] == self.goal["tp"]:
                    continue
            elif result.get(step) is True:
                continue
            return i, str(result.get("detail", "failed " + step))[:2000]
        return len(self.steps), "all functional checks passed"

    def profile(self):
        self.verify()
        return dict(head=self.head, original=str(self.original), project=str(self.project),
                    hotspots=[dict(kind="functional", name=self.steps[self.progress], detail=self.detail)],
                    passed=self.steps[:self.progress])

    def trial(self, body, path, row):
        tree, key = self.staged
        row["stage"] = "functional"
        progress, detail = self.check_tree(tree)
        row["functional"] = dict(before=self.progress, after=progress, total=len(self.steps), detail=detail)
        if fingerprint(tree) != key:
            raise RuntimeError("verifier modified candidate")
        if progress <= self.progress:
            raise Reject(detail)
        self.pending = progress, detail

    def commit(self, digest):
        self.verify()
        self.project, self.active = self.staged
        self.progress, self.detail = self.pending
        self.head = digest
        self.verify()

    def restore(self, head):
        self.verify()


def fingerprint_file(path):
    from hashlib import sha256
    return sha256(path.read_bytes()).hexdigest()

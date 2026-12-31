"""Opt-in cumulative Python project diffs. The original source tree stays untouched."""
from dataclasses import replace
from hashlib import sha256
import os
from pathlib import Path
import subprocess

from .evolution import PolicyBackend
from .experiment import _digest


def files(root):
    for path in root.rglob("*"):
        rel = path.relative_to(root)
        if path.is_symlink():
            raise ValueError(f"links are unsupported: {rel}")
        if path.is_file():
            if path.suffix != ".py" or any(part.startswith(".") or part.casefold() in
                    {"tests", "test", "bench.py", "verify_lossless.py", "hybridrsi"}
                    for part in rel.parts):
                raise ValueError(f"outside Python engine scope: {rel}")
            yield rel, path.read_bytes()


def fingerprint(root):
    return _digest({p.as_posix(): sha256(b).hexdigest() for p, b in files(root)})


def snapshot(spec, out):
    src = Path(spec.root)
    module = spec.factory.split(":")[0].split(".")[0]
    dest = out / "original"
    dest.mkdir()
    if module == "adapter":
        paths = [src / "adapter.py"]
    elif module == "hybridinfer":
        paths = [p for p in (src / module).rglob("*.py")
                 if p.name != "bench.py" and "tests" not in p.relative_to(src).parts]
    else:
        raise ValueError("project mode requires a workspace adapter or hybridinfer")
    for p in paths:
        if p.is_symlink() or not p.resolve().is_relative_to(src.resolve()):
            raise ValueError("linked source")
        target = dest / p.relative_to(src)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
    if not paths:
        raise ValueError("missing engine sources")
    return replace(spec, root=str(dest))


class ProjectBackend(PolicyBackend):
    extension = ".patch"
    restart = False
    capabilities = dict(tier="method", resident=True, supports=["infer body"])
    contract = ("Return a cumulative git unified diff against profile.original, paths a/ and b/. "
                "Inspect profile.project for the current version. Python engine files only. "
                "Preserve outputs and state. Only the body of the active undecorated infer method may change. No restart.")

    def __init__(self, service, train, validation):
        super().__init__(service, train, validation)
        self.spec = service._active.spec
        self.original = self.project = Path(self.spec.root)
        self.base = self.active = fingerprint(self.original)

    def verify(self):
        if fingerprint(self.original) != self.base or fingerprint(self.project) != self.active:
            raise RuntimeError("baseline source changed")

    def profile(self):
        self.verify()
        return dict(super().profile(), original=str(self.original), project=str(self.project),
                    head=self.head)

    def preflight(self, body, why, seen):
        if not body.strip() or not isinstance(why, str) or not why.strip():
            raise ValueError("empty or unexplained diff")
        self.verify()
        dest = self.original.parent / ("tree-" + sha256(body.encode()).hexdigest())
        if dest.exists():
            raise ValueError("duplicate candidate diff")
        dest.mkdir()
        for rel, data in files(self.original):
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            (dest / rel).write_bytes(data)
        # No parent repo discovery or user index. git apply checks traversal and symlinks.
        env = {k:v for k,v in os.environ.items() if not k.startswith("GIT_")}
        env["GIT_CEILING_DIRECTORIES"] = str(dest.parent)
        result = subprocess.run(["git", "-c", "core.autocrlf=false", "apply", "--no-index",
                                 "--whitespace=nowarn", "-"], cwd=dest, input=body.encode(),
                                capture_output=True, env=env, timeout=30)
        if result.returncode:
            raise ValueError(result.stderr.decode(errors="replace")[:600])
        module = self.spec.factory.split(":")[0]
        if not (dest / (module.replace(".", "/") + ".py")).is_file():
            raise ValueError("candidate removed the engine entry point")
        for rel, data in files(dest):
            compile(data, str(dest / rel), "exec")
        key = fingerprint(dest)
        if key in seen or key in (self.base, self.active):
            raise ValueError("unchanged or previously measured tree")
        if self.capabilities["resident"]:
            from .updates import method_change
            self.method = method_change(self.original, dest)
        self.staged = dest, key
        return key

    def install(self, path, row):
        dest, key = self.staged
        self.verify()
        if fingerprint(dest) != key:
            raise ValueError("staged tree changed")
        if hasattr(self, "functional_check"):
            check = self.functional_check
            progress, detail = check.check_tree(dest)
            if progress != len(check.steps) or fingerprint(dest) != key:
                raise ValueError("functional regression: " + detail)
        row["update"] = self.service.verified_apply(path.resolve(), self.head,
            self.train + self.validation, digest=row["candidate"], method=self.method)
        row["update"].update(tier="method", tree=dest.name, fingerprint=key,
                             file=self.method["file"], symbol=self.method["symbol"])

    def commit(self, digest):
        self.verify()
        dest, key = self.staged
        if fingerprint(dest) != key:
            self.restore(self.head)
            raise RuntimeError("candidate drift")
        super().commit(digest)
        self.project, self.active = dest, key

    def restore(self, head):
        super().restore(head)
        self.verify()

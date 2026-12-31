"""Fresh interpreter per arm. Only for a trusted local Coding Agent."""

from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import subprocess
import sys
import time
from uuid import uuid4

from .scaffold import _copy_engine


def stage(root, source):
    sources = root / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=sources) as tmp:
        dest = Path(tmp) / "snapshot"
        dest.mkdir()
        _copy_engine(source, dest)
        manifest = (dest / "source.json").read_bytes()
        key = sha256(manifest).hexdigest()
        final = sources / key
        if not final.exists():
            try:
                dest.rename(final)
            except OSError:
                if not final.is_dir():  # Concurrent publication is harmless.
                    raise
        if (final / "source.json").read_bytes() != manifest:
            raise ValueError("changed manifest")
        return key


def run(root, key, flags, end, profile=None):
    if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("invalid source key")
    path = (root / "sources" / key).resolve(strict=True)
    manifest = (path / "source.json").read_bytes()
    if sha256(manifest).hexdigest() != key:
        raise ValueError("changed manifest")
    files = json.loads(manifest)["sha256"]

    def verify():
        actual = {
            f.relative_to(path / "hybridinfer").as_posix(): sha256(f.read_bytes()).hexdigest()
            for f in (path / "hybridinfer").rglob("*")
            if f.is_file() and "__pycache__" not in f.parts
        }
        if actual != files:
            raise ValueError("changed source snapshot")

    verify()
    out = (root / (uuid4().hex + ".json")).resolve()
    cmd = [sys.executable, "-B"]
    if profile:
        cmd += ["-m", "cProfile", "-o", str(profile.resolve())]
    cmd += ["-m", "hybridinfer.bench", *flags, "--output", str(out)]
    remaining = end - time.time()
    if remaining <= 0:
        raise TimeoutError
    with out.with_suffix(".log").open("w") as log:
        try:
            rc = subprocess.run(
                cmd,
                cwd=path,
                timeout=remaining,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "PYTHONPATH": str(path)},
            ).returncode
        except subprocess.TimeoutExpired as e:
            raise TimeoutError from e
    if rc:
        raise ValueError("failed benchmark: " + out.with_suffix(".log").name)
    verify()
    return json.loads(out.read_text(encoding="utf8"))

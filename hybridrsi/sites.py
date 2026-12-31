"""Trusted extra DS41 graph bindings. A plugin describes capabilities, not priorities."""
from contextlib import contextmanager, ExitStack
from hashlib import sha256
from pathlib import Path
import re


def validate_name(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z_][a-zA-Z0-9_.-]*", value):
        raise ValueError("invalid graph binding name")


class Sites:
    def __init__(self, catalog, revision):
        self.catalog = catalog
        self.options = {}
        self.capture_calls = {}
        self.revision = revision
        used = set()
        for name, (owner, attr, options) in sorted(catalog.items()):
            validate_name(name)
            if name == "pipeline" or (id(owner), attr) in used:
                raise ValueError("duplicate or reserved site")
            used.add((id(owner), attr))
            if not callable(getattr(owner, attr)) or not options:
                raise ValueError("need a callable and candidate implementations")
            for key, fn in options.items():
                validate_name(key)
                if not callable(fn):
                    raise ValueError("invalid implementation")
            self.options[name] = sorted(options)

    @classmethod
    def load(cls, engine, path):
        if not path:
            return cls({}, "")
        body = Path(path).read_bytes()
        namespace = {"__file__": str(path), "__name__": "_rsi_sites"}
        exec(compile(body, str(path), "exec"), namespace)
        return cls(namespace["sites"](engine), sha256(body).hexdigest())

    @contextmanager
    def bind(self, choices, timer=None, seen=None):
        if seen is not None:
            self.capture_calls = {}
        chosen = dict(choices)
        if not chosen.keys() <= self.catalog.keys():
            raise ValueError("unknown site")
        with ExitStack() as stack:
            for name in self.options:
                owner, attr, options = self.catalog[name]
                original = getattr(owner, attr)
                change = options[chosen[name]] if name in chosen else None
                if change is None and timer is None:
                    continue

                def invoke(*args, _orig=original, _change=change, _name=name, **kwargs):
                    if seen is not None:
                        seen.add(_name)
                    def call():
                        if seen is not None and _change is not None:
                            stats = self.capture_calls.setdefault(_name, dict(invocations=0, original_calls=0))
                            stats["invocations"] += 1
                            def original_call(*a, **kw):
                                stats["original_calls"] += 1
                                return _orig(*a, **kw)
                            return _change(original_call, *args, **kwargs)
                        if _change is None:
                            return _orig(*args, **kwargs)
                        return _change(_orig, *args, **kwargs)
                    if timer is None:
                        return call()
                    with timer(_name):
                        return call()

                if attr in vars(owner):
                    stack.callback(setattr, owner, attr, vars(owner)[attr])
                else:
                    stack.callback(delattr, owner, attr)
                setattr(owner, attr, invoke)
            yield

"""Plan and audit resident transactions. Engine handles own graphs and memory."""
import ast
from hashlib import sha256
import linecache
from pathlib import Path


def plan(backend, body, direction):
    caps = getattr(backend, "capabilities", {})
    tier = caps.get("tier", "external")
    symbols = []
    if tier in ("policy", "graph"):
        symbols = [n.name for n in ast.parse(body).body if isinstance(n, ast.FunctionDef)]
    if tier == "graph":
        table = next((ast.literal_eval(n.value) for n in ast.parse(body).body
                      if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and
                      t.id=="HOT_METHODS" for t in n.targets)), {})
        if isinstance(table,dict):
            symbols.extend(table)
    if tier == "method":
        symbols = [backend.method["symbol"]]
    return dict(tier=tier, resident=caps.get("resident"), symbols=symbols,
                digest=sha256(body.encode()).hexdigest(),
                targets=[direction[k] for k in ("site","partner") if k in direction])


def transaction(backend, body, path, row):
    change = row["changeset"]
    if change["tier"] != "graph" and sha256(path.read_bytes()).hexdigest() != change["digest"]:
        raise RuntimeError("staged change no longer matches update plan")
    backend.trial(body, path, row)
    if change["resident"]:
        receipt = row.get("update") or {}
        if receipt.get("tier") != change["tier"] or not receipt.get("witness"):
            backend.restore(row["parent"])
            raise RuntimeError("missing resident update witness")


def method_change(original, dest):
    """Only replace the existing request method, never replay module initialization."""
    def files(root):
        return {p.relative_to(root):p.read_bytes() for p in root.rglob("*.py")}
    before, after = files(original), files(dest)
    changed = [p for p in before.keys() | after.keys() if before.get(p) != after.get(p)]
    reason = "requires rebuild: only one existing undecorated infer method can be hot patched"
    if len(changed) != 1 or changed[0] not in before or changed[0] not in after:
        raise ValueError(reason)
    rel = changed[0]
    def extract(data):
        tree = ast.parse(data)
        methods = [(c.name,n) for c in tree.body if isinstance(c,ast.ClassDef)
                   for n in c.body if isinstance(n,ast.FunctionDef) and n.name == "infer"]
        if len(methods) != 1:
            raise ValueError(reason)
        cls, fn = methods[0]
        if fn.decorator_list or fn.args.defaults or fn.args.kw_defaults or any(
                isinstance(n,ast.Name) and n.id in ("super","__class__") for n in ast.walk(fn)):
            raise ValueError(reason)
        source = ast.unparse(fn)
        fn.body = []
        return cls, source, ast.dump(tree)
    _, old, skeleton = extract(before[rel])
    cls, new, updated = extract(after[rel])
    if skeleton != updated or old == new:
        raise ValueError(reason)
    return dict(file=rel.as_posix(), symbol=cls+".infer", source=new)


def load_method(engine, root, method, digest):
    fn = getattr(engine.infer, "__func__", None)
    if fn is None:
        raise ValueError("infer must be an unwrapped bound Python method")
    if (fn.__qualname__ != method["symbol"] or
            (root / method["file"]).resolve() != Path(fn.__code__.co_filename).resolve()):
        raise ValueError("method not bound to active engine")
    filename = "<rsi-" + digest + ">"
    source = method["source"] + "\n"
    namespace = dict(fn.__globals__)
    exec(compile(source, filename, "exec"), namespace)
    linecache.cache[filename] = (len(source), None, source.splitlines(True), filename)
    return namespace["infer"], digest

"""Materialize a stand-alone engine workspace with an executable acceptance plan."""
from hashlib import sha256
from importlib.resources import files
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from .runtime import EngineSpec, Supervisor, WorkerError


def _json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n",encoding="utf8")


def _template(name):
    return files("hybridrsi").joinpath("templates",name+".tpl").read_text(encoding="utf8")


def _copy_engine(source, destination):
    package = (source / "hybridinfer").resolve(strict=True)
    if not (package/"adapter.py").is_file() or not (package/"bench.py").is_file():
        raise ValueError("expected HybridInfer with adapter.py and bench.py")
    hashes = {}
    for path in sorted(package.rglob("*")):
        if (not path.is_file() or path.suffix not in {".py",".json",".toml",".h",".asc",".cpp"}
                or not path.resolve().is_relative_to(package) or path.is_symlink()):
            continue
        relative = path.relative_to(package)
        if any(x.startswith(".") or x in {"build","__pycache__"} for x in relative.parts):
            continue
        target = destination / "hybridinfer" / relative
        target.parent.mkdir(parents=True,exist_ok=True)
        data = path.read_bytes()
        target.write_bytes(data)
        hashes[relative.as_posix()] = sha256(data).hexdigest()
    if not {"adapter.py", "bench.py"}.issubset(hashes):
        raise ValueError("linked engine sources are unsupported")
    _json(destination/"source.json", {"package":"hybridinfer","sha256":hashes})


def create_workspace(path, engine=None):
    target = Path(path).resolve()
    if target.exists():
        raise FileExistsError(f"choose a new directory, {target} already exists")
    target.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=target.parent) as stage:
        root = Path(stage)/"engine"
        root.mkdir()
        if engine:
            _copy_engine(Path(engine),root)
            factory,config = "hybridinfer.adapter:create", {"device":"cpu"}
            command = ["{python}", "-m", "hybridinfer.bench", "--lengths","128",
                       "--batches","2","--output","{output}"]
            baseline,trial = command,command+["--packed"]
            hypothesis = "固定批次复用 KV，检验稳态 TPOT 和尾延迟"
            matrix = [["repeat",128,2]]
        else:
            for f in ("adapter.py","bench.py"):
                (root/f).write_text(_template(f),encoding="utf8")
            factory,config = "adapter:create",{}
            baseline = ["{python}", "bench.py", "--output", "{output}"]
            trial = baseline+["--sparse"]
            hypothesis = "仅遍历输出层非零权重能减少整数乘加"
            matrix = [["tiny",32,1]]
        _json(root/"service.json",{"factory":factory,"config":config})
        _json(root/"optimization.json", {
            "scenario":{"factory":factory,"device":"cpu","matrix":matrix},
            "pairs":4, "cycles":2 if engine else 1, "aa_pairs":4 if engine else 0, "timeout_s":300,
            "gates":{"required":matrix,"min_gain":.02 if engine else 0,"max_p95_growth":.05,
                     "min_prefix_hit":.95 if engine else 0},
            "baseline":{"name":"reference","cmd":baseline},
            "candidates":[{"name":"trial","cmd":trial,"hypothesis":hypothesis}]})
        (root/"policy.py").write_text(_template("policy.py"),encoding="utf8")
        (root/".gitignore").write_text(".hybridrsi/\n__pycache__/\n",encoding="utf8")
        (root/"README.md").write_text(
            "# HybridRSI 引擎工作区\n\n"
            "在安装了 HybridRSI 的 Python 环境中执行下列命令。"
            "默认使用 CPU，模型接入和算子编译步骤取决于具体引擎。\n\n"
            "```console\npython -m hybridrsi smoke .\npython -m hybridrsi optimize optimization.json\n"
            "python -m hybridrsi serve --root .\n```\n\n"
            "服务控制面从标准输入接受每行一个 JSON 请求。示例为 "
            "`{\"op\":\"infer\",\"request\":{\"token_ids\":[1,2,3],\"max_new_tokens\":4}}`。"
            "仅加载可信代码，切换设备时同时检查服务配置和实验计划。\n",encoding="utf8")
        if engine and (root/"hybridinfer/models/local_verify.py").is_file():
            (root/"decode.py").write_text(_template("decode.py"), encoding="utf8")
            with (root/"README.md").open("a", encoding="utf8") as notes:
                notes.write(
                    "\n## 在同一进程内试用解码更新\n\n"
                    "确认启动响应含 `decode`，先审查 `decode.py`。在上面的 serve 会话中逐行发送，"
                    "核对每次响应的 `ok`、进程号、图重放和草稿数。CPU 使用 torch.export。\n\n"
                    '```jsonl\n{"op":"infer","request":{"token_ids":[1,2,1,2],"max_new_tokens":8}}\n'
                    '{"op":"apply_decode","path":"decode.py","probe":{"token_ids":[1,2,1,2],"max_new_tokens":8}}\n'
                    '{"op":"infer","request":{"token_ids":[1,2,1,2],"max_new_tokens":8}}\n'
                    '{"op":"undo_decode"}\n{"op":"exit"}\n```\n')
        # On Windows a reader can temporarily lock files in a newly staged tree.
        for attempt in range(6):
            try:
                root.rename(target)
                break
            except PermissionError as exc:
                if (getattr(exc,"winerror",None) not in (5,32) or target.exists()
                        or attempt==5):
                    raise
                time.sleep(.02*2**attempt)
    return target


def service_spec(root, factory=None, config=None):
    root = Path(root).resolve(strict=True)
    manifest = root/"service.json"
    defaults = json.loads(manifest.read_text(encoding="utf8")) if manifest.exists() else {}
    return EngineSpec(str(root), factory or defaults.get("factory","adapter:create"),
                      config if config is not None else defaults.get("config",{}))


def smoke(root, timeout=120):
    """Exercise actual requests across policy change, restart and rollback."""
    request = {"token_ids":[1,2,3],"max_new_tokens":4}
    with Supervisor(service_spec(root),timeout) as s:
        old = s.status()
        expected = s.infer(request)["token_ids"]
        if len(expected) != request["max_new_tokens"]:
            raise WorkerError("smoke expected four committed tokens")
        def verify():
            response = s.infer(request)
            if response["token_ids"] != expected:
                raise WorkerError("tokens changed across a generation")
            return response.get("prefix_hits")
        applied = s.apply("policy.py")
        warm = verify()
        s.undo()
        new = s.restart()
        restored = verify()
        back = s.rollback()
        if verify() != warm or restored != warm:
            raise WorkerError("prefix residency changed across a generation")
        if not (old["pid"] == applied["pid"] == back["pid"] != new["pid"]):
            raise WorkerError("worker identity mismatch")
        return {"passed":True, "original":old, "applied":applied, "restart":new,
                "rollback":back, "restored_hits":restored, "token_ids":expected}

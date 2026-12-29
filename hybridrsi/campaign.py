"""Offline next-step selection. No experiment, engine or upstream code is executed."""
import json
from hashlib import sha256
from pathlib import Path

from .experiment import _digest, _source
from .knowledge import lookup

LESSONS = {
    "simulation": ("simulation calibration CPU 仿真 校准", "先用 CPU 核对前端，再用仿真排序。按实测接受轨迹复算，保留最后一对检查误差。"),
    "memory": ("kv cache memory", "区分加载、建图、页池和解码分配失败。对齐各卡可用量与进程内统计。"),
    "startup": ("restart reload", "合并同构建的常驻回放。冷启动、构建切换和故障恢复单独运行。"),
    "quality": ("gate evaluate", "先复核路由、逐包接受数和输出，再测速度。记录最小失败输入与回退。"),
    "uncertain": ("slo evaluate", "保留原基线。预先确定交替配对次数，检查温度和顺序漂移。"),
    "tail": ("profile profiler", "按最慢场景核查通信轮询、页映射及慢槽，不能只比较吞吐均值。"),
    "prefix": ("kv chunked_prefill", "验证真实逐槽命中、预填片数和长度。安装前缀与请求计时分开。"),
    "scaling": ("profile ascend", "按每轮接受量归一化，分离逐槽 Attention、MoE 和通信轮询。"),
    "hardware": ("port model ascend", "先冻结后端契约与输入基线，再逐级核查单卡、通信与图回放。"),
}


def _history(root, spec, gates):
    if not root:
        return []
    folder = Path(root) / _digest(spec)[:20]
    records = []
    for path in sorted(folder.glob("*/result.json"), reverse=True):
        if not path.resolve().is_relative_to(Path(root).resolve()):
            continue
        row = json.loads(path.read_text(encoding="utf8"))
        if row.get("scenario") != spec or row.get("gates") != gates:
            continue
        saved = path.with_name("plan.json")
        fingerprints = {}
        if saved.is_file() and not saved.is_symlink():
            original = json.loads(saved.read_text(encoding="utf-8-sig"))
            fingerprints = {t["name"]:_digest(t) for t in [original["baseline"],*original["candidates"]]}
        for d in row["decisions"]:
            cases = [c for c in d.get("cases", []) if not c["passed"]]
            tags = set()
            if d.get("reason"):
                why = d["reason"].casefold()
                if "out of memory" in why or "outofmemoryerror" in why:
                    tags.add("memory")
                elif any(k in why for k in ("digest","quality","outputs","tokens","workload")):
                    tags.add("quality")
                else:
                    tags.add("execution")
            for c in cases:
                for key in c["rejections"]:
                    tags.add({"min_gain": "uncertain", "min_prefix_hit": "prefix"}.get(key, "tail"))
            records.append(dict(candidate=d["name"], run=row["folder"], accepted=d["accepted"],
                                tags=sorted(tags), failed_cases=[c["case"] for c in cases],
                                tasks=[fingerprints.get(k) for k in (row.get("baseline"),d["name"])],
                                sources=d.get("source_digests", [])))
        # Only the most recent comparable campaign drives the next round.
        break
    return records


def _knowledge(tags, upstream):
    result = []
    for tag in sorted(tags):
        query, action = LESSONS[tag]
        hits = lookup(query, upstream, limit=12)["matches"]
        # Keep at most one file per source and never forward upstream text as instructions.
        refs = {}
        for h in hits:
            refs.setdefault(h["source"], {k:h[k] for k in ("path","sha256","revision","line")})
        result.append(dict(tag=tag, action=action, references=refs))
    return result


def _observations(task, base):
    """External screens may flag regressions. They cannot nominate a baseline."""
    reasons = set()
    cases = []
    for item in task.get("observations", []):
        tag = item["issue"]
        if tag not in ("quality","uncertain","tail","memory","prefix") or not base:
            raise ValueError("unknown observation issue or missing evidence directory")
        root = Path(base).resolve()
        artifact = (root/item["file"]).resolve()
        if (not artifact.is_relative_to(root) or not artifact.is_file() or
                sha256(artifact.read_bytes()).hexdigest()!=item["sha256"]):
            raise ValueError("unverified observation file")
        if not isinstance(item["cases"],list) or not item["cases"]:
            raise ValueError("observation must identify affected cases")
        reasons.add(tag)
        cases.extend(item["cases"])
    return reasons,cases


def plan(spec, *, history=None, upstream=Path("../upstream"), waiting=False, base=None):
    """Use an optimize plan or a scenario brief. Historical results never authorize a rollout."""
    scenario = spec["scenario"]
    if not isinstance(scenario,dict) or not scenario:
        raise ValueError("nonempty scenario required")
    tags = set(spec.get("topics", [])) | {"startup"}
    if "offline" in spec:
        tags.add("simulation")
    if not tags <= LESSONS.keys():
        raise ValueError("unknown knowledge topic")
    history = _history(history, scenario, spec.get("gates", {}))
    for rec in history:
        tags.update(t for t in rec["tags"] if t in LESSONS)
    work = []
    tasks = spec.get("candidates", [])
    old = {row["candidate"]:row for row in history}
    for task in tasks:
        name = task["name"]
        rec = old.get(name)
        same = False
        if rec and rec["sources"] and base is not None and "baseline" in spec:
            pair = (spec["baseline"],task)
            same = (rec["tasks"]==[_digest(t) for t in pair] and
                    _digest({}) not in rec["sources"] and
                    rec["sources"]==[_source(t,Path(base)) for t in pair])
        issues, cases = _observations(task,base)
        tags.update(issues)
        failed = issues | set(rec["tags"] if rec else [])
        if "memory" in failed:
            action = "check-memory-by-stage"
        elif "execution" in failed:
            action = "repair-execution"
        elif "quality" in failed:
            action = "isolate-failure" if same else "recheck-quality"
        elif "prefix" in failed:
            action = "repair-workload"
        elif "tail" in failed:
            action = "inspect-slowest-case"
        elif "uncertain" in failed:
            action = "check-variance"
        elif not rec:
            action = "define-control"
        elif rec["accepted"] and same:
            action = "review-incumbent"
        else:
            action = "revalidate"
        work.append(dict(name=name, next_step=action, same_sources=same,
                         hypothesis=task.get("hypothesis"),
                         failed_cases=cases+(rec["failed_cases"] if rec else [])))
    cpu = ["冻结输入、后端构建与计时范围，禁止修改在途实验的运行副本",
           "回放失败用例，执行单测、离线构建、逐包校验和瓶颈归因",
           "核对引用、版本与适用条件，记录单变量假设、反例和回退路径"]
    if any("execution" in r["tags"] for r in history):
        cpu.insert(0,"先修复执行失败并核对环境。失败不作为性能回归。")
    if waiting:
        cpu.insert(0, "优先用 HybridInfer local/cpu 验证输出、命中、分块和重启。可信的 offline 计划可加 --engine 执行检查和仿真。")
        cpu.append("保留实验副本，单独验证候选变更，交接时附上失败样例、代码版本和待测矩阵。")
    return dict(mode="cpu-only" if waiting else "review", scenario=scenario, cpu=cpu,
                candidates=work, history=history, lessons=_knowledge(tags,upstream),
                promotion=False)

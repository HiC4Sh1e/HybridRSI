"""Read curated, bounded upstream files as untrusted evidence, never as plugins."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess


CATALOG = {
    "DeepInfer": {
        "csrc/engine/scheduler.hpp": "chunked_prefill chunked prefill 分块预填 调度 token 预算",
        "csrc/engine/sequence.hpp": "prefill chunked_rest_len 进度 续跑 checkpoint",
        "deepinfer/config.py": "chunked_prefill max_num_batched_tokens 配置 预算",
        "deepinfer/engine/arg_utils.py": "chunked_prefill 引擎 启动参数",
        "deepinfer/worker/cache_engine.py": "kv cache swa 缓存",
    },
    "RSInfer": {
        "engine/core/change/coordinator.py": "restart reload hot swap 热重启 事务 回退",
        "engine/core/change/participant.py": "restart prepare rollback 热重启 回退",
        "engine/core/change/state.py": "state migrate snapshot 迁移 状态",
        ".claude/skills/rsinfer/SKILL.md": "skill workflow 引擎 流程",
        ".claude/skills/port-model-to-rsinfer/SKILL.md": "skill model port 模型 适配",
    },
    "RedRSI-Serve": {
        "redrsi_serve/runtime/evaluation.py": "slo gate tpot evaluate 验收 评估",
        "redrsi_serve/runtime/profiling.py": "profile ascend profiler 算子 瓶颈",
        "redrsi_serve/runtime/hotswap.py": "restart hot swap reload 热重启",
        "redrsi_serve/governance/roofline.py": "roofline flops memory 带宽 算力",
        "redrsi_serve/skills_kb.py": "skill knowledge 知识 检索",
        "skills/ascend-950dt/SKILL.md": "skill npu ascend 昇腾 优化",
    },
    "mindie-agent": {
        "skills/mindie-swarm/SKILL.md": "skill workflow clone 流程 协作",
        "mindie_agent/profiler/AGENTS.md": "profile profiler ascend 算子 瓶颈",
        "mindie_agent/sim/runtime_advisor.py": "simulation model placement 推演 部署",
    },
    "HybridRSI": {
        "skills/outer-loop/SKILL.md": "outer loop waiting evidence failure gate review cpu simulation calibration 证据 等待 外环 复盘 仿真 校准",
        "skills/ascend-build/SKILL.md": "skill port model build ascend 昇腾 构建",
        "skills/hot-restart/SKILL.md": "skill restart hot swap rollback 热重启 回退",
        "skills/continuous-optimization/SKILL.md": "skill slo tpot optimize 验收 优化",
        "skills/evidence/SKILL.md": "skill attribution profile roofline 证据 归因",
    },
}


def _revision(root):
    try:
        version = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"],
                                 capture_output=True, check=True, timeout=5)
        return version.stdout.decode("ascii").strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _mindie(query):
    binary = shutil.which("mindie-agent")
    if not binary:
        return {"available": False, "reason": "mindie-agent not on PATH"}
    request = {"query": query, "intent": "reference",
               "navigation_only": True, "token_budget": 500}
    try:
        p = subprocess.run([binary, "kb", "query", "--input-file", "-", "--json"],
                           input=json.dumps(request).encode("utf8"), capture_output=True,
                           check=True, timeout=30)
        reply = json.loads(p.stdout)
        cards = reply["payload"]["cards"]
        return {"available": True, "refs": [c["ref"] for c in cards if c.get("ref")][:12]}
    except (KeyError, TypeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "reason": type(exc).__name__}


def lookup(query, upstream, source=None, limit=6, mindie=False):
    """Return source references and matching lines. Do not install or import upstreams."""
    terms = set(query.casefold().split())
    if not terms or not 1 <= limit <= 50:
        raise ValueError("provide search terms and a limit between 1 and 50")
    hits = []
    unavailable = []
    for repo, catalog in CATALOG.items():
        if source and source != repo:
            continue
        root = (Path(__file__).parent if repo == "HybridRSI" else Path(upstream)/repo).resolve()
        if not root.is_dir():
            unavailable.append(repo)
            continue
        revision = _revision(root) if (root/".git").exists() else None
        for path, labels in catalog.items():
            file = root/path
            if (not file.is_file() or not file.resolve().is_relative_to(root)
                    or file.stat().st_size > 2_000_000):
                unavailable.append(f"{repo}/{path}")
                continue
            data = file.read_bytes()
            lines = data.decode("utf-8-sig", errors="replace").splitlines()
            if not lines:
                continue
            metadata = (repo+" "+path+" "+labels).casefold()
            tags = sum(1 for t in terms if t in metadata)
            match, line = max(((sum(t in text.casefold() for t in terms), -i)
                               for i, text in enumerate(lines)))
            score = tags*2 + match
            if score:
                line = -line
                hits.append({"source": repo, "path": path, "revision": revision,
                             "sha256": sha256(data).hexdigest(), "score": score,
                             "line": line+1, "excerpt": "\n".join(lines[line:line+5])[:500]})
    result = {"matches": sorted(hits, key=lambda x: -x["score"])[:limit],
              "unavailable": unavailable}
    if mindie:
        result["mindie"] = _mindie(query)
    return result

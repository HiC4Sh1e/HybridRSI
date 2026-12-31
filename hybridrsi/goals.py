"""Explicit objectives and measured-site constraints, separate from ROI."""
import re

from .opportunity import skill


def plan(text="", mode=None, focus=None, strict=False, tp=None):
    text = (text or "").strip()
    sizes = re.findall(r"(?:TP\s*=?\s*(\d+)|(\d+)\s*卡)", text, re.I)
    target = tp if tp is not None else int("".join(sizes[-1])) if sizes else None
    if target is not None and target < 1:
        raise ValueError("invalid target TP")
    if mode is None:
        adapt = bool(re.search(r"适配|迁移|扩展到|改为|切换到|adapt|port to", text, re.I))
        optimize = bool(re.search(r"优化|降低|提升|optimi|reduce", text, re.I))
        mode = ("adapt_and_optimize" if optimize else "adapt") if adapt else "optimize"
    if mode not in ("adapt", "adapt_and_optimize", "optimize"):
        raise ValueError("invalid mode")
    if not focus:
        match = re.search(r"(只|仅|优先|重点)\s*(?:优化|降低|关注)?\s*(通信|moe|attention|算子)", text, re.I)
        if match:
            focus = match[2].lower()
            strict |= match[1] in ("只", "仅")
    if strict and not focus:
        raise ValueError("strict selection requires --focus")
    return dict(text=text, mode=mode, tp=target, focus=focus, strict=strict)


def constrain(votes, profile, goal):
    focus = (goal.get("focus") or "").casefold()
    if not focus or goal.get("phase") == "adapt":
        return votes
    def matches(h):
        label = " ".join(str(h.get(k,"")) for k in ("name","kind","site","file")).casefold()
        if focus in ("通信","communication"):
            return bool(h.get("communication") or re.search(
                r"hccl|nccl|all[_ -]?(reduce|gather|toall)|reduce[_ -]?scatter|communication|通信", label))
        if focus == "算子":
            return h.get("kind") in ("kernel_sum_us", "site_us")
        return any(x in label for x in {"moe": ("moe","mx_mega"), "attention": ("attn","attention","mla_")}.get(focus,(focus,)))
    preferred = []
    for vote in votes:
        indices = [vote[k] for k in ("site","partner") if k in vote]
        hits = [matches(profile["hotspots"][i]) for i in indices]
        vote["goal_match"] = all(hits) if goal["strict"] else any(hits)
        if vote["goal_match"]:
            preferred.append(vote)
    return preferred if goal["strict"] or any(not v.get("needs_evidence") for v in preferred) else votes


def skills(goal):
    names = ["goal-planning"]
    if goal.get("phase") == "adapt":
        names.append("functional-validation")
        if goal.get("tp"):
            names += ["parallelism-adaptation", "distributed-debugging"]
    elif goal.get("tp"):
        names.append("scaling-optimization")
    return {name: skill(name) for name in names}

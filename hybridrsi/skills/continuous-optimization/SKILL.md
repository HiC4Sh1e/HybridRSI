---
name: continuous-optimization
description: 对 HybridRSI 的候选方案做可复现实验、正确性验收、TPOT 与尾延迟 SLO 检查，并根据证据选择下一轮基线。
---

# 迭代验收

持续值守时先读 [当前 CodingAgent 流程](../coding-agent/SKILL.md)。采用 evolve，使用顶层 watch、inspect、submit 持续工作到退出。旧 shared_board.json 实验才使用 agent watch 与 MODE_A.md。下文用于静态计划验收。

从 `python -m hybridrsi history work/engine/.hybridrsi` 回顾已阻断的变化。为每个候选写明可证伪的假设、唯一变化及关联指标，修改 `optimization.json` 的 `candidates`。同轮固定权重、请求、输出长度、设备、精度、时钟策略、命中率与主机传输范围。输入与输出摘要应由实测 token 计算。

按用户目标设置 `gates.required`、`min_gain`、`min_prefix_hit`、`max_p95_growth` 以及可选的 `max_tpot_ms` 和 `max_p95_ms`。绝对 SLO 使用毫秒，增益和回退为比例。逐个场景验收，避免总体均值掩盖长序列退化。

执行 `python -m hybridrsi optimize work/engine/optimization.json`。配对次序交替，至少三对。置信区间跨阈值时检查频率漂移、预热和资源争用，预先确定复测轮数。对比 `decision-*.json` 中的 `rejections` 和原始输出。错误、非等价和仅统计未通过的情况分别记录。

将通过验证的候选保留在可信计划内，追加新候选并使用 `--resume`，核对 `resumed_from`。如果归因证据不足，先补充设备事件或逐项消融。框架只推荐方案，实际更新引擎前另做安全性、资源评估和热重启测试。

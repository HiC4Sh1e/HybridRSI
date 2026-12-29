---
name: continuous-optimization
description: 对 HybridRSI 的候选方案做可复现实验、正确性验收、TPOT 与尾延迟 SLO 检查，并根据证据选择下一轮基线。
---

# 迭代验收

持续值守任务优先用模式 A。仓库内先读 MODE_A.md。用 `python -m hybridrsi agent watch ROOT` 监测，TP8 用 RSI_AGENT=1。读取版本号、热点、历史和剩余时间，必要时补采 profile，提交带版本与假设的 try，再 watch ROOT --after 旧版本。接受后复看热点，连续 3/5 次失败必须重新分析。next 后继续跟踪到终态并检查退出、回退和租约。不能发起后台命令就结束会话。下文用于静态计划验收。

从 `python -m hybridrsi history work/engine/.hybridrsi` 回顾已阻断的变化。为每个候选写明可证伪的假设、唯一变化及关联指标，修改 `optimization.json` 的 `candidates`。同轮固定权重、请求、输出长度、设备、精度、时钟策略、命中率与主机传输范围。输入与输出摘要应由实测 token 计算。

按用户目标设置 `gates.required`、`min_gain`、`min_prefix_hit`、`max_p95_growth` 以及可选的 `max_tpot_ms` 和 `max_p95_ms`。绝对 SLO 使用毫秒，增益和回退为比例。逐个场景验收，避免总体均值掩盖长序列退化。

执行 `python -m hybridrsi optimize work/engine/optimization.json`。配对次序交替，至少三对。置信区间跨阈值时检查频率漂移、预热和资源争用，预先确定复测轮数。对比 `decision-*.json` 中的 `rejections` 和原始输出。错误、非等价和仅统计未通过的情况分别记录。

将通过验证的候选保留在可信计划内，追加新候选并使用 `--resume`，核对 `resumed_from`。如果归因证据不足，先补充设备事件或逐项消融。框架只推荐方案，实际更新引擎前另做安全性、资源评估和热重启测试。

## 离线筛选与实测

等待资源时优先用可信 HybridInfer 的 local/cpu 做前端等价检查，再用 TPOT41 的计时仿真估算多种假设。包含 offline 的计划先用 cycle --waiting --engine 生成冻结报告。报告只决定测量顺序。原生实现、实际 token、前缀、接受轨迹和设备来源仍需独立核对。

有可用设备后运行 optimize 并显式传 --screen、--engine、--device-ready。固定两臂，不用 --resume 改写对照。每组至少三对独立进程，冷热、A/A 和常驻数据分离。即使收益未过门槛，只要工作量与质量一致，仍可用作校准反例。失败、换构建、换工作负载或接受轨迹不一致的比较不能更新模型。换基线需重新冻结计划。

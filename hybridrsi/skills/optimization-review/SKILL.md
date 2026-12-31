---
name: optimization-review
description: HybridRSI 写入、组合候选或复盘失败时核实预测和真实收益。
---

# 验证与反馈
检查 head 和 revision，仅 writer 输出完整累积源码。why 写明目标、机制、局部预期、端到端预期与否证条件。组合时引用 pool 的 candidate 到 combines，人工合并兼容改动，不执行归档代码。

重试先看 history 的 forecast、local、outcome 和拒绝阶段。局部变快但端到端未通过时调查路径转移、噪声与副作用。latent 是待验证线索。缺少局部实测不能断言假设成立。对照 A/A、尾延迟和独立留出，禁止降低门槛。无依据继续时请求重采或停止。

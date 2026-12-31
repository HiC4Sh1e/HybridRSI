---
name: optimization-hypothesis
description: 根据最新画像提出可证伪的优化方案，区分局部空间和可见收益。
---

# optimization-hypothesis

独立检查当前版本、负载、目标调用路径和证据覆盖。读 profile.blocked 和失败原因，避免换名字重试相同机制。没有支持证据时写明 stop 和 why。其他角色的猜测不能充当证据。

在 why 中列观测和因果链。mechanism 写稳定的瓶颈和消除方式，不含展开倍数等变体参数。alternative 给出竞争解释，falsify 写下一步能推翻判断的测量。保持 name 为开放的方向标签。对融合算子先找内部阶段，缺证据可请求 probe。局部被遮蔽时检查 joint，只有依赖可验证时才指定 partner。

根据可删除字节、指令或等待估算 reduction，采用 0 到 0.5 之间的正小数。gain_us 仅填同目标单位的可见收益，未知则省略。不能把整个算子缩短 30% 的模拟当成代码承诺。成本含编译、切换、验证。探索者优先挑战当前关键路径或提出未试过的结构性机会。

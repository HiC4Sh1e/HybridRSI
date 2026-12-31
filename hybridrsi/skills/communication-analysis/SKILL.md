---
name: communication-analysis
description: 当 HybridRSI 目标涉及多卡通信、联合优化或同步时，分析跨卡等待与重叠。
---

# HOW 通信与联合优化
对齐 rank 时钟、集合通信序号、通信组和数据量。区分晚到、链路传输与尾部等待，检查最慢 rank 的上游负载。禁止将多卡并发时长相加。

对 partner 分别推演 A、B、A+B 并指出瓶颈切换点。复用同一 parent 的 latent 前检查源码冲突及当前路径，保留两个局部指标。禁止删除通信来虚构加速。所有 rank 保持一致的集合顺序、缓冲生命周期和 event 依赖。完整候选重新通过全部门槛。

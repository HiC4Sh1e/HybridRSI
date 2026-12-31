---
name: fused-kernel-analysis
description: HybridRSI 在 HOW 阶段分析已经选中的昇腾融合算子，定位 MoE、Attention 或计算通信融合内核的可消除开销，设计单一源码修改与否证实验。
---

# HOW 融合算子内部归因

先核对 direction.evidence、head、revision、负载、rank、shape、dtype 和调用次数。沿 Python dispatch → 注册符号 → 编译宏和模板实参 → 实际设备分支查源码。名称匹配只是线索。若分支不明确，用已有调用计数或隔离诊断确认，禁止将未命中的变体当作有效对照。

## 从算子下钻到阶段

1. 按实际源码列出各阶段的生产者、消费者、执行单元、读写字节、同步事件和循环次数。分开标注启动、稳态和排空。并发阶段按依赖取最长分支，串行阶段才相加。标注哪些是观测、静态估算或未知。
2. 核对 profile.opportunities.timeline 与目标 simulation。streams_only 仅约束同流顺序，无法证明跨流依赖或内核内部等待。single_rank_graph 只恢复单卡图汇合和可配对的 Event。窗口、每 token、每次调用分开换算。模拟的 30% 是整个目标缩时的情景，不能直接套给内部一个阶段。
3. 看 counters 与 coverage。按 AIC/AIV、读写方向分别检查 L2，缺失保持未知。MTE 忙需结合传输字节、可持续带宽和计算重叠。低命中率可能来自一次性读取。先比较相同工作量的慢层、慢卡和正常组。
4. 缺关键证据时在 WHERE 指定一次受支持的 probe。HOW 可在 how_probe_available 时用一次 probe。采用 KernelStages 时提交带 bindings 和 read_stages() 的临时诊断源码，按 rank 导出 stage,duration_us CSV。先核对 profile.how_probe.result 中的状态和各卡数据，再移除探针并提交正式代码。若已有工作量依据，可选择 Roofline，附 work 的 dtype、整窗口 flops 和 bytes 及推导 basis。无法验证时停止。若已有隔离诊断能力，仅对目标分支采样少数核和迭代，使用同核时间差，检查加探针前后扰动，正式验证前恢复。禁止在热路径插入全局同步或把探针耗时算入收益。

## 选择一个能被实验推翻的机制

- MoE 按有效 token、非空 expert、填充量分组。分别检查路由去重、分发等待、W13、激活、W2 和归并。若怀疑标量依赖，测试成组预读并检查寄存器压力，保持首次出现顺序、重复 ID、空专家与尾块语义。
- Attention 对齐上下文长度、有效索引、KV 布局和尾块。区分索引扫描、KV 重读、矩阵乘与归一化。修改区间搜索时保留边界回退，验证相等分数、掩码与精度。
- 计算通信融合先区分慢生产者、等待对端、搬运和屏障。联合读取 communication-analysis。保留发布与消费顺序、事件配对、缓冲复用和各 rank 一致性。若单支被遮挡，量化联合假设，禁止直接删除同步。

## 交给唯一写入者

沿用请求的 source、why、combines 协议。why 写明命中符号和阶段、证据与反例、单一改动、预计减少的工作量、每 token 可见收益及否证条件。例如每窗口 160 token，串行阶段每次节省 2 µs、调用 80 次，完全暴露时上限为 1 µs/token。若实测只改善局部，检查路径转移和副作用，交由既有门槛判定。保留累计修改、正确性、独立留出及回退路径。

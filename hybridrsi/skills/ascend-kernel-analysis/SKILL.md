---
name: ascend-kernel-analysis
description: HybridRSI 选定昇腾算子后，定位融合内核、模型层或内存瓶颈并编写候选。
---

# HOW 算子与融合流水
按 direction.evidence 核对运行中的 dispatch、模板实例、编译开关、实际 shape、精度与路径。用唯一标记或计数验证改动分支确实命中。区分 Python 包装和设备运行时间。

对融合算子画出搬入、Cube、Vector、同步、搬出及跨核依赖。先看 msprof 覆盖率与带宽，再按设备支持查 msopprof 的流水与源码热点。高 MTE 活跃率不等于带宽饱和。对 MoE 先按有效 token / expert 分组，对 Attention 检查 KV 重读、索引扫描和尾块。必要时在隔离诊断中以有限缓冲记录阶段时间戳，不引入全局同步，测量扰动并移除探针。没有观测的阶段保持未知。

选择一个可证伪机制，说明预计减少的字节、指令或等待与预期端到端变化。保持累积源码、精度、边界和回退。

# HybridRSI 演进记录

## 2026-12-22 · 0.1.0

### 问题与依据

已有推理实现可以很快验证优化想法，但更换进程后缓存边界容易模糊，短测收益也容易受到输出变化、前缀复用量和计时范围影响。本轮把三份本地分析中的问题转化为可以单独检查的行为。

| 分析资料 | 框架决策 |
| --- | --- |
| `InferGen-RSInfer-RedRSI-Serve-Comparative-Analysis.md` | 分离请求接入、推理实现和评测入口。统计前缀匹配与实际可复用量，单列回放。 |
| `RSInfer-RedRSI-Serve-Attribution-Deep-Dive.md` | 按同一观测窗口计算算力、HBM 和链路理想下界。让归因假设附带能推翻它的对照实验。 |
| `RSInfer-RedRSI-Serve-Bottleneck-Analysis.md` | 保留各卡到达偏斜与角色事件。投机解码按真正提交的 token 统计吞吐，单独记录接受率。 |

### 上游实现与本轮取舍

以下为最初阅读的源码版本。检索工具每次以本地快照和文件摘要为准。

- [RSInfer · 502a47a](https://github.com/open-agent-infra/RSInfer/tree/502a47ae650de0e687385711d2a744b38a0fd1c8) 的 `engine/core/change`、模型移植与工作流技能提供了准备、验证、状态转移和回退思路。本轮独立实现本地监督进程，在请求边界提交，迁移协议限制为引擎提供的 JSON 状态。
- [RedRSI-Serve · eb234ef](https://github.com/redai-studio/RedRSI-Serve/tree/eb234efd27864f8658d367b31259852d7ae29716) 的 `runtime/evaluation.py`、`runtime/hotswap.py`、`governance/roofline.py` 与昇腾技能启发了分层更新和实验验收。框架把每轮建议与进程更新分开，保留拒绝原因和原始证据。
- [MindIE Agent · 5815dce](https://github.com/mindie-agent/mindie-agent/tree/5815dcefe04fe8ab175f1873f2e5ecdfbcb675f3) 的 profiler、运行时建议和技能目录用于定位设备诊断入口。框架以本地索引为主，可选读取知识库导航引用。

### 实现顺序与验证

1. 创建可独立运行的最小整数推理示例，加入 HybridInfer 源码导入、文件摘要和服务配置。两条路径均在 CPU 上跑通过程级重启验证。
2. 将请求策略变更与引擎重启分开。测试让一个新进程停在准备阶段，同时向旧代发送请求，随后验证迁移到新代以及回退后的最后一次前缀命中。加入启动失败、探测不一致、快照版本冲突的回归用例。
3. 加入冷进程配对、输入输出摘要、SLO、逐用例区间和原始记录。CPU 上的 HybridInfer 128 token、batch 2 分块对照中，四对观测的收益区间跨零，保留原基线。这条结果仅验证验收行为。
4. 增加按来源索引、三仓默认分支同步、四个独立技能和 TPOT41 设备事件读入。加入昇腾 18 场景计划及图重放检查，保留运行环境相关的验证入口。

### 范围

一台主机内运行一个活跃引擎和一个候选或备用引擎。跨卡集体切换、共享设备页的跨代生命周期和生产级热重启仍由具体后端解决。新条目请保存日期、变更动机、影响范围、可复现实验和遗留限制，避免将设备模拟、样例计划或随机小模型提升写作生产实测。

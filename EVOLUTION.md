# HybridRSI 演进记录

## 单 Agent 与常驻更新

新增双层证据报告、联合目标选点和离线复盘。工程性能补丁仅替换兼容的 infer 方法体，取消自动重启。DS41 支持方法表和版本化 ctypes 库，图捕获回执区分替换方法与原方法调用。旧评测入口仅为兼容保留。

新增目标驱动选点、适配阶段和五个专项 Skill。功能验收及性能阶段共用控制器和预算。DS41 新增同实验前缀复用检查、快照自动启用与逐轮计数。

## 逐轮可追溯记录

在唯一控制器的决策和累计验证落盘处生成 rounds.md。局部收益、暂存、正式晋级和无测量的异常分开记录。通用后端按配对回放各批中位数的均值展示时延，DS41 保留各阶段原始指标。

## 自优化闭环联调

接入 Ascend 单卡图执行与 Event 关联，窗口排除回放后的验证通信。watch 和 inspect 展示覆盖范围及选点依据。当前会话允许 fused 标志，定向补采携带原目标，局部候选触发重新选点时按方向维护重试次数并跟踪复用的画像版本。通过 tests/test_replay_path.py 检查采集、单写入、回退入池、晋级与历史记录。

## 时间精度与融合算子归因

msprof 时间戳在减去窗口起点后才转换为浮点微秒，保留同流重叠检查。按 AIC/AIV 和读写分别汇总有效 hit / (hit + miss)，不把 victim 计入访问量。融合算子专项接入 HOW，联合目标保留通信分析。

## 收益选点与局部候选回流

evolve 在原评审和写入请求中区分 WHERE / HOW。程序生成同流顺序及显式依赖模拟、性能参考和异常线索，评审按可用证据比较预期收益与成本。增加一次有界补采。TP8 在索引层仅收益门槛未过时采集局部对照，回退后可保留待组合源码并重新选点。原正确性、尾延迟和独立留出门槛保持不变。详见 [选点与证据](EVOLVE.md#选点与证据)。

## DS41 重复前缀与诊断开销

evolve 记录独占阶段时间，当前会话可用 phase 标记外部工作。TP8 支持按运行隔离的原生前缀快照、慢卡额外回放采集与离线算子计数器。快照与硬件采集按需启用，保持已有正确性与晋级门槛。详见 README 的 DS41 TP8 章节。

## 当前会话接管

默认由当前 CodingAgent 通过 watch、inspect、submit 直接主持 evolve。支持解释方向选择、按热点定位源码、主动补采和可选本地多文件工程重启。DS41 使用 RSI_CODER=current。热更新耗时保留为观测量，取消默认十秒门槛。vLLM 策略的配对比较改用逐请求 TPOT 均值。详见 [任务协议](EVOLVE.md)。

## 常驻源码控制器

[evolve](EVOLVE.md) 统一常驻策略与 DS41 源码试验。五路并行分析共享基线证据，单个编写端经 Python、文件信箱或 Codex CLI 返回版本。每次晋级或同方向三次失败重新采样。增加同基线候选组合、按环境隔离经验、切换见证及恢复检查。保留静态复核与旧实验协议。CPU 示例已实跑，Codex CLI 契约及硬件适配使用模拟测试，昇腾切换时间需设备验收。

## 2ca6efc 后的简化

保留静态复核、本地 Agent 与 TP8 实验的不同执行语义。共用交替配对顺序和噪声界限计算，TP8 只由 rank 0 读回并汇总各卡的热点。相同计划仅做一次最终请求，旧日志同计划对照不再计算加速比。源码归档复用已有快照，自动清理重复或失败的临时副本。未更改候选空间及统计阈值。

## 2026-12-24 · 模式 A

新增外部 Agent 值守协议、进度与心跳检测、版本化命令、逐轮审计、主动补采、停滞重采及可信源码副本实验。TP8 支持聚合八卡热点和外部计划广播。旧静态计划与默认自动搜索入口保留。使用边界见 [模式 A](MODE_A.md)。

## 2026-12-24 · 常驻反馈实验和噪声校准

新增 TP8 内环计时、候选图切换、逐包校验及外环热点选择。独立 CPU 计划增加 A/A 校准、跨轮复测和续跑去重。已验证 CPU 测试与模拟热点决策，八卡实测尚待完成。

## 2026-12-24 · ITL 与投机解码归因

时间线增加主机按包交付的 token 间隔、逐包均摊间隔、包间等待及两种接受率。分位数按有效 token 合并，预热和正式样本分开。未记录原始保留计数时接受率留空。工作区创建遇到 Windows 临时共享冲突时做有限重试，仍拒绝覆盖现有目录。

## 2026-12-24 · 等待设备时的外环复盘

增加外部回放失败的证据接口。限定文件范围并校验摘要，用失败场景驱动下一步检查。加载阶段显存不足单独分流，避免与算子数值错误混淆。

新增 `cycle --waiting` 和[操作手册](hybridrsi/skills/outer-loop/SKILL.md)。按场景与验收门槛选取最近可比结果，区分执行错误、正确性、尾延迟、缓存命中和收益不确定。结合任务及源码摘要识别重复失败。知识检索给出可复核引用，记录迁移条件与反例。复盘只提供建议。

## 2026-12-23 · 推理实验模板与正式轮次对比

分页实验增加 KV 实占与安装开销、连续与分页两种布局的原策略及调优回放对照。各场景分别标出最低平均 TPOT 和 TTFT。

从 HybridInfer 的整模预填与解码报告中提取八节 Markdown、离线 HTML 和 CSV 导出流程。`timeline` 按场景与槽位对齐多轮提交，比较首 token 和解码阶段。预热、诊断、独立参考和纯解码回放保留可追溯记录。输入、前缀命中或参考发生漂移时拒绝合并。

## 2026-12-23 · 加入第四个上游 DeepInfer

同步器和检索目录新增 [DeepInfer](https://github.com/deepseek-ai/DeepInfer/tree/cdd32f0ce5827ccdb817745d961d27c5353ec61e)。参考其调度器的 token 预算、缓存偏移和未完成请求续跑逻辑，为 HybridInfer 的单请求分块预填提供依据。检索入口从目录生成来源选项。原三仓清单不再触发 72 小时跳过，四仓完成同步后恢复常规间隔。

## 2026-12-22 · 为八卡模型区分常驻回放和冷启动

完整 DeepSeek 模型重新加载和打包需要数分钟。新增 `evaluate_replays`，在同一进程中交替回放 TP8 基线图和候选图，校验输入、校验范围、计时边界和执行次序。复用原有置信区间与尾延迟检查。结果保留为单进程筛选，冷启动晋级仍由原有实验流程决定。

## 2026-12-22 · 分离图重放和批次 KV 复用的收益

初测时较大的批次仍有逐请求读写 KV 的开销。加入两阶段实验计划生成器，分别复测普通解码与图重放、图重放与固定批次保留 KV。两次对照保持主机逐 token 接收，并使用各自的交替顺序冷进程基线。支持固定长度、中文和 AgentX 统计回放。首轮使用的 18 组示例计划仍可用。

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
新增硬件标定与 Roofline、跨卡 Notify 关联、短序列对照、HOW 定向诊断及诊断模块回退，保留原晋级门槛。详见 [诊断路径与验收](EVOLVE.md#诊断路径与验收)。

## 基于证据的优化决策

移除方向分数与加减分，改为机制级历史、冷却、反例和联合分析。支持 RSI_REVIEWERS 分配独立评审。DS41 小收益可建立临时链，正式版本继续执行严格对照与留出验收。

### 2026-12-25 · K7 profiling
Added independent K7 candidate ordering and paired output/counter checks for the A3 HybridInfer runner. Verification dominated a 24-interval trace, motivating communication trials before draft graph settings. Kept TPOT41 launch behavior unchanged.

## 九路归因和补采

保留原始导出，清洗并按设备、算子、形状和类型聚合。单窗口默认取耗时前 24 组内核，未选中事件作为背景参加回放。timeline.graph 提供最长路径前 64 个事件、间隙和关联边。显式依赖与流内顺序分开。关键路径与虚拟加速按最小松弛和总耗时最多选 32 组，前 12 组两两模拟 30% 降本。scenarios 保留全部配对，joint 只展示正协同。固定间隙模型不预测调度变化。窗口指标与按 token 归一化的节省分开读取。

以同版本、同负载为准。msprof 元数据 work 可按内核索引提供 name、flops、bytes、work_id、input_digest、reference_us、work_ratio、fused、stages。仅提交有来源的同窗口数据。Roofline 使用同设备同精度标定的 flops_s 与 bytes_s。Scaling 比较有效工作量，搬运和相同输入仅产生待核实线索。每次分析按 site 和配对检查 requires，缺证据先定向采集并重新选点，仍缺则记录 insufficient.json。HOW 重新采集也要重建报告。方向、修改、性能对照及接受情况保留在运行目录。

原生 A3 默认读取单份 NPU 导出。若每卡独立导出且有相关联的 trace_view，传入按逻辑 rank 排列的 rank_devices。匹配失败拒绝拼接，跨卡时钟偏斜未经校准。lengths 如 {0:8192,2:4096} 要求 test(2) 已准备同分母、同负载族短样本。enrich(profile,target) 可在当前版本绑定期间补入受核实的工作量与阶段数据。仅在确认 K7 86×72 诊断 ABI 和唯一内核映射后启用 plan40_kernel，单独采集 lane 0 的 tick 份额，不能外推整卡占比。采集失败查 error.json 与 captures。

原生适配器只热替换实际执行的 Python 方法，不重捕获已固化的图。每个用例预热候选，再按父版、候选、候选、父版测试，要求两个用例中候选最慢值均快于父版最快值。热替换限定于调用期间，退出恢复原绑定。以 formal.json 和对应的累计候选源码为交付依据。实机验收需核对无插桩计时、设备分配、原始导出和命中记录。

## Native K7 evidence and isolated trials
Added mixed TP8 replay, explicit assumption tracking, collective simulation, hardware inventory, measured capacity, MemoryAccess traffic, stage-specific diagnostic instrumentation and native candidate review. Separate cold trials preserve the active library. Validate with unittest discovery, historical exports, a matching diagnostic build and device probes. Recheck the ABI and vendor specifications when changing platforms.

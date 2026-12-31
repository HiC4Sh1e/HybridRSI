# HybridRSI

默认由一个 Agent 读取 profiles 下的精简报告，自主选点并编码。运行时能力见 runtime_capabilities.json，逐轮证据见 rounds 目录。支持 --goal 指定优化目标，--verify 驱动服务启动前的功能验收。DS41 在同一实验内自动复用兼容 KV 前缀。使用边界与示例见 [任务协议](EVOLVE.md#目标驱动与跨轮-kv)。

## 使用当前 CodingAgent 自主研发

在已打开本仓库的 Agent 会话中，说“用 HybridRSI 优化目标模型，指定设备、工作负载、性能指标和时间预算”。支持 AGENTS.md 的客户端可按[操作指令](hybridrsi/skills/coding-agent/SKILL.md)主持实验。默认由当前会话看证据、读代码、编写和提交候选，无需额外 API。独立运行命令时必须有 Agent 接管任务，否则进程会等待到预算结束。

选点阶段从 msprof 原始时间戳精确计算相对时间。同目录的 trace_view.json 可补充单卡图汇合和 Event 依赖。用 watch 查看覆盖统计，inspect RUN --site N 查看选点依据。失败时检查 hardware 下的 timeline_status、timeline_error 和 dependency_error。详见[采集边界](EVOLVE.md#选点与证据)。确认融合实现后可在评审中传 `fused: true`，写入时加载[融合算子分析](hybridrsi/skills/fused-kernel-analysis/SKILL.md)。

## 常驻源码自优化

使用 [evolve 与 CodingAgent 接入说明](EVOLVE.md) 运行单 Agent 分析和编码实验。CPU 策略与 DS41 图更新共用控制器，通过后更新基线，同方向三次失败后重新采样。

## 选择实验入口

外环根据性能证据决定下一步，内环执行候选、验证输出并测量。多个反馈层次可以共存。静态复核不参与在线决策。

| 目的 | 入口 | 生命周期 |
|---|---|---|
| 依据优化机会选点、生成和验证源码 | `hybridrsi evolve` 或 DS41 设置 `RSI_CODER` | 常驻进程，按版本晋级和回退 |
| 在相同条件下复核预设方案 | `hybridrsi optimize` | 独立进程，按计划校准与复测 |
| 复现旧版交互实验 | `hybridrsi agent start` | 本地模式或隔离源码快照 |
| 在 DS41 常驻引擎上筛选执行计划 | 根目录 `campaign.py` | 默认自动搜索，`RSI_AGENT=1` 交给外部 Agent 决策，共用 TP8 执行路径 |

包内 `hybridrsi/campaign.py` 供 `cycle` 做离线规划。各入口共用配对顺序与噪声计算，保留各自的测量边界和晋级条件。具体见 [TP8 实验说明](RSI.md)。

人工持续指导旧实验时，使用 [模式 A](MODE_A.md)。运行 `python -m hybridrsi agent --help` 查看监控、补采、提交、复核和停止命令。Agent 需保持会话并持续读取反馈直到终态。

[DeepSeek TP8 反馈实验](RSI.md) 使用 campaign.py 采集设备计时，按热点和历史收益组合已编译的算子变体及流水深度。设置 RSI_AGENT=1 交由 Agent 决策，默认保留自动搜索。下方 optimize 命令用于静态计划。

HybridRSI 是推理引擎的开发与实验框架。从一个可运行的最小引擎起步，用本地进程验证策略更新、状态迁移和回退，再通过配对实验选择下一轮基线。框架使用 Python 3.10+ 标准库，硬件与模型依赖由具体引擎提供。

## 等待设备时继续优化

从 `python -m hybridrsi cycle examples/campaign.json --waiting` 开始。该命令只读本地文件，输出 CPU 工作清单、可比失败场景、各候选的下一步和知识来源。无需启动设备。实际运行时换成自己的实验计划，例如 `python -m hybridrsi cycle work/tiny/optimization.json --waiting`。用 `--history` 指定实验根目录，用 `--upstream` 指向已同步源码。

按[外环操作手册](hybridrsi/skills/outer-loop/SKILL.md)复现失败样例，核验知识适用条件，执行 CPU 测试并记录本轮变更。资源可用后按原有实验计划完成实测。复盘工具不会执行历史命令或替换基线。

## 从空目录跑通

在仓库根目录运行。也可先 `python -m pip install -e .` 并在其他目录调用。工作区目标必须是新路径。

```console
python -m hybridrsi init work/tiny
python -m hybridrsi smoke work/tiny
python -m hybridrsi optimize work/tiny/optimization.json
python -m hybridrsi history work/tiny/.hybridrsi
python -m hybridrsi cycle work/tiny/optimization.json --waiting
python -m hybridrsi optimize work/tiny/optimization.json --resume
```

使用 `timeline` 生成的 HTML、Markdown 和 CSV 会同时展示 TPOT、ITL 分位数、每包有效输出数以及可选的投机接受率。输入格式与计时边界见[证据手册](hybridrsi/skills/evidence/SKILL.md)。

工作区包含 `adapter.py`、`bench.py`、`service.json`、`policy.py` 和 `optimization.json`。示例用小型整数输出层逐 token 贪心生成，对比稠密与预打包稀疏乘加。`smoke` 实际执行推理、策略更新与撤销、切换进程、回退原代，检查输出、前缀命中和进程身份。这个示例只证明工程流程。

## 导入 HybridInfer

将 [HybridInfer](https://github.com/HiC4Sh1e/HybridInfer) 放在同级目录，按其说明准备 PyTorch。下列操作复制 `hybridinfer/` 中的源文件与配置，并记下每个文件的 SHA-256。它不移动原仓库、不自动下载权重。原仓库变更后可创建新的工作区再次导入。

```console
python -m hybridrsi init work/boot --engine ../HybridInfer
python -m hybridrsi smoke work/boot
python -m hybridrsi optimize work/boot/optimization.json
python -m hybridrsi history work/boot/.hybridrsi
python -m hybridrsi serve --root work/boot
```

默认 CPU 计划执行 128 token 输入、batch 2、96% 目标前缀命中的重复序列。对比普通解码与 --packed。先做 4 对 A/A，再做 2 轮各 4 对独立 A/B。收益区间下界需超过 2% 与 A/A 绝对区间上界中的较大值，每轮及合并结果均需通过。旧计划默认不启用校准，设置 aa_pairs、cycles 开启。preflight 检查 CPU 实际计算，可加 --smi 检查管理接口。`serve` 按行读取本地 JSON。启动时先输出一条状态，随后可粘贴以下请求。

```jsonl
{"op":"infer","request":{"token_ids":[1,2,3],"max_new_tokens":4}}
{"op":"apply","path":"policy.py"}
{"op":"undo"}
{"op":"restart"}
{"op":"infer","request":{"token_ids":[1,2,3],"max_new_tokens":4}}
{"op":"rollback"}
{"op":"status"}
{"op":"exit"}
```

### 适配与恢复边界

`service.json` 指定工厂与配置，例如 `{"factory":"hybridinfer.adapter:create","config":{"device":"cpu"}}`。工厂接收字典，返回具备 `infer(dict)`、`health() -> True` 的对象。可选 `close()` 清理资源。迁移需要成对的 `export_state()` 和 `import_state(state)`。引擎负责 JSON 可序列化、版本与权重兼容检查。

| 操作 | 何时使用 | 结果与限制 |
| --- | --- | --- |
| `apply` / `undo` | 单文件请求策略 | 在同一进程执行 `selftest()` 后切换 `infer(engine, request)`。保留上个策略。任意全局副作用无法撤销。 |
| `restart` | 更换引擎实现或配置 | 拉起新进程，验证健康，在请求边界导出、导入并切换。默认保留旧进程。新进程使用默认策略。 |
| `rollback` | 已切换但需退回 | 默认将最新状态送回旧进程。`transfer:false` 保留切换前旧状态，放弃新代写入。 |

`restart` 可传 `spec`（`root`、`factory`、`config`），也可传 `probe`（`request` 与预期完整 `expected`）。探测在导入旧状态前执行。候选启动、校验或导入失败时保持原代。上一次备用代在准备下一次重启前释放，`keep_previous:false` 切换后释放旧代。`transfer:false` 可启动独立会话。进程超时会被停止，如有存活备用代可显式无迁移回退。

Python 接口支持一个线程准备候选、其他线程继续推理。快照切换会暂停新请求。标准输入命令按顺序执行。使用 `spawn` 时将入口放在 `if __name__ == "__main__":` 下。

```python
from hybridrsi import EngineSpec, Supervisor

if __name__ == "__main__":
    spec = EngineSpec("work/boot", "hybridinfer.adapter:create", {"device": "cpu"})
    with Supervisor(spec, timeout=120) as service:
        print(service.infer({"token_ids": [1, 2, 3], "max_new_tokens": 4}))
        print(service.restart())
        print(service.rollback())
```

仅加载审查过的本地代码和计划。工厂、策略及实验命令会以当前进程权限执行。控制面没有网络监听、身份认证、沙箱或分布式一致性协议。重启需要两份进程驻留和临时快照空间。大模型使用前评估内存、可迁移 KV 页及通信组共存条件。

## 昇腾验证

`python -m hybridrsi doctor` 仅读取 Python 包版本。先完成共享设备预约并确认逻辑设备映射，之后才执行以下命令。`--probe` 会在逻辑 0 号 NPU 上计算并同步。

```console
python -m hybridrsi doctor --probe
python -m hybridrsi optimize examples/hybridinfer-ascend.json
```

[昇腾示例计划](examples/hybridinfer-ascend.json) 直接从同级 HybridInfer 目录分别运行 eager 和图重放，覆盖 6K、16K、64K、128K、256K、512K 与 batch 2、4、8 的 18 组场景。K 取 1024，目标前缀命中 96%，逐 token 同步主机，候选必须观测到图重放。计划要求所有用例通过，并设置了每次运行超时。请按预约窗口调整矩阵、配对次数和超时。要使用已导入的快照，把两个 `cwd` 改成相对计划文件的 `../work/boot`。

该计划评估 HybridInfer 的小型本地模型。完整 TPOT41 模型、真实权重、多卡通信与生产负载需要独立证据。主机调度和分块传输会影响 TPOT，分块均摊值不代表逐 token 尾延迟。

### 复测逐 token 图重放和批次 KV 复用

从仓库根目录调用 [计划生成器](examples/decode_plans.py)。生成过程不使用设备，目标目录须为新路径。生成的 JSON 包含运行机器的本地路径，请留在工作区。可指定 `--length 524288` 单独复现一档长度。默认矩阵为 6 档长度和 1、2、4、8 四档批量。AgentX 路径指向 HybridInfer 提取的统计文件。

```console
python examples/decode_plans.py ../HybridInfer .hybridrsi/repeat --device npu:0
python examples/decode_plans.py ../HybridInfer .hybridrsi/chinese --case chinese
python examples/decode_plans.py ../HybridInfer .hybridrsi/agentx --case agentx --agentx ../upstream/AgentX/cases.json
```

确认已获得设备使用权，审查计划和代码，再按顺序运行。两个阶段分别比较普通执行与图重放、图重放与增加批次 KV 复用的图重放。每个阶段独立测量基线，固定 4 对进程，每进程预热 1 次并计时 3 次。逐次检查输出、命中与计时范围，拒绝没有实际重放的图。若要分卡执行，应为每个设备生成单独的输出目录和计划，按各自的基线比较。

```console
python -m hybridrsi optimize .hybridrsi/repeat/stage-0.json
python -m hybridrsi optimize .hybridrsi/repeat/stage-1.json
```

## 持续优化与验收

`optimization.json` 保存场景、门槛、基线和候选集。`cmd` 为参数列表，替换 `{python}` 和 `{output}`。`cwd` 相对计划目录，`env` 为环境覆盖，`sources` 可覆盖源码指纹的 glob 列表。默认包含普通目录下的 Python、Ascend C、C++ 和头文件。请单独记录权重、驱动、编译参数、固件和拓扑版本。敏感值通过进程环境传递，实验目录会存储完整计划与日志。

1. 为每个候选记录假设及变化。每对使用独立进程，按 AB、BA 交替顺序执行。至少三对，正式结论应按观测方差预设足够的重复次数。
2. 基准写 UTF-8 JSON，根字段含 `model`、`device`、`passed`、`accuracy`、`results`。每项包含 `case`、`length`、`batch_size`、`tokens`、`tpot_ms`、`p95_ms`、`prefix_hit_rate`、`output_digest`、`passed`、`accuracy`。正确率要求 1，计数和时延必须为正。不同计时范围、输入摘要、命中率、提交 token 或输出摘要会阻断推荐。提供的 dtype、种子、拓扑和预热设置也参与一致性检查。
3. 每个用例的收益为 `1 − 候选总 TPOT / 基线总 TPOT`。使用 2,000 次配对自助重采样，95% 区间下界必须高于 `min_gain`。p95 中位数增幅不得超过 `max_p95_growth`。`max_tpot_ms`、`max_p95_ms` 约束每轮绝对值，`min_prefix_hit` 限制实际命中率，`required` 固定完整用例集合。少量配对的区间只适合筛选。
4. 全部用例通过后，按最差场景收益选择推荐。没有合格候选时保留基线。命令失败或证据无效时返回非零状态，纯性能门槛未通过时仍正常归档。查看 `decisions`、`rejections` 和 `reason`。
5. 每次运行在 `.hybridrsi/<场景摘要>/<运行编号>/` 下保存计划、逐次日志、报告和决策。`--out` 可改根目录。`--resume` 仅在当前可信计划中找到同名、命令及源码摘要一致且门槛相同的方案时，沿用上次推荐。协议相同时跳过已测版本，没有新候选返回 no_new_candidate。需要主动复测可省略 --resume。没有自动修改部署。

## 推理报告与综合时间线

使用内置的[八节 Markdown 模板](hybridrsi/templates/timeline.md.tpl)和[离线交互模板](hybridrsi/templates/timeline.html.tpl)生成一份可复查的报告。以下示例假定两个仓库位于同级目录。

```bash
python -m hybridrsi timeline ../HybridInfer/benchmarks/ds41-timeline.jsonl.gz --baseline eager128 --extra ../HybridInfer/benchmarks/ds41-ablation.jsonl.gz --out results/prefill
```

打开 `results/prefill/index.html`，按场景比较方案，或展开全部场景。综合图仅使用正式轮次的算术平均。逐批视图保留独立参考、预热和诊断。配套生成 `report.md`、`mean-timeline.csv`、`matrix.csv` 和 `requests.csv`。纯解码回放另存为 `replays.csv`，补充实验单独输出，文件名以 `extra-` 开头。报告的输出目录应按实验分开。

输入为按时间顺序记录的 JSONL 或 JSONL.GZ。每次调用写一个 `event=timeline`，包含整数 `serial`、`case`、`arm`（也可用 `kind` 或 `variant`）、`phase`、整数 `rep`、`begin`、`end` 和按槽位排列的 `rows`。同一批的时刻使用同一单调时钟，单位 ms。各行含 `slot,length,hit,begin,ready,first,last,tokens,errors,chunks,packets`。后两个数组按时序记录每次完成的时刻和实际 token 数，首 token 单列。推荐提供 `input_digest,output_digest,reference_digest`，检查输入和参考漂移、输出与错误数矛盾。参考实现见 [HybridInfer 的采集器](https://github.com/HiC4Sh1e/HybridInfer/blob/main/hybridinfer/ds41_timeline.py)。

正式轮次使用 `phase=measure`，从 1 连续编号。可用 `timeline_setup.repeats` 和 `timeline_complete.trials` 声明预期轮数和总批次。工具检查顺序、命中、分块与包计数、捕获污染和基线完整性。混合长度按槽位对齐，先减去本轮整批提交时刻，再平均各段时间。保留有偏差的结果并标红。跨方案结论需核对实际验证范围和尾时延，报告自身不执行策略切换。

对记录了 `prefix_install.kv` 和 `pages_end.kv` 的分页实验，报告单列按物理页去重后的显存、别名、前缀安装和场景内新增映射数。若同一场景的 `page_replay` 同时提供连续与分页、原策略与调优四组记录，还会生成独立的 TPOT 对比表，帮助区分分页和解码策略的影响。

## 归因与知识检索

```console
python -m hybridrsi diagnose examples/counters.json
python -m hybridrsi diagnose device.csv --length 6144
python tools/sync_upstreams.py --if-due
python -m hybridrsi knowledge "热重启" --source RSInfer
python -m hybridrsi knowledge "roofline" --source RedRSI-Serve
python -m hybridrsi knowledge "profiler" --source mindie-agent
python -m hybridrsi knowledge "chunked_prefill" --source DeepInfer
python -m hybridrsi knowledge "CANN HCCL" --mindie
```

[计数器示例](examples/counters.json) 使用合成数据，分析名义命中、实际复用、回放、提交吞吐、各卡到达偏斜和理想时延下界。使用相同时钟域、十进制 GB/s 及 TFLOP/s。TPOT41 CSV 读取 `layer=all` 事件，区分索引等待、双组投影与 KV 物化，保留角色和样本量。重叠窗口和跨角色时间不可相加。

[同步工具](tools/sync_upstreams.py) 读取 RSInfer、RedRSI-Serve、mindie-agent 和 [DeepInfer](https://github.com/deepseek-ai/DeepInfer) 四个仓库的默认分支，使用同级 `../upstream`，记录 `sources.json`。仅快进，拒绝覆盖本地修改或切换来源。周期调度器可每三天直接运行脚本。更频繁的检查可加 `--if-due`，来源清单不变且上次成功不足 72 小时则跳过。新增来源无需等满三天。

`knowledge` 默认只读本地目录，通过 `--upstream` 可调整路径。DeepInfer 的索引覆盖分块预填调度、序列进度、配置和缓存。每项保留相对路径、提交、文件摘要和有限片段。`--mindie` 额外向已安装的 MindIE Agent CLI 传递查询以获取知识引用。上游代码仅作参考，同步和检索均不执行上游脚本。

## 可复用流程与测试

- [引擎与昇腾接入](hybridrsi/skills/ascend-build/SKILL.md)
- [热更新、重启与回退](hybridrsi/skills/hot-restart/SKILL.md)
- [实验与 SLO](hybridrsi/skills/continuous-optimization/SKILL.md)
- [设备事件与归因](hybridrsi/skills/evidence/SKILL.md)
- [工程演进与设计来源](EVOLUTION.md)

```console
python -m unittest discover -s tests -v
```

框架单元测试使用 CPU 和临时目录。同步测试另需 Git。

## 大模型常驻回放

八卡权重常驻时，用 `hybridrsi.experiment.evaluate_replays(pairs, gates)` 检查交替回放。每对按基线、候选的顺序传入。报告写入从零开始的 `rep` 和实际运行顺序 `order`，偶数组先运行基线，奇数组先运行候选。每个 case 还要给出输入摘要 `input_digest`、计时范围 `timing_scope` 和已检查的 token 数 `checked_tokens`。至少三对，输入、输出、命中率和计时范围必须一致。

结果 `screen_passed` 只反映当前进程中的重复波动，不能据此推断跨重启收益。该接口不写入冷启动晋级历史。完整例子见 [HybridInfer 的 DeepSeek 八卡验证器](https://github.com/HiC4Sh1e/HybridInfer/blob/main/hybridinfer/ds41_report.py)。


## DS41 TP8 优化开销与硬件诊断

现有 campaign 容器内可按需启用以下选项。默认保留原始 pin 和轻量采集，避免未经核算的磁盘占用和诊断扰动。

```bash
export RSI_CODER=current
export RSI_PREFIX_DIR=/scratch/rsi
export RSI_AIC_METRICS=PipeUtilization
python campaign.py
```

- **前缀复用**。提前准备所有本地 rank 可见的可信、可写、高速目录，预留两套前缀的全部分片空间。每次启动创建私有临时目录。首次 pin 后用 HybridInfer PrefixKV.store 保存，切回相同 token 时调用 load_prefixes，沿用模型、rank、形状、dtype、前缀与输出检查。可恢复的缺片或校验失败触发全体 unpin 后重建。原生写入包含集体同步，磁盘故障、设备异常需终止本次运行。退出时尝试清理，强杀后需检查残留。仅限不改变 KV 语义的 Decode 补丁。独立请求基准与另一进程不复用。对比 prefix_pin、prefix_store、prefix_restore 总成本和输出摘要再决定是否长期启用。
- **逐轮记录**。主进程每完成一次试验就向 evolve/rounds.md 追加优化点、画像版本、选择原因、修改说明、分阶段实测收益、拒绝原因和耗时。轮号从 0 开始，与 decision-N.json 一致。暂存不计为晋级，按候选哈希关联后续 milestone-N.json 的累计复测。未进入试验的静态修复单独见 repair 文件。
- **阶段计时**。evolve/timing.jsonl 记录主进程阶段、尝试编号、起始偏移、成功状态、包含子阶段及独占秒数。summary.json 的 timing 按独占时间统计百分比，从进入 evolve 到汇总，初始化见 events.jsonl 的 ready。coordination 包含未细分的控制面与等待。analysis、edit 和 repair 包含等待回复的时间。当前会话在工作切换时调用 `python -m hybridrsi phase RUN ID read`，可选 read、write、compile、tool_wait，按约 200 ms 轮询记录至下次切换或提交。外部编译需标记，未标记部分保留在父阶段。并行操作仅标记主线程当前工作。计时不代表模型纯推理时间。
- **硬件归因**。每次 profile 选择图耗时最大的 rank，在额外一次同步见证回放中通过 torch_npu Profiler Level2 采集单组指标。可选 PipeUtilization、Memory、L2Cache、MemoryAccess，具体支持随芯片和软件版本变化。watch 返回 hardware 状态与 counter_sites，inspect --site 查看。原始文件在 evolve/traces 下。离线可提供 evolve/msprof/HEAD/kernel_details.csv 或 op_summary.csv，附同名 JSON，head、scope 必须与运行完全匹配。按设备、算子、输入形状和类型分组，缺失维度无法拆分。counters 按有效耗时加权，coverage 表示有效时长占比。计算或搬运活跃比例 ≥70%、L2 命中率 <50% 等仅触发复核提示。导出失败或无计数器时查看状态，不能推断带宽饱和或以此晋级。正式评测依旧使用无 profiler 的独立回放。

## 从瓶颈选点到单写入者

现有 evolve 入口自动执行 [选点](hybridrsi/skills/optimization-target-selection/SKILL.md)。用 inspect 查看 profile.opportunities、已复用的画像版本、补采请求和候选池。分析端可提交时间、成本预测及第二个目标，写入端按目标获取内核、通信或运行时 Skill 和验证要求。规则和数据口径见 [EVOLVE.md](EVOLVE.md#选点与证据)。

TP8 通过 RSI_AIC_METRICS=PipeUtilization 开启慢卡回放采集。没有计数器导出时仍能使用层和卡的诊断信息。指定共享 RSI_MEMORY 可跨任务复用同环境经验，使用 RSI_HARDWARE_ID 区分驱动、频率及其他标定条件。没有可信依赖关系时，不能宣称已经恢复全局关键路径。
TP8 标定、多卡回放、Scaling 和 HOW 定向补采的配置及限制见[诊断路径与验收](EVOLVE.md#诊断路径与验收)。

## 基于证据的优化决策

优化方向只作标签。跨卡共享同工作负载的机制经验，按可见收益、成功概率和实测成本选点。使用独立评审和 DS41 临时基线前请读 [任务协议](EVOLVE.md#决策复盘与增量验证)，交付以 formal.json 为准。

### Fixed-depth K7 experiments
Use `hybridrsi.k7.candidates(main_ms, tail_ms)` to order runtime settings by measured verification and draft/transition time. The external launcher must enforce physical device allocation. For each workload call `score(rows, baseline)` separately with paired case IDs, input/output digests, output length n, tpot_ms and counter deltas (rounds, drafted, accepted_count, positions). Positions count rounds accepting at least 1 through 7 proposals. Reject any mismatch before ranking. The target uses request-mean TPOT ≤ 3 ms and round-weighted acceptance ≥ 5.

## 单 Agent 归因与原生 A3

每次采集输出 profiles/<revision>/performance_report.json 和 agent_context.json。opportunities.routes 列出九类分析的覆盖及补采方式。targets[i] 对应 hotspots[i]。查看 direction-*.json 中的 requires、available_routes、missing_routes 和 probe，补采报告中的 probe_request 连接上一份证据。候选池、经验、专项技能随请求交给同一个 CodingAgent。具体边界见 EVOLUTION.md。

原生 K7 常驻进程在预热完成后调用下列入口，替换预设候选循环。使用全新的输出目录。test(i) 每次恢复缓存和状态，调用一次 hi.infer，核对 token 与 commits，失败必须抛错，成功返回无插桩 TPOT 毫秒数。0 用于筛选，1 独立验证。scope 记录设备、拓扑、环境、模型和代码版本、图与投机参数及负载指纹。tokens 为实测解码分母。默认 current 等待当前会话通过 watch/submit 响应。仅加载受信任的本地候选。

~~~python
from hybridrsi.native_a3 import run
result = run(model, hi, test, out, scope, tokens=128, rounds=12, seconds=600,
             provider="current")
~~~

按需传入 calibration、lengths、rank_devices、plan40_kernel、enrich。离线使用 python -m hybridrsi.native_a3 INPUT_DIR OUTPUT_DIR 回放 trace数字.json。旧同步 trace 只供诊断。无版本关联的 native_ticks.json 单独输出为 unlinked_ticks.json。

### A3 K7 native attribution

On the host run `python3 -m hybridrsi.a3_capacity > board.json`. Have the coding agent follow the vendor lookup in the target selection skill before interpreting peak rates. Inside an idle TP8 allocation run `calibrate(torch.device("npu:0"))` from hybridrsi.a3_capacity and save the returned JSON separately. Supply the dict as Native(calibration=...) and set RSI_A3_INVENTORY to the inventory file. Never benchmark during calibration.

Replay with `python3 -m hybridrsi.native_evidence CAPTURE_DIR NEW_OUT board.json --calibration cal.json`. Keep the original directory name and the captures subtree with profile-*.json or raw.json and optional contrast.json. Read profiles/*/performance_report.json, dependencies.json.gz and agent_context.json together. Missing or ambiguous events disable joins. Temporal joins, lane-zero samples, bandwidth estimates and different-prompt contrasts have different scopes. Savings from concurrent kernels cannot be added. For controlled scaling pass lengths and shorter matched screen cases at indices >=2, reserving index 1 for validation.

For diagnostic instrumentation use templates/k7/project_trace.patch only on the matching K7 86x72 ABI in an isolated copy. Set RSI_PROJECT_SHA256 to the reviewed diagnostic library digest for extended probes only. Use clean uninstrumented builds for comparisons.

Run `python3 -m hybridrsi.native_trial ROOT NEW_OUT REPORT PATCH TARGET --runner "$PWD/hybridrsi/templates/k7/validate.sh" --predicted-us VALUE` outside the resident worker, with the normal Ascend compiler/runtime environment and the same model. ROOT contains csrc, engine, hybridinfer and 3rdparty. Use the full queued file::function target. The seed8 runner requires an idle ASCEND_RT_VISIBLE_DEVICES TP8 group, RSI_DEVICE_LOCK pointing to the shared lock and absolute K7_RESULTS containing ax1229/ax{0,1}.json and trusted k7cache prefixes plus serial references. Without a runner the result is build-only. Review trial.json and run*.json. A separated ABBA screen is not statistical confirmation. The original tree remains active unless a reviewed candidate is separately promoted.

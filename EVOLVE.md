# 常驻源码优化

自优化由 [evolve](hybridrsi/evolution.py) 管理。它决定何时采样、请求代码、切换基线和退出。后端只处理一次候选的加载、测量、提交或恢复。算子试验共用这个流程，不另起一套晋级逻辑。静态计划、旧的人工实验协议仍可单独使用。

## 当前会话接管

```sh
python -m hybridrsi evolve ROOT WORKLOAD --rounds 20 --seconds 3600
python -m hybridrsi watch RUN
python -m hybridrsi inspect RUN --site 0
python -m hybridrsi inspect RUN
python -m hybridrsi submit RUN REVIEW_ID --reply review.json
python -m hybridrsi watch RUN
python -m hybridrsi submit RUN EDIT_ID --source candidate.py --why "实测热点、改法与反证"
python -m hybridrsi watch RUN
```

第一条命令常驻，在另一执行会话操作其打印的 RUN 目录。watch 等待至任务、终态或轮询超时，status 立即返回，stop 请求安全停止。每个回复绑定本次任务 ID，一次只能提交一个。当前会话收到 analyze 后选择单点或联合目标，site 为 profile.hotspots 原始下标。

```json
{"site":0,"name":"sparse_dot","mechanism":"跳过零乘","alternative":"索引成本主导","falsify":"有效乘法减少但目标耗时不变","confidence":0.83,"why":"热点循环包含大量零乘，检查非零索引遍历成本"}
```

联合目标加 partner 下标，停止用 {"stop":true,"why":"原因"}。编辑时可以用 `submit RUN ID --reprofile --why "原因"` 代替源码请求补采，消耗一个预算名额。会话可重新连接存活的 RUN。响应不包含用户凭据，实验文件和生成代码应保存在受信任目录。当前会话没有自动 token 计数，应使用轮数和时间预算。

## 工程热替换

本地 evolve 加 `--project` 后用 `--source candidate.patch` 提交相对 profile.original 的累计 Git unified diff。性能轮只替换宿主活动类的单个未装饰 infer 方法体，签名和模块其他内容必须不变。保持 PID、权重及引擎状态，配对重放核对两个版本。超范围修改返回修复提示，不自动重启。功能适配允许在独立工程树中修改多个 Python 文件。

## 本地复现

在仓库根目录使用 Python 3.10+，选择未占用的工作目录。

```sh
python -m hybridrsi init work/demo
python -m hybridrsi evolve work/demo examples/adaptive.json --agent examples/profile_agent.py --rounds 3 --seconds 180
```

示例在 CPU 上按热点改写生成器表达式，仅用于自检。结果随负载变化，可能没有任何晋级。输出位于工作目录下的 `.hybridrsi/evolve/<run>/`。查看 board.json 了解当前阶段，head.json 指向已通过的源码，decision-*.json 记录各轮判据，summary.json 和 audit.json 汇总结果。提交只影响本次常驻服务的版本和磁盘档案，不会改写引擎仓库。新实验默认从原始引擎开始。创建运行目录下的 stop 文件可请求在安全边界停止。

## CodingAgent 接入

- `--agent` 默认同一个 Agent 先选点再编写。可用 `--writer` 单独指定编写端。两项均接受 current、本地 Python 文件、inbox、codex。无默认模型，也不会在模型失败后改用预设补丁。
- 本地文件实现 `respond(request) -> dict`。默认选点与编写共用模块。分析返回 site、name、why、confidence，site 是本轮 profile.hotspots 的下标。分析员提交代码会被拒绝。唯一编写者按 contract 返回 source 和 why，可附 combines 列出同一基线候选 ID。source 是累积完整模块。用 `{"stop":true,"why":"无相应证据"}` 弃权或停止编写。
- 将示例追加 `--writer inbox` 可让外部编写者读取 request.json。分析端使用 inbox 时读取 request-角色.json。把回复先写临时文件再原子改名为同目录的 `<请求id>.json`。可回传 head 和 revision 检查过期。请求包括最新采样、当前源码、失败原因、分析投票和候选池。
- 选择 codex 需运行环境可调用已认证的 Codex CLI。使用只读工作区和标准输入，收取最后一条 JSON 消息。调用可能向模型服务发送源码、性能数据和历史记录，仅在获准后使用。CLI 只读限制不覆盖后续候选执行。Python Provider 和生成的候选均以本地权限运行，静态检查不能隔离任意代码，请在受控实验环境使用可信来源。
- RSI_TOKEN_BUDGET 按已报告的输入和输出 token 限制后续调用，开启时有效回复必须提供 tokens_used。并行在途调用可能超额。时间预算按阶段检查，不会强行中断设备操作。设备分配由外部租约和启动器管理。

## 一轮如何工作

1. 常驻引擎建立参考输出，分开采集基线计时和热点。分析角色包括计算、通信、运行时、模型和探索。方向仅作分类。按工作负载和机制匹配历史，结合 Timeline、成本与成功概率排序。RSI_MINDIE=1 可附加 MindIE CLI 固定知识查询结果。
2. 仅编写者生成补丁。按 AST 去重，检查入口签名并编译 Python。三次静态修复失败消耗一个预算名额并重新采样，不计入设备试验数。每次失败保留 repair 文件。
3. 常驻策略实现 infer(engine, request) 与 selftest()。同进程切换并检查输出和状态，再用 A/A 噪声、配对筛选及独立验证集判断请求耗时。vLLM Ascend 适配器面向 BS1 主机策略，筛选和留出比较同批请求的逐请求 TPOT 均值，末次 TTFT 供诊断。
4. DS41 按 [TP8 启动说明](RSI.md) 准备引擎与设备，在启动 guard.sh 前设置 RSI_CODER 为 current，或指定容器内可访问的 Provider 路径、inbox 或 codex。可选 RSI_ANALYST、RSI_ROUNDS 和 RSI_LENGTH。此模式直接进入同一 evolve，跳过原计划搜索。结果位于 RESULTS/evolve。各 rank 核对源码和绑定，重捕获图并验证实际命中，记录最慢 rank 的更新耗时。默认无固定热更新时长淘汰门槛，保留健康检查、正确性验证、进程通信超时和实验总预算。完整输出检查和 6/8/10 组筛选、确认、留出在切换计时之外。指标为图执行和回传耗时除以提交 token 数，与在线请求 TPOT 有区别。
5. 晋级后清空旧候选池，立即采集新基线。可恢复失败先还原再重写，同方向三次失败后重新采样。预算耗尽则停止。回退失败或进程组失效即中止。成功与失败进入按环境和负载隔离的经验库，可用 RSI_MEMORY 指定持久目录。候选池按方向保留同基线有正收益但未晋级的版本，最多提供四个给写入者。组合代码仍走全套验证。

## 昇腾扩展边界

DS41 候选提供 bindings(engine)，返回站点到 (对象, 方法名, 替换函数) 的映射。替换函数首参为原绑定方法。可使用 [Triton-Ascend](https://github.com/triton-lang/triton-ascend) 顶层 JIT 函数和可选 precompile(engine)。预编译在图捕获前执行，计入切换时间。禁止修改输入、全局状态或通信顺序。未自动提取独立算子或构造微基准。

可在采样前放置运行目录下 msprof/<head>/kernel_details.csv，同名 .json 要包含与 board.json 一致的 head 和 scope。同一次实验按内容摘要去重，每份导出只附加一次。按设备汇总 Name、Duration(us)，区分 HCCL。导出文件由实验者提供，默认基线名 default 可重复，需自行确认采集时间。累计时长可能重叠，不能直接当作可节省时间。当前没有自动启动 msprof-analyze 或自动进行跨设备重启。

## 选点与证据

TP8 的 evolve 默认采集 PipeUtilization，显式设置空字符串 RSI_AIC_METRICS 可禁用常规硬件采集。guard.sh 透传此变量、RSI_HARDWARE_ID 和 RSI_PREFIX_DIR。快照目录需在容器内可写，且 worker 必须实现快照接口。跨次运行复用经验时把 RSI_MEMORY 指向同一持久目录。

仅有 CSV 时提供同流估计 `streams_only`。同目录存在 trace_view.json 时尝试按实际流与时间匹配单设备图回放，用 MODEL_EXECUTE / MODEL_WAIT_COMPLETE 还原汇合，通过主机 event_id 和 connection_id 连接记录和等待。等待按完成点建模，输出拷贝计入窗口。检查 `timeline.coverage` 中的 graph_replays、graph_joins、matched_kernels、event_edges 和 event_waits。跨流依赖只覆盖已匹配部分。未自动恢复跨卡通信、融合核内部或资源竞争。图无法匹配时查看 hardware.dependency_error，可用显式 timeline 的 deps 补充。无法建图时保留汇总，禁止将缺失的模拟当作零收益。原始 L2 命中率按成对有效访问数汇总，coverage 表示有效行占算子耗时的比例。

HOW 匹配 fused、fusion 及 DS41 的 mx_mega_tp8、ag_indexed_layer_、ag_kernel_normal_ 等内核名，或接受评审布尔字段 `fused`。任一联合目标匹配时加载融合与通信两份专项，写入者仍需核实源码。

不增加独立优化循环。每次采样生成 profile.opportunities。复用基线时 reused_revision 指向上一版证据。review / analyze 内附 WHERE Skill。edit 的 skills 包含 HOW 专项与复盘指令。单个分析角色可以这样回复，数值仅为协议示例。

```json
{"site": 5, "partner": 6, "name": "overlap", "confidence": 0.6, "gain_us": 3.2, "cost_s": 70, "why": "列出对应窗口、可实现的缩减量、换算依据和否证条件"}
```

- site 和可选 partner 均索引当前 hotspots。gain_us 是成功条件下每目标单位节省的微秒。cost_s 从首次写入请求到验证或回退，包含修复。需要补证可用 probe 字段选择 PipeUtilization、Memory、MemoryAccess 或 L2Cache。TP8 重新采集慢卡计数器，普通后端重采画像。补采只允许一次，再次要求补证时记录 insufficient.json 并停在写入之前。
- analysis 文件记录角色、证据来源、模拟、历史样本、冷却和排序。新机制共享 Beta(1,1) 初始分布。已晋级或区间下界为正的小收益计为正向证据。无法测量、未命中、区间跨零和待验收版本不计成败。相同目标与机制的实测成本中位数优先。按预计可见微秒乘成功概率再除以成本秒数排序。缺成本时比较预期收益。confidence 只用于同分决策。choose 配合 reason 可以显式覆盖，不可跳过补采或冷却。
- decision 的 forecast 提供预测与最差门槛阶段相对收益。approximate_us 用画像基线折算，仅供对照。pool 中 latent 标识局部证据。TP8 的 layer_us 在只有 min_gain 失败时，以同一 screen 输入对比父版、候选各三次 eager 索引层计时，每次取各卡最大值。候选最慢样本快于父版最快样本时才标记，不能据此推断通信遮挡或晋级。旧的正收益待确认池仍区分保存，最多返回四个同 parent 版本。组合须由 writer 提交完整源码及 combines，再走完整验证。
- 自动识别的搬运名称、层间差、卡间差、历史最佳差仅作线索。跨长度对比需相同模型、环境、head 和前缀命中率。无工作量参考不推导算法复杂度。

### 时间线与硬件标定

在线或离线 kernel_details.csv 存在 Start Time(us)、Stream ID、Duration(us) 时，按设备和流排序，保留固定间隙。最大处理 50000 个事件，未知时间戳、同流冲突或超限时保留汇总。按累计耗时保留的 24 个 kernel 组之外的事件保持固定。最多模拟 32 个目标和前 12 个目标的两两组合。slack_us 为组中最小裕量，savings_us 依次对应耗时缩短 10%、30%、50%，joint 记录 30% 情景下超出两项单独收益之和的组合。没有显式依赖时 streams_only 不能恢复跨流同步、通信因果关系或资源竞争。fixed_idle_us 是各流间隔之和，不能作为空闲墙钟时间。

离线 RUN/msprof/HEAD/kernel_details.json 除既有 head、scope 外，可以附加以下字段。示例用两个并发事件演示。site 与 work 的键使用本次 CSV 按累计耗时降序分组后的零基下标，先核实组名、形状和精度。deps 为同一时钟下完成后才可开始的事件 id。tokens 必须等于窗口实际提交的 token 数，缺省只给窗口结果。显式 timeline 必须覆盖完整目标窗口。

```json
{
  "tokens": 2,
  "timeline": [
    {"id": "a", "site": 0, "stream": 0, "start_us": 0, "duration_us": 200},
    {"id": "b", "site": 1, "stream": 1, "start_us": 0, "duration_us": 150}
  ],
  "work": {"0": {"name": "MatMul", "flops": 1000000000, "bytes": 10000000}},
  "calibration": {"BF16": {"flops_s": 50000000000000, "bytes_s": 1000000000000}}
}
```

标定键与 CSV 的 Input Data Types 完全一致。工作量按整个组的窗口总量提供。用计算时间和搬运时间较大者估计下界，环境变更时更新 RSI_HARDWARE_ID。work 可选 work_id 表明可比较的工作组，reference_us 与 work_ratio 表示参考耗时和预期工作量比。没有标定或工作量时不填 Roofline 数值。

## 诊断路径与验收

TP8 在相同主机和共享运行目录下使用以下设置，guard.sh 会向容器传递。建议首次部署在短任务中观察调用兼容性与开销。

| 环境变量 | 默认值 | 含义 |
|---|---|---|
| RSI_CALIBRATE | 1 | rank 0 读取 npu-smi，测量 128 MiB 拷贝、BF16 和 FP16 矩阵乘。设备、驱动、拓扑、RSI_HARDWARE_ID 共同决定缓存键，持久目录使用 RSI_MEMORY |
| RSI_DISTRIBUTED | 1 | 硬件采集扩到所有 rank，合并失败保留慢卡画像和 distributed_error。设为 0 只采慢卡 |
| RSI_SCALE_LENGTHS | auto | 初始预算剩余超过 900 秒且主长度至少 16K 时，首基线采集 1/4 与 1/2 长度。空串关闭常规补采，显式长度如 16384,32768 在每个新基线采集，最多两点 |

Scaling 仅截取 screen 输入，保持命中比例，恢复主负载后再做正式验证。无法整除的点跳过。对照是各卡层中位数的最大值，relative_to_linear 仅作线索。短序列仍可能需要额外预填，900 秒是调度阈值，不能保证实际耗时。

多卡按同机 profiler 时间戳对齐，检查 launch_spread_us。仅对通信组、源、目的、Notify 标识和出现序号都匹配且时间顺序成立的记录建立依赖。仅将慢卡目录中同名同形状同精度的组作为目标，其余保留为背景。看 coverage.cross_rank 和 notify_edges 判断是否真的建立了跨卡边。未校准的时钟偏差、缺少组标识和融合内部等待都可能影响估计。没有可验证边时视为并行窗口模拟，不能推断跨卡因果。

WHERE 可申请 Distributed 或 Scaling。HOW 每个画像版本允许一次额外诊断，用 submit RUN ID --reply 文件提交。例如：

    {"probe":"Scaling","why":"区分索引扫描与固定开销"}
    {"probe":"Roofline","why":"估算访存下界","work":{"dtype":"BF16","bytes":4096,"flops":8192,"basis":"示例，替换为整个目标组的推导"}}

硬件实测仅是参考能力，不能视为芯片理论峰值。自动估算限可识别的二维同精度 NN MatMul。融合算子由作者给出工作量依据，缺数据时保持未知。硬件标称带宽来源见 [Atlas 950](https://www.hiascend.com/hardware/cluster)。

KernelStages 的回复还需 source 提供累计诊断模块，除 bindings(engine) 外实现 read_stages()，从本次回放的内部缓冲区读取，返回本 rank 新写的 CSV 路径，列为 stage,duration_us，最多 256 行。诊断与正式测试隔离，恢复原基线后读取 profile.how_probe.result。可恢复的探测失败记录 failed，设备或集合通信故障终止实验。正式版本移除所有探针。对已有隔离回放程序可用 kernel_probe.run_msopprof(argv,kernel,output) 限定采集一个 kernel，返回原始产物路径。工具不会自动改写内核或在常驻服务内拉起第二个模型。原生导出需按具体版本转换为上述 CSV，详见 [msOpProf](https://github.com/Ascend/msopprof/blob/master/docs/zh/user_guide/msopprof_user_guide.md)。

回归检查使用 python -m unittest discover -s tests -v。上板验收还应核对实际跨卡边数、阶段记录来源、标定缓存命中、短序列输出及恢复后主基线的 packet 与正式留出结果。

## 决策、复盘与增量验证

默认 analysis.mode 为 single，同一会话先 analyze 再 edit。选择权归 Agent，ROI 仅供参考。仅兼容旧任务时显式启用 RSI_REVIEWERS，按角色配置受信任的分析 Provider。

```json
{"compute":"compute.py","runtime":"runtime.py","communication":"comm.py","model":"model.py","explorer":"explorer.py"}
```

parallel_requests 表示独立请求，不能推断是五个不同模型。distinct 是去重后的可选假设数。没有强制凑票。重复三次失败后，该父版最近九次内同一目标和机制进入冷却。复核或留出仅因小收益或噪声失败，可额外细化一次。所有候选被冷却时返回 blocked，要改换机制或补证据。连续无晋级时每第四轮优先给尚未尝试且无需补采的候选。新方向不继承旧方向分数。

reduction 表示有依据的局部降幅，取 (0,0.5]，在 10/30/50% 单点模拟间插值。联合模拟只支持已建模的 30% 情景。可见收益受模拟及可信历史约束。未提供 reduction 时使用 30% 情景参考，不能当作实测收益。超出依赖覆盖的结论需要补采。用 changed_layers 列出实际改动层号，CLI 可重复传 --changed-layer。未声明命中目标层时跳过局部探针。该字段是写入者声明，需结合切换见证检查真实分派。

DS41 默认启用增量探索。RSI_INCREMENTAL=0 可选逐轮正式验证。探索初筛和确认仍需正确性、尾延迟以及区间下界超过 A/A 波动。初筛点估计超过噪声但区间不足时允许一次全新 12 对复测，替代先前结果。首次大收益直接走严格留出。小收益通过探索验证后作为 temporary 父版，临时链中每个版本继续复测。达到 5 项、预计累计降低 0.5%、15 分钟、临近截止或正常退出时，从 formal.json 对应版本对照整条链末版，复跑正式初筛、确认及独立留出，要求区间下界超过 max(0.2%, A/A)。失败撤销整链。已停止或时间耗尽时只恢复正式版。设备故障中止，不能承诺自动恢复损坏的进程组。

head.json 为当前探索版本，formal.json 为可交付版本。branch.json 记录未决链，milestone-*.json 记录正式对照结果。decision 的 temporary 不回填为单补丁成功，summary.accepted 统计单独晋级及整链验收通过的版本。里程碑验证在同一常驻进程串行执行，不代替冷启动验证。

## 目标驱动与跨轮 KV

```bash
python -m hybridrsi evolve engine workload.json --goal "优先优化通信，降低延迟"
python -m hybridrsi evolve engine workload.json --goal "从 TP8 适配 TP16 并降低延迟" --tp 16 --mode adapt_and_optimize --verify check_engine.py
```

--mode 可填 optimize、adapt、adapt_and_optimize。常用中英文短语自动识别，复杂目标显式传参。--tp 指 TP 组大小，不能用总卡数代替。--focus 支持 communication、attention、moe 或测量点字符串，--strict-focus 要求选中点和联合点都匹配，未匹配不派发写入。优先模式允许回落。限制作用于选点，不提供源码级隔离。原文写入 goal.json、任务和逐轮记录，请勿包含密钥。实际性能指标由后端定义，通用 Python 工程按请求时延评估。

适配在服务启动前复用 evolve 控制器。只支持 project 的 adapter.py 或 hybridinfer Python 工程快照。必须提供受信任的独立验收脚本。框架执行 python -B -X utf8 check_engine.py TREE GOAL_JSON，工作目录为候选树。脚本负责从 TREE 启动实际引擎、测量、清理所有子进程。标准输出仅返回一个 JSON 对象，诊断写 stderr。非零退出或非法响应视为验收器故障。正常功能失败仍返回 0，detail 说明首错。示例响应如下。

```json
{"tp":16,"startup":true,"correctness":false,"stability":false,"detail":"rank 3 output mismatch"}
```

tp 必须取自运行时组，不可从目标抄写。依次检查目标 TP（指定时）、启动、冻结参考输出、一致性与稳定性。缺失即未通过。仅连续通过项增加时保留新树，阶段进展不计性能收益。全部通过后才允许以剩余预算建立性能基线，工程候选继续执行功能验收。adapt/summary.json 中 project 为保留的工程路径，adapt/rounds.md 与性能阶段 rounds.md 分开。原工程不会被覆盖。该入口不修改外部 C++、启动器或 TP8 驻留后端。

DS41 常驻服务通过 RSI_GOAL、RSI_FOCUS、RSI_STRICT_FOCUS=1 指定性能目标，仅接受 TP8 性能阶段。默认 RSI_KV_REUSE=auto。仅在当前实验内复用冻结前缀，不复用生成 token、测量结果或跨进程实验快照。解码补丁必须保持 prefill 和 KV 布局。变更权重、布局或拓扑须重启。每次 prepare 检查前缀、作用域、缓存身份与可用的 match，所有 rank 协同恢复。支持原生快照 API 时临时存储在运行目录，可设置 RSI_PREFIX_DIR 指向有足够空间的已有目录。未指定该目录时 RSI_KV_REUSE=resident 可关闭自动落盘。退出清理临时快照。summary.json 的 kv 为累计 resident、restored、cold、invalid 次数，decision 文件记录上次决策后增量，含预热、补采和回退。计数按准备调用，非请求命中率。

## 统一入口与证据回放

本地运行 `python -m hybridrsi evolve ROOT WORKLOAD`。DS41 在已获租约、配置好 RESULTS、DS41_MODEL、END、PYTHONPATH 和 agentx.json 的容器里运行 `python -m hybridrsi evolve --engine ds41 --agent current --seconds 3600`。默认 run.sh 调用同一入口，外层仍用 guard.sh 管理资源。独立 optimize 是离线旧基准，RSI_AGENT=1 且未设置 RSI_CODER 时沿用旧人工协议。

每次采集生成 profiles/<revision>/performance_report.json 与 agent_context.json。前者保存程序化分析后的全部目标和联合场景；原始设备 trace 单独管理。后者保留编号和多维线索，长尾可能只有空占位。审查选点时通过 report_path 读取完整报告，或用 `python -m hybridrsi inspect RUN --capture REVISION --site 12`。从 decision-N.json 的 capture 字段取采集编号。复用时 profile 为新的决策版本。补采完成后单 Agent 再次选择目标。没有测量的字段不能推定为零。

runtime_capabilities.json 是当前后端支持的更新契约。rounds/R0000 下保存目标和候选摘要、更新回执、正确性、分阶段性能、反馈和时间。local_metrics.json 仅在下一次采集确实对应候选时生成。匹配相同目标、负载、调用次数和单位后的时长变化仅供诊断，不能证明因果关系。未命中或没有回执时不能推断更新成功。

DS41 候选保留 bindings(engine) 和可选 precompile(engine)。也可直接给出方法表，例如下列仅演示透传的负对照。

```python
def forward(original, *args, **kwargs):
    return original(*args, **kwargs)

HOT_METHODS = {"target_moe.fn": "forward"}
```

同 ABI 的 ctypes 函数可将值换成包含 library、sha256、symbol 的字典。先编译到独立目录并将完整 SHA256 写入动态库文件名，所有 rank 必须可读。框架检查摘要并沿用原型，不会从未知的 C/C++ 工程推导编译参数或证明二进制 ABI 兼容。候选须可信。capture 记录本 rank 图捕获的调用次数与转调原函数的次数，不能证明某条 NPU 指令执行或产生加速。所有转调均应复核是否存在 fallback。修改拓扑、布局或未暴露执行点须在功能适配阶段解决。

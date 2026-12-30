# HybridInfer 等待阶段验证与设备校准

适用于有可信 HybridInfer 源码、需要在设备空闲时段之外继续优化的团队。资源状态由调用者提供。HybridRSI 不探测资源所有权，也不会自动启动或切换已有实验。

| 阶段 | 入口 | 产物和决策 |
|---|---|---|
| 等待资源 | `cycle PLAN --waiting --engine ENGINE` | 用 CPU 实际生成 token、检查前端，再执行仿真，冻结报告。没有可比来源时先建立基线 |
| 查看计划 | `cycle PLAN --waiting` | 只读已有证据和本地知识。既不导入引擎，也不执行计划命令 |
| 设备就绪 | `optimize PLAN --screen FILE --engine ENGINE --device-ready` | 复核冻结条件，从可信原计划选取设备命令，交替做独立 A/B。只用实测作推荐 |
| 设备测量结束 | `optimize` 自动处理，必要时用 `calibrate --evidence` 重试 | 用观测到的接受轨迹重算耗时，保留独立测量检查校准。保存修正版本后重新执行等待阶段 |
| 没有设备，核验流程 | `calibrate --archive` | 用已有八卡日志复演拟合和留出。不能更新当前校准版本或推荐基线 |

## 1. 在 CPU 上复现

以下命令从 HybridRSI 源码根目录运行。相邻目录使用带 CPU 后端和校准数据的 [HybridInfer a45ed0b](https://github.com/HiC4Sh1e/HybridInfer/tree/a45ed0be1944ed73af1a9aa14afacfd1eee8f768) 或兼容版本。Python 3.10 以上，CPU 检查需要其 PyTorch 与 NumPy 依赖。HybridRSI 本身仍只依赖标准库。只对受信任的本地检出使用 `--engine`，脚本会在独立进程导入它。

```bash
python -m hybridrsi cycle examples/tpot41-cycle.json --waiting --engine ../HybridInfer
python -m hybridrsi cycle examples/tpot41-batch-screen.json --waiting --engine ../HybridInfer
python -m hybridrsi knowledge "CPU simulation calibration" --source HybridRSI
```

从第一条命令的 JSON 读取 `offline.screen`。下文的 `SCREEN` 表示这份文件。需要自动传递时，在 Bash 中执行下面的命令。工作目录可改用 `--history PATH`，后续迭代应复用同一历史根目录。

```bash
PLAN=examples/tpot41-cycle.json
ENGINE=../HybridInfer
mkdir -p .hybridrsi
python -m hybridrsi cycle "$PLAN" --waiting --engine "$ENGINE" > .hybridrsi/wait.json
SCREEN=$(python -c 'import json; print(json.load(open(".hybridrsi/wait.json",encoding="utf8"))["offline"]["screen"])')
python -m hybridrsi calibrate "$PLAN" --engine "$ENGINE" --screen "$SCREEN" --archive
```

如需检查热更新和进程切换，另用全新路径执行 `python -m hybridrsi init work/boot --engine ../HybridInfer` 和 `python -m hybridrsi smoke work/boot`。导入器自动选 `hybridinfer:create` 和 `model=local, backend=cpu`。旧源码仍支持 `hybridinfer.adapter:create`。`work/boot/optimization.json` 是小模型 CPU 计划，设备实验使用单独的 TP8 计划。

### 前端检查的范围

[检查进程](hybridrsi/cpu_check.py)固定从指定引擎目录导入，关闭 PyTorch 自动加载设备后端。**等待阶段不会运行实验任务中的 cmd、env 或历史命令**。检查每个计划形状，不能只用 B1 短例推断多批已通过。

- 逐槽生成确定性小词表输入。冷启动 B1 计算完整请求，另一个 worker 按声明预装前缀，执行同输入批量解码。逐 token 比较完整输出、每槽命中和批结束时的活动行。
- 用连续调度器校验未完成预填时的快照导入，逐轮比较恢复和不中断的调度事件。再发非法 token，检查拒绝后引擎仍可用。设备侧的 DS41 权重、KV 页、图和通信另行验证。
- 任一检查失败都会停止，修复后重跑。只有 CPU 全部通过才调用 [TPOT41 仿真器](https://github.com/HiC4Sh1e/HybridInfer/blob/a45ed0be1944ed73af1a9aa14afacfd1eee8f768/docs/CPU.md)。CPU 运行时间只用于记录检查成本。仿真单独读引擎校准表，不用小模型的速度或输出预测 DS41。
- 检查待测前端分支时把 `--engine` 指向该分支的独立副本。该路径一次验证一份源码。若两个分支均改动前端，分别执行检查并核对输出摘要。实际设备基线与候选仍须保持一致的请求口径。

## 2. 读懂结果并安排验证

单请求例使用 [tpot41-cycle.json](examples/tpot41-cycle.json)，每槽生成 1024 个 token，含首 token。比较同容量的 `capacity` 和 `optimized`，输入为 128K、256K、512K。重复输入的最后 128 token 未命中。示例假设每轮接受 5 个草稿，首 token 后有 171 个验证包。普通用户提示的接受率需要重新测量。

[多批例](examples/tpot41-batch-screen.json)的 B2、B4、B8 依次取混合矩阵的前 2、4、8 路。MoE 和 L20 的系数用于提出单项假设，历史 `tuned` 是整图配对比值。三个方案都没有绑定可执行的设备命令，因此 `runnable=false`，队列为空。只有给对照两侧绑定了已审查的执行器和来源后才能实测。

- `offline.ranking` 按候选的最差场景 TPOT 降幅排序。每组计算 `1 − 候选 TPOT / 基线 TPOT`，目标为正。默认用原始仿真。仅当同一证据轮覆盖两侧时才用各自的校准值，`gain_source` 区分两种口径。
- `priority` 表示最差降幅超过 `gates.min_gain + offline.margin`。只有可以执行的优先项进入 `offline.queue`。余量是筛选容忍值，不代表预测的置信度，也不修改实测门槛。
- `uncertain` 包含收益接近误差、未验证的混合形状及需要复核的历史风险。`regression` 指至少一项预估回退超过余量。`blocked` 表示同源码仍有执行、正确性、显存或输入问题。优先处理失败证据，保留反例。不要为填满队列而改小余量。
- 每条 `cases` 的 `lengths` 和 `prefix_hits` 按槽排列，`gates.required` 的三元组是场景名、最长输入、批量。相同长度批量的不同工作负载用不同场景名。`scenario.output_tokens` 必须是单个整数且至少 1024。32K 输出在独立计划设为 32768。短输出不得改标签混入。
- `offline.profile` 选择 `single`、`four`、`five` 或 `batch`。`simulation` 只传 `plan`、`factors`、`lookahead` 和附加的 `dispatch_us`、`copy_us`、`host_us`。输入、命中和接受假设由两侧共用。传 `accepted` 或 `accepted_steps[槽][轮]` 可重放不同接受率。未命中尾长不是 128 时 TTFT 留空。缩短父阶段与其内部等待的假设不能重复叠加。

## 3. 设备就绪后复测

确保已有可用设备，已完成在途实验，核对权重、前缀缓存、拓扑、软件栈、运行命令和回退方法。模式 A 内环的 `waiting` 表示等待 Agent 的实验决策，应按 [MODE_A.md](MODE_A.md) 继续监测。不要把它当作空闲设备提示。

[八卡参考执行器](hybridrsi/tp8.py)调用 HybridInfer 的 `benchmarks/ds41_main29.py`，要求与[原对照构建](https://github.com/HiC4Sh1e/HybridInfer/blob/a45ed0be1944ed73af1a9aa14afacfd1eee8f768/benchmarks/DS41-MAIN29.md)匹配。在设备节点配置以下环境变量。保留相同计划和冻结版本，不上传权重或缓存。

| 变量 | 指向 |
|---|---|
| `DS41_MODEL_DIR` | 已就绪的 DS41 模型目录 |
| `DS41_CACHE` | 相同输入的已建前缀缓存根目录 |
| `TPOT41_CAPACITY_ROOT` | 已编译的 fa1531f 扩容对照，容量 526848，包含相应索引步长修改 |
| `TPOT41_ROOT` | 已编译的 94dc242 单请求优化分支 |

普通 524288 容量无法容纳 512K 用户输入、系统位置、输出和投机余量。示例不会截断或自动换用其他基线。以下命令仅在上述条件满足后运行。`--device-ready` 是调用者确认，框架不自动取得设备。

```bash
python -m hybridrsi optimize "$PLAN" --engine "$ENGINE" --screen "$SCREEN" --device-ready
```

1. 使用从 `cycle` 取得的文件。跨机器转移时复制完整的历史根目录，保留 `.offline/<context>/screens/<digest>.json` 及版本、历史实验与原始证据。`SCREEN` 改为目标机器上的实际报告路径。框架校验计划、来源、引擎、工作负载、历史和校准版本，变更后需重新筛选。默认回写与报告对应的历史目录。
2. 只从可信原计划读取命令，交替排列 A/B。示例每个实验组至少独立启动 3 次，每个长度预热一次再正式测量一次。需要仔细验证小幅收益时显式追加 `--include-uncertain`。它不能开启回退、阻断或未绑定的方案。带 offline 的计划不能使用 `--resume` 偷换对照。若要把胜者变成新基线，更新计划再筛选。
3. 结果目录下的 `trial-*.jsonl` 为示例原始记录，`trial-*.json` 为归一化的测量，`decision-*.json` 包含配对区间与拒绝理由。核验输出、接受轨迹、身份、工作量、实际命中、尾延迟与 SLO。`result.json` 的推荐只依据实测。仿真分数不参与最终置信区间或上线切换。
4. 观察 `calibration.feedback` 和 `calibration.updated`。若实测完成而校准中断，使用同一份冻结报告和 `optimize` 返回的 `evidence` 目录重试。校准会重新读取原始报告、摘要及配对验收数据。重复导入不累计样本。不要把单份测量摘要或单轮预热结果交给校准器。

```bash
python -m hybridrsi calibrate "$PLAN" --engine "$ENGINE" --screen "$SCREEN" --evidence "$EVIDENCE"
python -m hybridrsi cycle "$PLAN" --waiting --engine "$ENGINE"
```

### 适配其他测量程序

每个设备任务在 `cmd` 中声明参数列表、`cwd` 和非空 `sources` 文件匹配列表。`{python}` 和 `{output}` 会被替换为本次解释器和输出文件。执行器会收到 `HYBRIDINFER_ROOT`、`HYBRIDRSI_TRIAL`、`HYBRIDRSI_CASES` 和 `HYBRIDRSI_OUTPUT_TOKENS`。每次独立启动均须产生新的正式记录，禁止把模拟或归档输出改标签作为实测。

- 在标准 [optimize 报告](hybridrsi/experiment.py)基础上，返回 `kind=npu_measurement`、本次 `trial_id`、任务 `arm`、可复核的 `build_id`、`warmup≥1`、`reps=1` 和场景中的模型、设备、拓扑、精度、版本、输出长度。记录 `passed`、`accuracy` 和各组 `results`。参考执行器额外保存原始 JSONL 和摘要，并核对启动前后的引擎源码和动态库指纹。
- 每组提供 `case`、`length`、`batch_size`、`input_lengths`、`prefix_hits`、`prefix_hit_rate`、输入输出摘要、`output_tokens`、`checked_tokens`、`tokens`、`timing_scope=post_first_delivery`、`tpot_ms`、`itl_ms`、`p95_ms` 和逐槽 `accepted_steps`。其中 checked_tokens 包含首 token，tokens 统计首 token 之后的总交付数。P95 是主机逐 token 交付间隔的尾部指标，ITL 为首 token 后平均每轮耗时。
- 固定批每个槽都保留完整图轮数。每轮录入末包裁剪前的原始草稿接受数 0 至 5。只统计该槽仍需要交付的轮，最慢槽须恰好用完整个轨迹。检查 `ITL × 有效轮数总和 = TPOT × 首 token 后实际交付总数`。只提供接受率均值不足以校验这个关系。
- [完整矩阵](MATRIX.md)提供 B1 重复序列、B2/4/8 等长与混合批、32K 长输出的设备执行器，固定每槽 128 未命中尾长。接入不同模型、硬件或精度前应建立新的成本来源与验证范围。

## 4. 反馈如何影响下一轮

[反馈模块](hybridrsi/feedback.py)只更新局部解码系数。原始 HybridInfer 校准表、主干源码和部署配置均保持原样。

1. 按设备、拓扑、精度、模型版本、计时口径、输出长度、输入与前缀矩阵、引擎和验证代码分区。任务定义与来源摘要单独参与键计算，不能跨方案复用校准。记录构建及 token 指纹。外部依赖、驱动或权重变化时显式更新 `scenario.revision`。
2. 排除预热、A/A、异常、输出偏差、接受轨迹不一致和缺失证据。正式性能未达标的等价测量仍可用于学习。记录冻结时预测、按实际接受轨迹重算的预测、实测 TPOT 与 ITL。这样能分离接受假设变化与解码成本变化。
3. 对每个任务、每个形状保留最后一次独立启动作检查，其余样本按 `实测 TPOT / 未修正的轨迹回放 TPOT` 取中位数。避免在已缩放的时间上重复乘入同一修正。候选比例必须在 0.5 至 2 之间，留出绝对百分比误差严格低于当前版本，且不比原始预测差。否则保留原系数。留出结果用于选择系数，最终泛化能力还需下一次独立实验检验。
4. 在 `.offline/<context>/` 保存 `feedback`、`versions` 与生效的 `calibration.json`。更新时检查父版本并串行写入。下一轮 `cycle` 自动载入。按形状修正 TPOT 与 ITL，解码吞吐用相反比例。TTFT、层内等待和算子归因保持原值，若需要修正单个算子应另采设备事件。
5. **两臂仅一侧有实测时不能直接比较修正值。** 例如基线实际比仿真慢 10%，一个原本只快 1% 的未测候选与修正基线相比会显得快 10%。这种情况统一用未校准的仿真排序。未使用同一证据轮也按这个规则处理。

## 5. 本次离线复核

使用 PyTorch 2.6.0+cpu。在单请求 128K、256K、512K 逐项核对 3,072 个 token。混合 B2、B4、B8 共核对 14,336 个 token。全部与冷启动独立参考一致。两份计划均验证分块队列恢复和坏请求拒绝。单请求预估降幅为 2.95%、7.03%、14.05%，进入设备待测队列。

| 混合输入筛选假设 | B2 | B4 | B8 | 结果 |
|---|---:|---:|---:|---|
| 历史整图优化 | 8.67% | 9.49% | 10.39% | 优先验证 |
| MoE 各层耗时减少 10% | 3.56% | 3.71% | 3.67% | 优先验证 |
| L20 索引耗时减少 30% | 1.86% | 1.68% | 1.60% | 小于 2.2% 筛选门槛，待确认 |

[历史设备记录](https://github.com/HiC4Sh1e/HybridInfer/tree/a45ed0be1944ed73af1a9aa14afacfd1eee8f768/benchmarks/data/main29)复演采用每组最后一次重复为留出。capacity 用前 5 次拟合，optimized 用前 3 次。以下为留出样本 TPOT 的绝对百分比误差。

| 模式 | 128K 初始 → 候选 | 256K 初始 → 候选 | 512K 初始 → 候选 |
|---|---:|---:|---:|
| capacity | 0.1622% → 0.0234% | 0.1323% → 0.0039% | 0.1179% → 0.0099% |
| optimized | 0.0573% → 0.0014% | 0.0586% → 0.0015% | 0.1024% → 0.0375% |

六项均值从 0.1051% 降到 0.0130%。**这是同一启动内部的历史复演，没有新占用设备，不具备独立冷启动验收效力。** 复演不会修改活跃模型。运行集成测试可在执行 `python -m unittest discover -s tests -v` 前设置 `HYBRIDRSI_TEST_ENGINE` 指向可信 HybridInfer 源码目录。未设置时跳过该可选联测。

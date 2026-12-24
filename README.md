# HybridRSI

## 在常驻进程中更换图内计算和草稿代码

需要同步支持解码更新的 HybridInfer。以下命令从本仓根目录创建一个新工作区。工作区自带 [decode.py](hybridrsi/templates/decode.py.tpl)，示范将锚点和草稿展开为连续的单步前向。另有[批量校验示例](examples/decode.py)。仅加载经过审核的可信代码。

```bash
python -m hybridrsi init work/hot --engine ../HybridInfer
python -m hybridrsi serve --root work/hot --timeout 180
```

向服务逐行发送以下 JSON，每行检查 `ok`。首次图导出耗时计入更新操作。按机器速度预留超时，控制器沿用原有超时停止进程的行为。

```jsonl
{"op":"infer","request":{"token_ids":[1,2,1,2],"max_new_tokens":8}}
{"op":"apply_decode","path":"decode.py","probe":{"request":{"token_ids":[3,4],"max_new_tokens":8}}}
{"op":"infer","request":{"token_ids":[1,2,1,2],"max_new_tokens":8}}
{"op":"status"}
{"op":"undo_decode"}
{"op":"exit"}
```

Python 接口为 `Supervisor.apply_decode(path, probe)`、`undo_decode()` 和 `status()["decode"]`。观察进程号、模型对象标识、源码 SHA-256、解码代次、撤销能力、探测统计和第二次请求的前缀命中。普通策略的 apply、undo 与解码更新各自保留一层撤销。restart 按新配置加载默认代码，状态迁移仅搬运兼容的请求和 KV。rollback 恢复原进程持有的解码版本。

候选文件必须位于引擎根目录内，提供返回 True 的 selftest 和至少一个可调用的 propose 或 verify。省略的函数恢复内置实现。draft_width 和 graph 省略时继承当前配置。探测可直接给请求，也可用上例格式附加 expected，传入 token 列表或含 token_ids 的结果。必须执行至少一轮验证。CPU 上更新文件的 graph=True 选择 torch.export，昇腾选择 TensorGraphs。构造参数仍沿用 cpu_trace 与 graph 的原设备限制。其他设备不支持开图。更新同步执行，探测期间暂停新请求，正在推理或变更时并发更新立即失败。示例用的 Python 代码与模型共享进程和权重，必须保持权重、全局注册和输入只读，无法隔离任意代码副作用。

升级已有工作区时先检查启动响应含 `decode`。旧工作区持有独立的引擎源码副本，需先用升级后的双仓另建工作区并启动一次。此后更新候选文件无需重新加载模型。探测会对其他宽度各执行一次普通前向，有验证钩子时临时备份本地小模型张量。首次使用其他宽度的图会再次校验。

### DS41 直调的多进程切换

外部启动器暂停收单，确保所有 rank 空闲，在每个 rank 的同一位置调用下列代码。使用与直调进程相同的默认分布式组。普通单进程 serve 不启动 TP8。

```python
from hybridrsi import update_ranks

probe = dict(token_ids=prompt, max_new_tokens=8, dspark=True, ignore_eos=True)
status = update_ranks(worker, root, "heads.py", probe)
# All ranks run the same requests. For one-level undo, call on every rank.
restored = update_ranks(worker, undo=True)
```

[heads.py](examples/heads.py) 需要已加载 DSpark 和 Ascend 图环境。协调器核对文件、探测、当前版本、前缀、已解析的钩子及图模式，并在探测期间逐轮核对主机可见输出。全部成功后再恢复收单。仅支持确定性、只读且保持原 TP 集合通信顺序的函数。若某进程退出、设备故障或集合通信中断，停止整组服务并按集群流程重建。普通探测失败可以保留原版本。CPU Gloo 测试只覆盖控制流程，实际 HCCL 和 NPUGraph 仍需设备验收。


## CPU 单请求四模式自检

安装同一版本的 HybridInfer 或将其根目录加入 PYTHONPATH，使用 PyTorch 运行以下命令。

```bash
python -m hybridrsi local-decode --device cpu --prompt 1 4 5 1 4 5 --tokens 64 --draft-width 5
```

按顺序对比贪心、历史后继投机、图贪心和图投机。每组预热一次并复用同一提示前缀，再检查输出序列、图调用次数、草稿验证及引擎健康状态。CPU 图使用 torch.export。已分配的昇腾设备可指定 `--device npu:0` 使用 NPUGraph。单次耗时用于诊断，不代表性能收益。DS41 使用下方单独的 TP8 入口和三层 DSpark。

## DS41 常驻四模式对照

从本仓根目录运行，默认使用同级 HybridInfer 的 `benchmarks/ds41_compare.py`，也可用 `--engine` 指定源码目录。先审核引擎源码、模型和运行环境。以下命令只生成运行计划，无需 PyTorch 或 NPU。

```bash
python -m hybridrsi ds41 --model-dir "$DS41_MODEL" --tpot41 "$STOCK" --output results/direct.jsonl --graph --speculative --check-rollback --dry-run
```

取得同机八卡使用权、准备好 HybridInfer 的 `docs/VLLM-ASCEND-MODEL.md` 所列 CANN、vLLM 与算子后，去掉 `--dry-run` 启动一次 TP8。模型和前缀在各模式间复用，每次运行需指定新日志。默认只跑 6144 个用户 token、64 个输出，预热一次，正式三次。可用 `--lengths` 和 `--repeats` 调整。单独指定 `--graph` 比较贪心与输出头图，单独指定 `--speculative` 比较贪心与五候选 DSpark，双开会跑全部四种组合。仅投机实验可加 `--check-rollback` 验证计时外的 18 轮受控拒绝。

在 CPU 上复核新格式日志时保持原模式、长度和重复次数。

```bash
python -m hybridrsi ds41 --verify --output results/direct.jsonl --graph --speculative --check-rollback
```

逐请求核验 rank 表决、前缀命中、摘要、交付时间、KV 提交位置、目标与草稿重放增量。汇总只含正式轮。接受率以原始通过数为分子，`committed_drafts` 排除了被截断的草稿。日志来自 rank 0，核验依赖引擎如实记录全体表决。历史日志缺少单请求图增量时使用原版分析器。固定运行顺序可能影响计时，结果供对照，不会自动变更服务配置。

让 Coding Agent 主持优化时，优先使用 [模式 A](MODE_A.md)。运行 `python -m hybridrsi agent --help` 查看监控、补采、提交、复核和停止命令。Agent 需保持会话并持续读取反馈直到终态。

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

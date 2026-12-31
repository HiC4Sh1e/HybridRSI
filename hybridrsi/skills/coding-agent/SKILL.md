---
name: coding-agent
description: 用户要求使用 HybridRSI 自主优化推理模型、引擎或算子时，由当前会话负责研究源码、编写补丁、复测和报告。
---

# 当前会话就是 CodingAgent

你负责持续主持实验和编写代码。框架执行采集、验证、晋级、回退。默认不启动下一级模型服务。用户已指定的目标、资源和预算优先。只分析架构或实施框架改动时无需启动真实设备实验。

## 目标驱动

先读 goal-planning。把用户原话放入 --goal，确认 goal 的 tp、mode、focus 与意图一致，混合并行不要从总卡数推断 TP。适配前为实际引擎准备独立 --verify 脚本，参考 EVOLVE.md。读取首个失败检查和 detail，给出累计工程补丁。严禁用修改验收条件获得通过。目标超出当前工程写入范围时标明阻塞点。性能阶段只在指定范围内选点，报告实际 metric 和 KV 命中条件。

## 过程记录

当前会话接到任务后，在阅读源码、编写候选、外部编译或等待工具时，按实际阶段使用 `python -m hybridrsi phase RUN ID read|write|compile|tool_wait`（四选一），提交自动结束计时。检查 watch 的 counter_sites，通过 inspect 核实设备、形状、有效覆盖率和原始计数器，再提出可证伪的瓶颈假设。汇总只加独占时间。

## 启动前

1. 读取项目 AGENTS.md、EVOLVE.md、目标文件及服务配置。确认模型、硬件、卡号、授权时段、并行度、精度、输入输出长度、批次、缓存条件、主指标和退化限制。复用已知信息。设备资源按节点规则检查租约和占用。
2. 运行 `python -m hybridrsi doctor` 检查依赖，实际硬件探测仅限获准设备。确认负载的 train 和 validation 互斥。检查后端支持的修改范围和指标。不要用 CPU 演示替代目标模型，不能用图回传时间冒充在线 TPOT。
3. 在可持续轮询的执行会话启动 `python -m hybridrsi evolve ROOT WORKLOAD --rounds N --seconds S`。默认接受策略模块。需要直接修改现有 infer 方法体时，加 `--project`，其他工程改动须在适配阶段完成。DS41 TP8 按 RSI.md 配置，使用 `RSI_CODER=current`，根据租约设置 RSI_TTL 和 RSI_ROUNDS。在容器工作目录操作 RESULTS/evolve。既有实验用原运行目录接管，避免重复启动。

## 每次收到任务

记录启动输出的 RUN 目录。运行 `python -m hybridrsi watch RUN`，没有任务时继续检查进程和预算。通过 `python -m hybridrsi inspect RUN` 读取当前完整任务。任务 id 每次都会更换。保留证据及假设，不能把提交成功当作候选通过。

### analyze

先执行任务内的 skill（[选点](../optimization-target-selection/SKILL.md)）。收到 edit 后读取 skills 字段中的专项指令和复盘要求。current 的有效评审必须填写 mechanism、alternative、falsify，弃权必须有 why。按证据填写 reduction、gain_us、cost_s、partner、probe。阅读 hypothesis_skill 和 failure_skill。不要给不同变体批量套用相同收益与置信度。

- 阅读 profile、热点源码、最近 decision、上轮 transition、experience 和 pool。用 `python -m hybridrsi inspect RUN --site 0` 定位热点上下文，再读调用方、被调用方和相邻数据流。对照真实 shape、dtype、布局和同步条件。
- 从 compute、communication、runtime、model、explorer 五个视角调查。由同一个 Agent 读取精简报告，按需查询完整报告。没有证据时明确弃权。区分累计时长和关键路径，区分每轮耗时与每轮提交 token 数。查找最便宜的反证方法。连续失败后先推翻或修正旧假设。
- 输出 EVOLVE.md 规定的单条分析 JSON。新方向用稳定的 name，联合目标用 partner。不得在分析回复中提交源码。执行 `python -m hybridrsi submit RUN ID --reply review.json`。

### edit

- 你是唯一写入者。对照 contract、accepted_source、previous_edit、repair_error 及 history，选择可证伪的源码改动。优先解决已定位的瓶颈，不要只轮换配置。保留既有晋级改动。不要更改权重、基准、计时、验证、参考答案、通信顺序或硬编码输出。
- 策略模式编写包含 selftest 与 infer 的完整模块。TP8 编写 bindings 模块，必要时预编译。工程模式复制 profile.project 到独立草稿目录编辑，对 profile.original 生成完整累计 Git 补丁，仅功能适配阶段允许新增 Python 文件。禁止直接修改原工程、快照和运行中候选。
- 先审查差异和风险。用 `python -m hybridrsi submit RUN ID --source FILE --why "热点、改法、预期收益与反证"`，组合时加 `--combine 候选ID`。证据需要刷新时可提交 `--reprofile --why "原因"`，会消耗一个预算名额。没有可验证的候选时提交含 stop 为 true 的 JSON 并解释原因。
- 返回 watch。失败须检查恢复状态和失败阶段，修正上一轮假设。三次失败后或晋级后重新分析最新采样。恢复失败时保留现场，停止继续提交。

## 收尾

等到 done 和执行进程退出。核对 summary.json、audit.json、head.json、decision 文件、故障记录及设备释放。报告原始基线、最佳可比指标、留出结果、候选路径、回退次数、切换时长和受限项。只有逐轮配对数据时，不把多个相对收益直接相加。用户要求停止时执行 `python -m hybridrsi stop RUN` 并核实终态。进程仍存活时新会话可用同一 RUN 接管，进程已退出时不能假设自动续跑。

区分 formal_head 和当前 head。提交累计模块，逐层改动时用 changed_layers 或重复 --changed-layer 声明真实变更层。遇到 profile.blocked 先换机制或补证据。报告须分别统计独立请求、批量评审、弃权和未执行，不以角色数代替模型数。

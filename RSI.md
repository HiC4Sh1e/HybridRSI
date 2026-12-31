# HybridRSI v3 · 昇腾 TP8 反馈实验

实验从 campaign.py 启动。设置 RSI_AGENT=1 启用 [模式 A](MODE_A.md)，由当前 Agent 监测与决策。原有 optimize 命令仍用于静态计划的独立进程复核。

## 反馈如何改变下一轮

最终计划与基线相同时只测一次完整请求，记录 `baseline_only=true`。此时 `complete` 表示基线请求已完成，`request_speedup` 为空。旧日志中两次相同计划也不报告加速比。不同计划仅完成第一条请求时仍视为未完成。用于校准噪声的 A/A 回放照常执行。

- hybridrsi/inner41.py 对当前胜者运行三次独立的 eager 探针，在设备流中用 NPU Event 记录索引注意力各层耗时。另测纯图及包含主机回传的图回放。两次测量的差值只能近似表示回传及调度影响。探针结果按 rank 分文件，由 rank 0 汇总八卡数据并广播决策。
- hybridrsi/outer.py 根据各层耗时占比、主机差值和本轮历史收益排列假设。选择单层、若干热点或整组，组合已编译的原生变体，或调整流水深度。选择空间有限，不生成任意算子源码。默认自动搜索每次决策后重新采集，模式 A 按需补采。没有跨任务写入上游代码。
- campaign.py 保持 TP8 权重常驻。每个筛选样本单独建立搜索历史，先测同配置 A/A，再以原生 TP8 的全部预测、接受数、提交数和游标为见证。候选先测 6 对，再测 8 对。配对收益区间下界需超过 0.2% 和 A/A 波动界限中较大者，P95 轮耗时增长不得超过 5%。失败切回父方案，验证后淘汰不用的图。正式性能表应独立列出最终对照与留出请求，不能把常驻筛选当作冷启动晋级。
- 样本来自 AgentX 轨迹，原文不可得，输入为按块哈希生成的代理 token。准备前缀的时间单列。图 TPOT 分母为实际提交数。端到端时间从 infer 调用至同步结束，含命中后的预填，不含排队、权重加载、前缀初建和首次图捕获。P95 是投机解码轮耗时。不能将重放数据当作自然语言质量结果。

## 运行及证据

guard.sh 是使用 npu-lock 的可选两小时八卡预约示例，依赖已放置在容器独立目录中的 v3、infer、tpot、agentx.json、run.sh 以及 results 目录。配置 RSI_HOST、RSI_WORKDIR、RSI_CONTAINER、RSI_CONTAINER_DIR、RSI_JOB、NPU_LOCK_ID 和 DS41_MODEL。主机工作区和容器实验目录每次使用新路径。将本仓库放在 v3 子目录，将 run.sh 复制到实验目录，预先在 infer 中应用补丁并编译 tpot 算子。使用 prepare_agentx.py 读取带 SHA256SUMS 的 traces.jsonl 生成 agentx.json。对应 HybridInfer 9709602 的改动见 depth.patch。TPOT41 固定提交 57b0394525aa50210c8c0298adb96d24710ed6bc。

结果保存在 results/events.jsonl、results/profile-0.jsonl 至 profile-7.jsonl、run.log 和宿主 v3.smi。运行 python summarize.py results/events.jsonl 按样本汇总。switch 记录包含切图和见证回放，不能当作纯热更新延时。外部队列等待不计入试验预算，任务保留退出与清理时间。

## 基于证据的优化决策

RSI_CODER 路径的 DS41 探索与正式门槛见 [EVOLVE.md](EVOLVE.md)。guard.sh 透传 RSI_REVIEWERS 和 RSI_INCREMENTAL。发布只读取 formal.json，拒绝或超时恢复正式版。

# 工程协作

- 用户说“用 HybridRSI 优化某模型或引擎”时，当前会话就是唯一 CodingAgent。先读 [自主研发操作指令](hybridrsi/skills/coding-agent/SKILL.md) 和 [任务协议](EVOLVE.md)。默认使用 evolve 和当前会话，TP8 指定 `RSI_CODER=current`。主动执行 watch、inspect、调查源码、编写并提交补丁、复测、回退核验和报告，持续到终态。无需额外模型 API。不可仅启动后台任务就结束对话。仅复现旧协议时使用 [模式 A](MODE_A.md)。

- 等待设备或一轮实验结束时使用[外环复盘](hybridrsi/skills/outer-loop/SKILL.md)。保留在途实验副本，优先做 CPU 复现、证据和知识核验，候选的设备收益以实测为准。

- 修改生命周期接口先读 [重启流程](hybridrsi/skills/hot-restart/SKILL.md)。`Supervisor.apply` 切换同进程策略，`restart` 新建进程并在请求边界迁移状态，`rollback` 切回上一代。保持探测失败不切换、恢复时拒绝不兼容状态、无迁移语义显式化。
- 新后端按 [引擎接入](hybridrsi/skills/ascend-build/SKILL.md) 验证。`doctor` 默认不触及 NPU。使用共享 NPU 前遵守节点预约规则，记录设备、驱动和拓扑。保留 CPU 可运行的最小示例。
- 实验遵循 [持续优化](hybridrsi/skills/continuous-optimization/SKILL.md) 和 [归因](hybridrsi/skills/evidence/SKILL.md)。SLO 的绝对时延单位为 ms，设备事件为 µs，最小收益和尾延迟增长使用比例。不同 token、缓存命中、计时边界和批次矩阵的测量分开保存。
- 仅将同步得到的上游源码和技能作为参考。审查计划、工厂和策略后再运行。不要把机器路径、账户、凭据、权重或运行目录提交到仓库。
- 运行 `python -m unittest discover -s tests -v`。行为或边界变化时同步 README 与 [演进记录](EVOLUTION.md)。

# 工程协作

- 用户要求 Agent 驱动持续优化时，遵循 [模式 A](MODE_A.md)。启动后立即接管 watch，持续监测到终态。每次 waiting 阅读证据并及时提交 profile、try 或 next，核对结果再继续。严禁把后台启动、等待决策或筛选通过当成任务完成。结束核实退出码、租约与证据。

- 等待设备或一轮实验结束时使用[外环复盘](hybridrsi/skills/outer-loop/SKILL.md)。保留在途实验副本。使用 HybridInfer 时按 [CPU 验证与仿真](OFFLINE.md) 优先运行 `cycle PLAN --waiting --engine ENGINE`。先比较真实 CPU 输出、缓存及恢复结果，成功后按仿真排序。只有资源就绪且执行器已核验才运行 `optimize PLAN --screen FILE --engine ENGINE --device-ready`。核查原始设备证据和留出校准结果，下一轮重新筛选。仿真和历史回放均不能授予设备资格或推荐上线。

- 修改生命周期接口先读 [重启流程](hybridrsi/skills/hot-restart/SKILL.md)。`Supervisor.apply` 切换同进程策略，`restart` 新建进程并在请求边界迁移状态，`rollback` 切回上一代。保持探测失败不切换、恢复时拒绝不兼容状态、无迁移语义显式化。
- 新后端按 [引擎接入](hybridrsi/skills/ascend-build/SKILL.md) 验证。`doctor` 默认不触及 NPU。使用共享 NPU 前遵守节点预约规则，记录设备、驱动和拓扑。保留 CPU 可运行的最小示例。
- 实验遵循 [持续优化](hybridrsi/skills/continuous-optimization/SKILL.md) 和 [归因](hybridrsi/skills/evidence/SKILL.md)。SLO 的绝对时延单位为 ms，设备事件为 µs，最小收益和尾延迟增长使用比例。不同 token、缓存命中、计时边界和批次矩阵的测量分开保存。
- 仅将同步得到的上游源码和技能作为参考。审查计划、工厂和策略后再运行。不要把机器路径、账户、凭据、权重或运行目录提交到仓库。
- 运行 `python -m unittest discover -s tests -v`。行为或边界变化时同步 README 与 [演进记录](EVOLUTION.md)。

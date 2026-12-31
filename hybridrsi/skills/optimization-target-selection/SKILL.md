---
name: optimization-target-selection
description: HybridRSI 单 Agent 选点时，依据当前画像选择最值得降低 TPOT 的目标，判断补采或联合优化。
---

# WHERE 选点
只做分析。读取 profile.opportunities、原始 hotspots、scope、失败记录和同一 parent 的 pool。读取 profile.leads 和 profile.opportunities.timeline.joint。长尾空条目通过 report_path 或 inspect 查询。自主选择单点或联合目标，引用 site、单位、负载、证据来源及能推翻它的观测。没有证据可 stop。不能提交源码。

1. 先核实目标计时边界、每轮提交 token 数和缓存条件。比较 peer_gap_us、rank_gap_us 和历史值前核对有效工作量。对长上下文检查增长率、路由偏斜和切分阈值。沿源码追踪重复搬运的生产者、消费者与必要的依赖。
2. 读 timeline 的 slack_us、10/30/50% 耗时缩减模拟和 joint。streams_only 缺少跨流、跨卡依赖。single_rank_graph 先看 coverage 中 event_edges 与 event_waits，图外算子无模拟值。单卡回放不能推断跨卡等待或融合核内部的因果关系。模拟为零时补采或寻找联合目标，手填收益不能跳过。固定空隙未必是空闲。窗口总和、eager 和 graph 不混用。被遮挡时检查另一分支，联合假设填 partner。不得把窗口收益填成 TPOT。
3. 区分固定工作量的 roofline 余量和可消除的工作量。计数器利用率只支持假设。关键证据不足时用 probe 请求一次 PipeUtilization、Memory、MemoryAccess 、L2Cache、Distributed 或 Scaling，why 写清目标与判据。已有 probe_request 仍不足时明确止步或另选有证据目标。
4. 返回 site/name/why/confidence、mechanism、alternative、falsify。弃权解释 why。能估计时同时给 gain_us（成功时每 token 或每请求节省微秒）和 cost_s（写入至验证秒数），在 why 展示换算与假设。选择单点或联合方向，优先可靠的单位时间收益。不能重复用票数充当独立证据。
5. 若源码确认目标或联合目标是融合内核，填写布尔字段 fused=true，在 why 写明 dispatch 和模板实例。仅有层号或耗时不能证明融合。

## 归因证据核对
查看 opportunities.routes 的覆盖、缺口和 probe。将本次判断不可缺的证据写入 requires 列表，可选 timeline、critical_path、related_path、roofline、virtual、joint、scaling、redundancy、fusion。用所选 site 的 routes 核对。联合方向指定 partner，检查 scenarios 中该对的实际模拟。补采生成新 revision 后按算子、形状和工作量重新定位，不能复用旧序号。若证据依然不足，保留 requires 或说明原因并停止。

path_us 是一条最长路径上的窗口耗时，slack_us 是最小松弛，exposed_us 是固定间隙下移除该站点的模拟节省，按 divisor 归一化。零松弛可以伴随零暴露。stream_order 仅说明顺序。缺跨卡通知时不能宣称卡间因果。diagnostic_only 只能辅助定位。冗余提示需要源码核查别名、布局、生命周期及副作用。融合核 counters 不能替代内部阶段实测。Roofline 必须核实工作量、设备标定和窗口一致性。写清哪些观测改变了选择，列出可反证条件。

## A3 原生算子
先核查 inventory。首次见到硬件组合或规格变更时，使用 web_query 联网查厂商规格，记录 URL、型号、精度、峰值单位、集群/封装/逻辑设备口径和换算假设。只发送公开产品型号，不上传 trace 和主机信息。网络不可用或型号不符时保留缺口。family_envelope 仅作参考，FP16 不替代 BF16、FP4 或混合精度。用同机同类型实测标定计算经验 Roofline。对超出标定的结果查计数口径。
逐项回答 native_review，键为 native_guidance.queue 中完整的 target，值写明行动、证据和反证条件或暂缓原因。先检查同签名 descriptor、最慢子阶段和同步等待，再查各卡每次调用的读写量及 leader 特有工作。禁止把 lane 0 等待归因成算术耗时。contrast_only 不用于选优。conditional 只能作为待验证情景。
改变 .asc 时在独立目录使用 python -m hybridrsi.native_trial，禁止从驻留进程替换动态库。交接 report、target、补丁和条件预测值。诊断补丁不能当成优化版本。复核 trial.json、两样本精确输出、提交序列、配对结果和预测残差，记录下一次验证或暂缓原因。
把 agent_feedback.json 与原 report 的 head、revision、target 配对。build_only 或 failed 不参与收益排序。查看全部 scenarios，区分未模拟与实测图模型中无协同的组合。

# 模式 A · 由当前 Coding Agent 持续主持实验

内环在服务器执行测试、采样、比较和回退。当前对话中的 Agent 负责监测、阅读证据、提出假设和提交下一轮。无需额外模型服务。单独启动 worker 不会唤醒已经结束的 Agent 会话。

![TP8 内外环](mode-a.svg)

## 设备等待与候选交接

等待设备资源时，在独立副本执行[CPU 前端检查和仿真筛选](OFFLINE.md)。用 `offline.ranking` 提出可证伪假设，记录命中形态和接受数假设。模式 A 控制文件中的 `waiting` 表示内环正在等 Agent 决策，应先响应现有会话。不要在持有设备的内环中另起冲突任务。已编译候选必须在当前 `options` 内，仿真的缩放参数不能直接当作算子开关。

设备可用后先完成在途实验。常驻筛选按下文继续监测，独立进程验收另用冻结报告和可信计划执行 `optimize`。只有独立实测的有效样本进入校准。复盘时把预测与实测差异、是否更改校准系数和未验证假设一起交给下一轮。

## 本地引擎

在已安装 HybridInfer 和 PyTorch 的环境中执行。每次用新的结果目录。第一条命令占用一个终端。Agent 应使用可轮询的执行会话，并立刻在第二个终端运行 watch。

```bash
python -m hybridrsi agent start trial --device cpu --length 128 --batch 2 --seconds 600 --target 1
python -m hybridrsi agent watch trial
```

watch 每 30 秒打印状态，在需要决策、异常或终态时返回。status 只读取一次。以下为示例，必须用实际 revision、options 和实测热点替换。提交后立即继续 watch。不要同时派多个 Agent 写同一目录。

```bash
python -m hybridrsi agent try trial packed --revision 1 --why 'decode 占主机时间最多，检验合批能否减少逐请求调度'
python -m hybridrsi agent watch trial --after 1
python -m hybridrsi agent profile trial --revision 2
python -m hybridrsi agent watch trial --after 2
python -m hybridrsi agent next trial --revision 3
python -m hybridrsi agent watch trial --after 3
```

在有效租约内可用 --device npu:0 测试 graph 和 graph-packed。主机 cProfile 含参考验证，不能代替设备算子计时。A/A 六对校准噪声，筛选与复核各六对，交替顺序。查看 last.checks 中的配对收益区间与尾延迟。target 为展示目标，达到相对收益门槛不表示满足目标。

### 修改源码

```bash
python -m hybridrsi agent start edit --engine ../HybridInfer --seconds 1800
python -m hybridrsi agent watch edit
# 根据热点在另一份工作树中改动单个因素，保留 diff，禁止修改参考答案、计时及验收逻辑
python -m hybridrsi agent try edit ../candidate --revision 1 --why '检验 KV 切片开销'
python -m hybridrsi agent watch edit --after 1
```

仅对受信任的源码使用。每个测量臂在独立解释器中执行 hybridinfer.bench，前后核对源码摘要。进程隔离不提供安全沙箱。只复制 hybridinfer 包内支持的源文件。保留原始工作树，胜者由 head 标识。源码模式与 TP8 常驻切图分开运行。

## DeepSeek V4.1 TP8

先按 [RSI.md](RSI.md) 准备独立容器工作目录、权重、算子和预约参数。在宿主上运行以下命令，另开会话持续检查排队和租约。卡未获批时不能启动计算。若节点时限不同，调整 TTL。

```bash
RSI_AGENT=1 RSI_CASE_LIMIT=2 RSI_TTL=900 RSI_MAX_WAIT=210 RSI_TARGET_MS=1 bash guard.sh
# 在容器内出现 results/shared_board.json 后，宿主另一个会话执行
agent() { docker exec -w "$RSI_CONTAINER_DIR" -e PYTHONPATH="$RSI_CONTAINER_DIR/v3" "$RSI_CONTAINER" python -m hybridrsi.agent "$@"; }
agent watch results
agent try results 0000030d2 --revision 1 --why '若第 32 层耗时突出，单独切换其 rows 变体验证'
agent watch results --after 1
agent next results --revision 2
agent watch results --after 2
```

计划前七位依次对应层 2、8、14、24、28、32、36，可取 0、2、3、4、5，后缀 d1 或 d2 表示流水深度。options 是建议，允许提交其他合法组合。设备事件按层取八个 rank 中最大值，skew 给出分布，critical_graph_rank 由纯图总耗时确定。层最大值不能相加当作同一张卡的耗时。host_fraction 是估算值。profile.tpot_ms 为探针观察值，收益以干净的 gate 和 events.jsonl 为准。

每个 screen 最多 20 次交互，next 结束当前搜索，继续最终对照和请求验证，再进入后续样本。留出样本不参加候选选择。查看 final、request、reject_full 和实际完成数。只完成筛选时不得宣布最终晋级。单机 next 直接结束。stop 无需版本号，在安全边界生效。超时标记 expired，进程被强杀时需检查退出码和最后心跳。

## 值守规则

1. 排队期间核对队列。获租后检查容器、设备、日志和 board。每 30–60 秒检查进度，直到完成、明确停止、超时或故障处理完毕。长时间预填时同时检查设备活动。仅有心跳不能证明推理在推进。
2. waiting 时先读 head、profile、seen、last、gate、目标差距和剩余时间。证据过期、收益异常或瓶颈不明时请求 profile。提出一个可证伪的假设，提交 try，核对返回的 ID 和决策。禁止无依据遍历或复用旧 revision。
3. 接受后自动重采。连续拒绝 3 次或 5 次自动重采，Agent 应检查对应源码、转向不同瓶颈或记录停止原因。正确性错误先检查见证与回退。时间不足时留出复核和退出窗口。
4. 板文件原子替换，ledger.jsonl 保存阶段和回执，inbox 保存命令。心跳超过 45 秒或阶段长时间不推进时检查进程、日志和租约，勿盲目重复启动。默认最多等 Agent 240 秒。结束时核对进程退出、释放本任务租约，汇报基线、各轮收益和拒绝原因、留出结果及限制。

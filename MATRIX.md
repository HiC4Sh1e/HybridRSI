# TP8 固定输出矩阵

目标是在同一份 [HybridInfer](https://github.com/HiC4Sh1e/HybridInfer/tree/a45ed0be1944ed73af1a9aa14afacfd1eee8f768) 下，检查前端、筛选方案、测量两臂、校准和重新排序。设备覆盖 DeepSeek-V4.1-Flash-1017、昇腾 950DT 八卡、单请求顺序预填、固定批 T6 解码。通用命令见 [OFFLINE.md](OFFLINE.md)。

本轮[实测报告与交互时间线](reports/tp8-matrix-20261230/README.md)按完成情况逐组列出实测、验收、校准和再筛选结果。

## 选计划

| 计划 | 输入 | 批量 | 每槽输出，含首 token | 对照 | 候选 |
|---|---|---|---:|---|---|
| [matrix-single](examples/matrix-single.json) | 6K、16K、64K、128K、256K、512K | 1 | 1,024 | capacity | optimized |
| [matrix-batch](examples/matrix-batch.json) | 上述六档等长和一个混合集合 | 2、4、8 | 1,024 | stock | tuned |
| [matrix-long-mixed](examples/matrix-long-mixed.json) | 混合 | 2、4、8 | 32,768 | stock | tuned |
| [matrix-long-512](examples/matrix-long-512.json) | 512K | 8 | 32,768 | stock | tuned |

K 为 1024。混合输入依次取 [6, 512, 16, 256, 64, 128, 512, 6] K 的前 B 槽。每槽精确命中长度减 128，命中率最低 97.9167%。同批各槽只改写未命中部分，不能复用其他槽的输出。给每个计划单独的场景版本，不能把不同输出预算的轨迹拼成一次配对。长输出是额外的压力场景。

- 单批使用 [tp8.py](hybridrsi/tp8.py)。为容纳 512K 加系统位置、输出和投机余量，fa1531f 对照只扩容至 526848，优化版是 94dc242 默认配置。B1 对照和多批 stock 使用不同树、图和缓存路径。跨批趋势描述整个服务路径，不能归因给一个算子。
- 多批使用 [tp8_batch.py](hybridrsi/tp8_batch.py)。两臂都固定外部 tpot41-batch 4a145135、1M 虚拟容量、8 槽、16 MiB 页池、启动命中率 95%、128 token 的预填图。stock 启用 Attention 和 MoE 批图，tuned 改用 flow_wire，将 Attention 通信重叠和双路 MoE 合并。短输入使用 V13，64K 起分别用 V11 与 V19。等长输入复用对应图，混合输入预先按各槽长度显式捕获索引计划。比较的是整个配置包的收益，不能相加推断某一个开关的贡献。

## 执行一轮

准备可信引擎和 [匹配的原生算子](https://github.com/HiC4Sh1e/HybridInfer/blob/a45ed0be1944ed73af1a9aa14afacfd1eee8f768/docs/BACKENDS.md)。在 HybridRSI 根目录执行。下列命令以混合长输出为例，其余三组使用表内相应文件。

```bash
set -e
ENGINE=$(cd ../HybridInfer && pwd)
PLAN=examples/matrix-long-mixed.json
HISTORY=$PWD/.hybridrsi/matrix
mkdir -p "$HISTORY"
python -m hybridrsi cycle "$PLAN" --waiting --history "$HISTORY" --engine "$ENGINE" > "$HISTORY/screen-result.json"
SCREEN=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["offline"]["screen"])' "$HISTORY/screen-result.json")
```

等候期间只做 CPU 校验和预测。CPU 的 prefill_chunk=4096 仅用于小模型冷启动参考，设备重放已有缓存后只预填 128。检查 CPU 结果和 ranking，保留整个历史目录。跨设备转移时按 [设备复测](OFFLINE.md#3-设备就绪后复测) 迁移，重新指定实际路径。

设备就绪后设置 `DS41_MODEL_DIR`、`DS41_CACHE`，缓存目录按未裁掉的前缀长度命名，如 6K 对应 6016。多批还需设置 `TPOT41_BATCH_ROOT` 指向编译好的 tpot41-batch 源码根目录。B1 设置 `TPOT41_ROOT`、`TPOT41_CAPACITY_ROOT`。每次启动校验 Python 源码与动态库摘要。核实每台机器的模型和缓存来源后，再执行下列步骤。复核时沿用相同 Python 版本，避免浮点聚合实现不同。

```bash
python -m hybridrsi optimize "$PLAN" --engine "$ENGINE" --screen "$SCREEN" --device-ready > "$HISTORY/device-result.json"
EVIDENCE=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["evidence"])' "$HISTORY/device-result.json")
python -m hybridrsi.matrix_report "$PLAN" "$ENGINE" "$SCREEN" "$EVIDENCE" "$EVIDENCE/timings.json"
python -m hybridrsi cycle "$PLAN" --waiting --history "$HISTORY" --engine "$ENGINE"
```

512K × B8 长输出计划在两臂显式设置 `HCCL_EXEC_TIMEOUT=600`。一次较短上限的启动在系统前缀阶段报告 507001 与 EI0002。复核时应先检查多卡同步与最早失败的 rank，不能只凭顶层 OutOfMemoryError 判断显存耗尽。调整参数后更新 scenario 并重跑 CPU 筛选，失败的启动不能计入三对样本。超时上限不改变请求预算和验收门槛。该计划的 launcher 标记表示在一个已就绪的容器中执行六次独立 torchrun，避免每次重建容器的故障面。每次都会重新加载权重、建图、预热和测量，不能将单进程六次重复作为替代。

B1 包含预期不触发共享的短序列。需复核回归且排名为 uncertain 时，在 optimize 中加 `--include-uncertain`。该选项不能放行 blocked 或 regression。每组用 AB、BA、AB 三对相互独立的启动。每次先装入缓存，按全输出长度预热一次，再测一次。预热不参与验收和拟合。禁止从旧目录补齐失败的启动。发现错误先保存失败证据，再从修正后的冻结计划复测。

## 验收与校准

1. 八卡共识校验每个槽的输入、完整输出及原始投机包。第 0 槽逐 token 对比重复序列参考，其他槽对比同输入的基线、预热、三次正式输出和所有 TP rank。保留每轮 cursor、保留数、接受数和六个候选的联合摘要。只核对输出字符串会遗漏末轮被截掉的差异。该门槛覆盖固定探针的一致性，不能外推到通用语义准确率。
2. 时间从进入 infer 开始计算。前缀装入单列，TTFT 含有序预填、位置重置及首 token 交付。对每槽取首末交付跨度 T 和首 token 后实际活跃轮数 R，TPOT 为 T/(N−1)，ITL 为 T/R。批量聚合先加跨度再除以相应总数。最早完成槽之后的图回放仍有原始包，既不算该槽活跃轮次也不算产出。P95 为每批输出逐 token 间隔，包内同时交付计零。逐请求 TPOT 分位另计，使用最近秩。
3. decode 吞吐为首 token 后有效 token 总数除以整批从最早首 token 到最后一次有效交付的墙钟时间。端到端吞吐用全部 token 和从调用到返回的整批墙钟时间。三轮吞吐合并分子分母。各场景配对 TPOT 降幅的 95% 自举区间下界需超过 1%，三次逐 token P95 的中位数增长不超过 5%，所有场景同时通过才推荐替换。
4. [报告导出](hybridrsi/matrix_report.py) 从原始记录复算测量、校准、版本和配对结果。launches 保留预热与实测时间线，rows 为正式汇总。forecast_ms 是本轮事前预测，conditioned_ms 是代入实测接受轨迹的重放，train_only_ms 是前两对拟合的原始提案。第三对决定是否接受该修正，selected_error 已经过筛选。next_forecast_ms 对原接受假设应用保留下来的缩放，适用于相同输入和版本。没有新的独立设备轮，不能把筛选后的误差当作下一轮实测。校准只改本地版本的整轮时延，TTFT 和算子内部分布保持原样。

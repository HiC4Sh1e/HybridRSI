---
name: hot-restart
description: 更新 HybridRSI 管理的推理策略或重启工作进程，并验证状态连续性、故障回退与资源预算。
---

# 热更新与回退

仅使用受信任的本地实现。启动 `python -m hybridrsi serve --root work/engine`，每次发送一行 JSON 并核对 `ok`。记录 `status` 的进程号、策略散列、代次与回退能力。

* 独立请求策略使用 `{"op":"apply","path":"policy.py"}`。文件提供 `selftest() -> True` 和 `infer(engine, request)`，同一进程内切换，使用 `{"op":"undo"}` 撤销上一版。测试和模块初始化避免修改单例、权重或全局注册表。
* 支持解码更新的本地工作区可使用  `{"op":"apply_decode","path":"decode.py","probe":{"token_ids":[1,2],"max_new_tokens":8}}`。检查 status.decode 的源码摘要、图捕获、重放和投机证据，保持 PID 与模型标识一致。使用 `undo_decode` 撤销上一版。DS41 直调由外部启动器在全部空闲 rank 同时调用 `update_ranks`。
* 核心实现或依赖变更使用 `{"op":"restart"}`。可传 `spec` 指向独立工作区及 `probe` 做候选输出比对。确认设备能容纳两份模型与暂存快照。旧进程在下一次重启准备前释放。迁移关闭时使用 `"transfer":false` 并单独核对会话重建影响。
* 比较前后固定请求返回的 token 和前缀命中。状态导入失败时先确认原进程仍健康。切换后异常可用 `{"op":"rollback"}` 将最新状态送回旧代。新代无响应或格式不兼容时，`{"op":"rollback","transfer":false}` 使用切换时的旧状态，可能丢失新代写入。

退出前记录过渡期间暂停、峰值内存和代次。跨进程 JSON 快照适合有限状态，生产级大 KV 需要引擎单独实现共享页或句柄生命周期管理。

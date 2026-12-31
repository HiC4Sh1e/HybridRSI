---
name: distributed-debugging
description: 定位多卡启动失败、通信挂起和跨 rank 分歧。
---

按 rank 收集第一个错误和最后完成的 collective，比较组成员、序号、shape、dtype 与 stream。先做小输入全组对齐，再扩大负载。出现设备故障时停止整组，保留首错；不可把超时或缺失 rank 判为通过。

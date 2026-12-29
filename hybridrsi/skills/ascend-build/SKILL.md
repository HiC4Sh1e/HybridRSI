---
name: ascend-build
description: 通过 HybridRSI 脚手架接入推理引擎、模型或昇腾后端，在首次可用性验证时使用。
---

# 构建与设备适配

从 HybridRSI 根目录运行 `python -m hybridrsi init work/engine`。已有 HybridInfer 源码时追加 `--engine ../HybridInfer`，换用新目录以保留既有实验。检查 `service.json` 指向的 `module:create`。工厂接收配置字典，返回具有 `infer(request)` 和 `health()` 的对象。需要跨代迁移时提供成对的 `export_state()` 和 `import_state(state)`。先冻结词表、位置编码、采样、权重与 KV 布局，保存短输入参考 token。

用 `python -m hybridrsi smoke work/engine` 验证 CPU 语义与前缀恢复。单独确认未命中、部分命中、批内退出和容量耗尽。引擎应在缓存版本冲突时拒绝导入。写下 GPU 或 CPU 特有算子在昇腾上的替代实现、精度约束和未覆盖的形状。

`python -m hybridrsi doctor` 读取依赖版本。在共享环境完成预约后，用 `doctor --probe` 检查分配的逻辑 0 号卡。按目标环境选择 `npu:0` 和精度，基线与候选使用同一设备映射。先检查单卡 eager，再按需要测图执行和多卡通信。图缓存键包含形状、dtype、KV 指针约束和并行拓扑。报告区分导入检查、设备执行、模型等价和真实端到端性能。

带 CPU 后端的 HybridInfer 导入后以 hybridinfer:create 启动 local/cpu。先用 smoke 检查 1K 真实输出、前缀恢复和回退，再从 HybridInfer 完整源码检出运行 cycle --waiting --engine。归档核验需要对应的 benchmarks 目录。小模型可验证前端状态和调度，DS41 权重、投机计算与设备图正确性须在目标设备单独核验。

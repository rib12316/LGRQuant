# LGRQuant 4-bit 推理内核 + 推理评估扩展

## 目标 (Goal)
在 LGRQuant 项目中新增 **4-bit 推理内核**（候选：Marlin / GPTQ-Marlin / 等价的 W4A16 内核）以及一个**可选的推理评估子流程**（接入 `run_inference_test.sh`），核心评估在 `Qwen2.5-3b @ /data2/llms/Qwen2.5-3b` 上达成：

- 显存 ↓ ≥ 50%（相对 fp16/bf16 baseline）
- 推理速度 ↑ ≥ 10%（相对 fp16/bf16 baseline，包括 e2e 与 per-token）
- 量化过程仅复用 `pipeline.sh` 的 Stage 1（ARQ + 逐块训练）和 Stage 2（E2E 蒸馏），跳过 Stage 3/4

## 约束 (Constraints)
- 整体使用 `dq_xx` conda 环境（Python 3.9.23, torch 2.1.0+cu121, sm_89 / L40S）
- 任何环境包变更必须先报告版本号给用户，用户下载完反馈后才能进入下一步
- 不引入 `ptq1.61` 环境到本任务（推理评估全在 `dq_xx` 跑）
- 设计与代码尽量与现有 `decoupleQ/linear_w2a16.py` 的风格一致（`LinearW2A16` → `LinearW4A16`）

## 当前状态 (Status)
- Phase 0：上下文探索 ✅
- Phase 1：澄清问题 — in_progress
- Phase 2：备选方案讨论 — pending
- Phase 3：分节呈现设计 — pending
- Phase 4：写入 spec 文件并自审 — pending
- Phase 5：用户复核 spec — pending
- Phase 6：移交 writing-plans 编写实施计划 — pending

## 决策记录 (Decisions)
- D1 (2026-04-30)：环境策略 = Stage 1 用 `dq_xx`、Stage 2 用 `ptq1.61`、**新加的 4-bit 推理内核 + 推理评估全部跑在 `dq_xx`**。pipeline.sh 现有环境切换不变。
- D2 (2026-04-30)：4-bit 推理内核首选 **原版 Marlin（IST-DASLab/marlin）**：sym + group_size=128。本任务专用 pipeline 配置 `--wbits 4` + sym + `--group-size 128`（覆盖默认 asym/g=64）。如果适配过程发现阻塞再 fallback 到 GPTQ-Marlin（auto-gptq）。
- D3 (2026-04-30)：4-bit 推理评估口径 = 与现有 W2A16 `inference_test.py` 完全一致：sample → wikitext2 PPL → lm-eval(piqa/hellaswag/winogrande/boolq) → `benchmark_speed`（max_new_tokens=128/2048, repeats=5, with peak_mem_gb）→ FP baseline 对照。达标依据：W4A16 vs FP16 baseline 的 `peak_mem_gb` 与 `per_token_ms`。
- D4 (2026-04-30)：`run_inference_test.sh` 入口形态 = 同一脚本 + `KERNEL=w2|w4` 环境变量切换；默认 `w2`，向后兼容现有行为。
- D5 (2026-04-30)：新增 `pipeline_fast.sh` 脚本，专跑 Stage 1+2，支持 `WBITS=2|4`（W2 → asym/g=64 现状；W4 → sym/g=128 + Marlin 路径），Stage 2 训练步数提高（待定具体数值，建议 600~1000）。
- D6 (2026-04-30)：必须修补 Stage 2 输出。当前 `quant_finetune.py` 仅 `save_quantizers` → `quantizers.pth`，缺失训练后的 LN/bias 等 FP 参数；新增等价 `save_true_quant_from_finetune` 让 Stage 2 也输出 `true_quant.pth`（结构与 Stage 1 一致），保证 `inference_test.py --true_quant_path` 一站式加载。
- D7 (2026-04-30)：`pipeline_fast.sh` 中 Stage 2 `--train_steps=2000`。
- D8 (2026-04-30)：W4 整条路径走 sym（不传 `--asym`），与 Marlin 原版兼容（无 zp）；W2 路径保留现状 asym/g=64。
- D9 (2026-04-30)：实现路线 = **Option A**（原版 Marlin + 自包装 `LinearW4A16`，与 `LinearW2A16` 1:1 对应）。
- D10 (2026-04-30)：里程碑分级：
  - M1（**关键、当前唯一焦点**）= Marlin 内核适配 + 权重打包正确性 + 推理产出非乱码（generation sample 通过）。
  - M2（次级，M1 完成后再追求）= 显存 ↓ ≥50%、per-token 加速 ≥10%。
  - M3（再次级）= lm-eval 4 任务每个任务 acc 与 fp16 差距 < 10pts。
  - PPL 仅观察、不作为通过条件。

## 错误日志 (Errors Encountered)
| Error | Attempt | Resolution |
|-------|---------|------------|
| (none yet) | | |

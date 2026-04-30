# Progress Log

## Session 2026-04-30 — Brainstorming kickoff
- ✅ 探索项目上下文：pipeline.sh、run_inference_test.sh、inference_test.py、decoupleQ/linear_w2a16.py
- ✅ 检查 dq_xx 环境：torch 2.1.0+cu121, transformers 4.37.0, lm_eval 0.4.4；**无** marlin/autogptq/awq/bnb
- ✅ 创建规划文件 task_plan.md / findings.md / progress.md
- ➡️ 进入 Phase 1：开始一次一个的澄清问题
- Q1 答复 → D1：Stage1+推理评估 = dq_xx；Stage2 = ptq1.61
- Q2 答复 → D2：4-bit 内核首选原版 Marlin（sym/g=128），fallback GPTQ-Marlin
- Q3 答复 → D3：评估口径与现有 W2A16 inference_test.py 完全一致
- Q4 答复 → D4：run_inference_test.sh 增加 KERNEL=w2|w4 切换
- Q5 答复 → D5+D6：新增 pipeline_fast.sh（仅 Stage1+2、Stage2 加大步数、WBITS 切换）；并修补 quant_finetune.py 让 Stage 2 也产出 true_quant.pth
- Q6 答复 → D7：Stage 2 train_steps=2000
- Q7 答复 → D8：W4 走 sym
- 选型确认 → D9：Option A（原版 Marlin + LinearW4A16）
- §1–§6 全部分节确认通过；§6 反馈细化为 D10：M1=内核+打包正确（当前唯一焦点）→ M2=性能 → M3=lm-eval acc
- ✅ Spec 写入 docs/superpowers/specs/2026-04-30-w4-marlin-design.md
- ✅ git init + 两次提交：baseline（ff35cdc）+ spec（8082122）
- ✅ Spec 自审：无占位符 / 内部一致 / 范围合适 / 无歧义
- ➡️ 等待用户复核 spec → 通过后移交 writing-plans
- ✅ Plan 写入 docs/superpowers/plans/2026-04-30-w4-marlin.md（15 Tasks，含完整代码）
- ✅ Plan 自审通过：spec 全覆盖 / 无占位符 / 类型一致
- ➡️ 等待用户选择执行方式（Subagent-Driven vs Inline）
- ✅ Task 2: marlin 0.1.1 安装成功（clone + build_ext --inplace, CUDA_HOME=/usr/local/cuda）

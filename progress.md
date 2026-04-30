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

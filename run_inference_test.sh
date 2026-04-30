#!/usr/bin/env bash
# 真量化推理测试一键脚本
# 默认评估：文本生成 + wikitext2 PPL + 6 个 zero-shot + speed benchmark
set -e

export CUDA_VISIBLE_DEVICES=0

MODEL_PATH=${MODEL_PATH:-/data2/llms/Qwen2.5-3b}
QUANT_PT=${QUANT_PT:-/data2/xx_llms/LGRQuant_output/stage1_arq_block/true_quant.pth}
GROUP_SIZE=${GROUP_SIZE:-64}

python3 inference_test.py \
    --model_path "$MODEL_PATH" \
    --true_quant_path "$QUANT_PT" \
    --group_size "$GROUP_SIZE" \
    --asym \
    --prompt "who are you?" \
    --max_new_tokens 128 \
    --temperature 0.7 \
    --top_p 0.9 \
    --repetition_penalty 1.2 \
    --ppl_datasets "wikitext2" \
    --lm_eval_tasks "piqa, hellaswag, winogrande, boolq" \
    --lm_eval_batch_size 16 \
    --benchmark \
    --benchmark_repeats 5 \
    --benchmark_new_tokens 2048 \
    --fp16_main

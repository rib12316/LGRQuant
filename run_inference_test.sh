#!/usr/bin/env bash
# 真量化推理测试一键脚本
# 默认评估：文本生成 + wikitext2 PPL + zero-shot + speed benchmark
# 用法:
#   bash run_inference_test.sh                  # W2 (兼容旧行为)
#   KERNEL=w4 bash run_inference_test.sh        # W4 + Marlin
set -e

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

KERNEL=${KERNEL:-w2}
MODEL_PATH=${MODEL_PATH:-/data2/llms/Qwen2.5-3b}

if [ "$KERNEL" = "w2" ]; then
    QUANT_PT=${QUANT_PT:-/data2/xx_llms/LGRQuant_output/stage1_arq_block/true_quant.pth}
    GROUP_SIZE=${GROUP_SIZE:-64}
    ASYM_FLAG="--asym"
elif [ "$KERNEL" = "w4" ]; then
    QUANT_PT=${QUANT_PT:-/data2/xx_llms/LGRQuant_fast/w4/stage2/true_quant.pth}
    GROUP_SIZE=${GROUP_SIZE:-128}
    ASYM_FLAG=""
else
    echo "ERROR: KERNEL must be 'w2' or 'w4'"
    exit 1
fi

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate dq_xx

python3 inference_test.py \
    --kernel "$KERNEL" \
    --model_path "$MODEL_PATH" \
    --true_quant_path "$QUANT_PT" \
    --group_size "$GROUP_SIZE" \
    $ASYM_FLAG \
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

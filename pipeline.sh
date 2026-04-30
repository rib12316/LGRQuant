#!/bin/bash
# =====================================================================
# LGRQuant 统一量化流水线
#   Stage 1: ARQ + 逐块训练 (dq_xx)
#   Stage 2: E2E 蒸馏 (ptq1.61)
#   Stage 3: 恢复性 LoRA + 合并 (ptq1.61)
#   Stage 4: 第二轮量化 (dq_xx -> ptq1.61)
# =====================================================================
set -e

# 切换到脚本所在目录，确保相对路径正确
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# -------------------- 可配置参数 --------------------
BASE_MODEL="${BASE_MODEL:-/data2/llms/Qwen2.5-3b}"
GPU_ID="${GPU_ID:-0}"
GROUP_SIZE="${GROUP_SIZE:-64}"

# 输出目录
OUT_ROOT="${OUT_ROOT:-/data2/xx_llms/LGRQuant_output}"
OUT_STAGE1="${OUT_ROOT}/stage1_arq_block"
OUT_STAGE2="${OUT_ROOT}/stage2_e2e"
OUT_STAGE3="${OUT_ROOT}/stage3_lora"
OUT_STAGE4="${OUT_ROOT}/stage4_second_quant"

# 阶段开关 (默认全跑)
RUN_STAGE1="${RUN_STAGE1:-1}"
RUN_STAGE2="${RUN_STAGE2:-1}"
RUN_STAGE3="${RUN_STAGE3:-1}"
RUN_STAGE4="${RUN_STAGE4:-1}"

# 日志目录
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "${LOG_DIR}"

# 显存监控临时文件
MEM_DIR="${LOG_DIR}/mem"
mkdir -p "${MEM_DIR}"

# 汇总报告
REPORT="${SCRIPT_DIR}/summary_report.txt"

# 时间/显存结果文件
TIME_ALT="${MEM_DIR}/time_alt.txt"
TIME_BLOCK="${MEM_DIR}/time_block.txt"
TIME_E2E="${MEM_DIR}/time_e2e.txt"
TIME_LORA="${MEM_DIR}/time_lora.txt"
MEM_ALT="${MEM_DIR}/mem_alt.txt"
MEM_BLOCK="${MEM_DIR}/mem_block.txt"
MEM_E2E="${MEM_DIR}/mem_e2e.txt"
MEM_LORA="${MEM_DIR}/mem_lora.txt"

# phase 跟踪文件 (用于 stage1 双模块监控)
PHASE_FILE="${MEM_DIR}/phase.txt"

# conda 初始化
source "$(conda info --base)/etc/profile.d/conda.sh"

# -------------------- 工具函数 --------------------
human_time() {
    local s=$1
    printf "%02d:%02d:%02d" $((s/3600)) $(((s%3600)/60)) $((s%60))
}

collect_pids() {
    local root_pid=$1
    if command -v pstree >/dev/null 2>&1; then
        pstree -p "$root_pid" 2>/dev/null | grep -oE '\([0-9]+\)' | tr -d '()' | sort -u
    else
        echo "$root_pid"
        ps --ppid "$root_pid" -o pid= 2>/dev/null
    fi
}

# 采样指定进程树在指定 GPU 上的显存占用(MB)
sample_mem_to() {
    local root_pid=$1
    local target_file=$2
    local pids
    pids=$(collect_pids "$root_pid" | tr '\n' '|' | sed 's/|$//')
    [ -z "$pids" ] && return
    local mem
    mem=$(nvidia-smi --query-compute-apps=pid,used_memory \
          --format=csv,noheader,nounits 2>/dev/null \
          | awk -F',' -v re="^($pids)$" \
               '{gsub(/ /,""); if ($1 ~ re) s+=$2} END {print s+0}')
    local cur
    cur=$(cat "$target_file" 2>/dev/null || echo 0)
    if [ "${mem:-0}" -gt "${cur:-0}" ]; then
        echo "$mem" > "$target_file"
    fi
}

# 简单显存监控：对一个 PID 持续采样，记录峰值
monitor_simple() {
    local root_pid=$1
    local out_file=$2
    echo 0 > "$out_file"
    while kill -0 "$root_pid" 2>/dev/null; do
        sample_mem_to "$root_pid" "$out_file"
        sleep 0.1
    done
}

# Stage1 phase 跟踪器：从 phase 文件读取（由 Python 直接写入，无缓冲延迟）
phase_tracker() {
    local log_file=$1
    echo "idle" > "$PHASE_FILE"
    # 等待 phase 文件被创建（由 Python 写入）
    while [ ! -f "$PHASE_FILE" ]; do sleep 0.1; done
    # Python 直接写入 phase 文件，无需 tail 跟踪日志
    # 此函数保持运行以兼容原有调用方式，实际状态由 Python 控制
    # 可选：也可完全移除此函数，直接依赖 Python 写入
    while true; do sleep 1; done
}

# Stage1 双模块显存监控
monitor_stage1() {
    local root_pid=$1
    local log_file=$2
    echo 0 > "$MEM_ALT"
    echo 0 > "$MEM_BLOCK"
    while kill -0 "$root_pid" 2>/dev/null; do
        local phase
        phase=$(cat "$PHASE_FILE" 2>/dev/null || echo "idle")
        case "$phase" in
            alt)   sample_mem_to "$root_pid" "$MEM_ALT" ;;
            block) sample_mem_to "$root_pid" "$MEM_BLOCK" ;;
            idle)  sample_mem_to "$root_pid" "$MEM_BLOCK" ;;
        esac
        sleep 0.1
    done
}

# -------------------- 初始化报告 --------------------
: > "$REPORT"
{
echo "====================================="
echo "    LGRQuant 量化全流程资源汇总      "
echo "    $(date '+%Y-%m-%d %H:%M:%S')"
echo "====================================="
echo ""
echo "模型: ${BASE_MODEL}"
echo "GPU:  cuda:${GPU_ID}"
echo "group_size: ${GROUP_SIZE}"
echo ""
} >> "$REPORT"

# =====================================================================
# Stage 1 — ARQ + 逐块训练
# =====================================================================
if [ "$RUN_STAGE1" -eq 1 ]; then
    echo ">>> [Stage 1] ARQ + 逐块训练"
    mkdir -p "$OUT_STAGE1"
    rm -f "$TIME_ALT" "$TIME_BLOCK" "$MEM_ALT" "$MEM_BLOCK"

    conda activate dq_xx
    export CUDA_VISIBLE_DEVICES=${GPU_ID}

    S1_LOG="${LOG_DIR}/stage1.log"
    : > "$S1_LOG"

    # 导出 phase 文件路径给 Python（确保 Python 和 shell 使用同一文件）
    export LGR_PHASE_FILE="$PHASE_FILE"
    echo "idle" > "$PHASE_FILE"

    # 启动 llama.py
    python3 -u "${SCRIPT_DIR}/llama.py" \
        --model "$BASE_MODEL" \
        --dataset c4 \
        --true-sequential \
        --act-order \
        --new-eval \
        --wbits 2 \
        --group-size "$GROUP_SIZE" \
        --nsamples 128 \
        --max-iter-num 4 \
        --iters-before-round 200 \
        --inner-iters-for-round 5 \
        --round-fn gptq \
        --blockwise-minimize-epoch 4 \
        --blockwise-minimize-lr 1.0e-5 \
        --finetune-scale-mode layerwise \
        --save \
        --save_true_only \
        --out_path "$OUT_STAGE1" >> "$S1_LOG" 2>&1 &
    PID1=$!

    wait "$PID1"
    S1_EXIT=$?

    if [ "$S1_EXIT" -ne 0 ]; then
        echo "ERROR: Stage 1 (llama.py) 执行失败，退出码=$S1_EXIT"
        echo "查看日志: $S1_LOG"
        conda deactivate
        exit 1
    fi

    # 提取时间
    grep -E '^time cost [0-9.]+, model\.' "$S1_LOG" \
        | awk '{s+=$3} END {printf "%.0f", s+0}' > "$TIME_ALT"
    grep -E '^time cost for block minimization:' "$S1_LOG" \
        | awk '{s+=$6} END {printf "%.0f", s+0}' > "$TIME_BLOCK"

    # 提取显存峰值（由 llama.py 内部统计，消除 shell 采样延迟）
    if [ -f "$OUT_STAGE1/peak_mem.txt" ]; then
        awk -F= '/alt_peak/{print $2}' "$OUT_STAGE1/peak_mem.txt" > "$MEM_ALT"
        awk -F= '/block_peak/{print $2}' "$OUT_STAGE1/peak_mem.txt" > "$MEM_BLOCK"
    fi

    conda deactivate
    echo "    Stage 1 完成"
    echo "        交替优化时间: $(cat "$TIME_ALT")s  显存: $(cat "$MEM_ALT")MB"
    echo "        Block训练时间: $(cat "$TIME_BLOCK")s  显存: $(cat "$MEM_BLOCK")MB"
fi

# =====================================================================
# Stage 2 — E2E 蒸馏
# =====================================================================
if [ "$RUN_STAGE2" -eq 1 ]; then
    echo ">>> [Stage 2] E2E 蒸馏"
    mkdir -p "$OUT_STAGE2"
    rm -f "$TIME_E2E" "$MEM_E2E"

    if [ ! -f "$OUT_STAGE1/true_quant.pth" ]; then
        echo "ERROR: 未找到 $OUT_STAGE1/true_quant.pth, 跳过 Stage 2"
        RUN_STAGE2=0
    else
        conda activate ptq1.61
        export CUDA_VISIBLE_DEVICES=${GPU_ID}

        S2_LOG="${LOG_DIR}/stage2.log"
        : > "$S2_LOG"

        python3 -u "${SCRIPT_DIR}/quant_finetune.py" \
            --model_id "$BASE_MODEL" \
            --true_quant_path "$OUT_STAGE1/true_quant.pth" \
            --out_path "$OUT_STAGE2" \
            --train_steps 200 \
            --group_size "$GROUP_SIZE" \
            --asym \
            --use_distill \
            --distill_loss kl_top \
            --dataset c4 \
            --nsamples 1000 >> "$S2_LOG" 2>&1 &
        PID2=$!

        monitor_simple "$PID2" "$MEM_E2E"
        wait "$PID2"
        S2_EXIT=$?

        if [ "$S2_EXIT" -ne 0 ]; then
            echo "ERROR: Stage 2 (quant_finetune.py) 执行失败，退出码=$S2_EXIT"
            echo "查看日志: $S2_LOG"
            conda deactivate
            exit 1
        fi

        # 提取时间
        grep -oE "'train_runtime': *[0-9.]+" "$S2_LOG" \
            | tail -n1 | grep -oE '[0-9.]+' | awk '{printf "%.0f", $1+0}' > "$TIME_E2E"

        conda deactivate
        echo "    Stage 2 完成"
        echo "        E2E蒸馏时间: $(cat "$TIME_E2E")s  显存: $(cat "$MEM_E2E")MB"
    fi
fi

# =====================================================================
# Stage 3a — 恢复性 LoRA 微调
# =====================================================================
if [ "$RUN_STAGE3" -eq 1 ]; then
    echo ">>> [Stage 3] 恢复性 LoRA + 合并"
    mkdir -p "$OUT_STAGE3"
    rm -f "$TIME_LORA" "$MEM_LORA"

    if [ ! -f "$OUT_STAGE2/quantizers.pth" ]; then
        echo "ERROR: 未找到 $OUT_STAGE2/quantizers.pth, 跳过 Stage 3"
        RUN_STAGE3=0
    else
        conda activate ptq1.61
        export CUDA_VISIBLE_DEVICES=${GPU_ID}

        S3A_LOG="${LOG_DIR}/stage3a_lora.log"
        : > "$S3A_LOG"

        python3 -u "${SCRIPT_DIR}/restorative_lora.py" \
            --model_id "$BASE_MODEL" \
            --quantizers_path "$OUT_STAGE2/quantizers.pth" \
            --quant_group_size "$GROUP_SIZE" \
            --quant_asym \
            --dataset alpaca \
            --train_steps 10000 \
            --lora_rank 64 \
            --out_path "$OUT_STAGE3" >> "$S3A_LOG" 2>&1 &
        PID3=$!

        monitor_simple "$PID3" "$MEM_LORA"
        wait "$PID3"
        S3A_EXIT=$?

        if [ "$S3A_EXIT" -ne 0 ]; then
            echo "ERROR: Stage 3a (restorative_lora.py) 执行失败，退出码=$S3A_EXIT"
            echo "查看日志: $S3A_LOG"
            conda deactivate
            exit 1
        fi

        # 提取时间
        grep -oE "'train_runtime': *[0-9.]+" "$S3A_LOG" \
            | tail -n1 | grep -oE '[0-9.]+' | awk '{printf "%.0f", $1+0}' > "$TIME_LORA"

        echo "    Stage 3a (LoRA) 完成"
        echo "        LoRA微调时间: $(cat "$TIME_LORA")s  显存: $(cat "$MEM_LORA")MB"

        # -------------------- Stage 3b — LoRA 合并 --------------------
        echo ">>> [Stage 3b] LoRA 合并"

        # 自动推导 LoRA adapter 路径
        MODEL_BASENAME=$(basename "$BASE_MODEL")
        LORA_ADAPTER="${OUT_STAGE3}/${MODEL_BASENAME}base/10000"
        if [ ! -d "$LORA_ADAPTER" ]; then
            # 尝试不带 base 后缀的变体
            LORA_ADAPTER=$(find "$OUT_STAGE3" -maxdepth 2 -type d -name "10000" | head -n1)
        fi

        if [ -z "$LORA_ADAPTER" ] || [ ! -d "$LORA_ADAPTER" ]; then
            echo "ERROR: 未找到 LoRA adapter 目录, 跳过 Stage 3b"
            RUN_STAGE3=0
            RUN_STAGE4=0
        else
            mkdir -p "$OUT_STAGE3/merged"
            S3B_LOG="${LOG_DIR}/stage3b_merge.log"

            python3 -u "${SCRIPT_DIR}/test_perplexity.py" \
                --model_path "$BASE_MODEL" \
                --ckpt "$OUT_STAGE2/quantizers.pth" \
                --lora_path "$LORA_ADAPTER" \
                --output_path "$OUT_STAGE3/merged" > "$S3B_LOG" 2>&1

            echo "    Stage 3b (合并) 完成 -> $OUT_STAGE3/merged"
        fi

        conda deactivate
    fi
fi

# =====================================================================
# Stage 4 — 第二轮量化
# =====================================================================
if [ "$RUN_STAGE4" -eq 1 ]; then
    echo ">>> [Stage 4] 第二轮量化 (second_quant)"
    mkdir -p "$OUT_STAGE4"

    if [ ! -d "$OUT_STAGE3/merged" ]; then
        echo "ERROR: 未找到 merged 模型 $OUT_STAGE3/merged, 跳过 Stage 4"
        RUN_STAGE4=0
    else
        # 4a: llama.py with --second_quant
        echo ">>> [Stage 4a] ARQ + 逐块训练 (second_quant)"
        conda activate dq_xx
        export CUDA_VISIBLE_DEVICES=${GPU_ID}

        S4A_LOG="${LOG_DIR}/stage4a.log"
        : > "$S4A_LOG"

        # 导出 phase 文件路径给 Python
        export LGR_PHASE_FILE="$PHASE_FILE"
        echo "idle" > "$PHASE_FILE"

        python3 -u "${SCRIPT_DIR}/llama.py" \
            --model "$OUT_STAGE3/merged" \
            --dataset c4 \
            --true-sequential \
            --act-order \
            --new-eval \
            --wbits 2 \
            --group-size "$GROUP_SIZE" \
            --nsamples 128 \
            --max-iter-num 4 \
            --iters-before-round 200 \
            --inner-iters-for-round 5 \
            --round-fn gptq \
            --blockwise-minimize-epoch 4 \
            --blockwise-minimize-lr 1.0e-5 \
            --finetune-scale-mode layerwise \
            --second_quant \
            --save \
            --save_true_only \
            --out_path "$OUT_STAGE4" >> "$S4A_LOG" 2>&1 &
        PID4A=$!

        wait "$PID4A"
        S4A_EXIT=$?

        if [ "$S4A_EXIT" -ne 0 ]; then
            echo "ERROR: Stage 4a (llama.py --second_quant) 执行失败，退出码=$S4A_EXIT"
            echo "查看日志: $S4A_LOG"
            conda deactivate
            exit 1
        fi

        conda deactivate
        echo "    Stage 4a 完成"

        # 4b: quant_finetune.py
        echo ">>> [Stage 4b] E2E 蒸馏 (second_quant)"
        conda activate ptq1.61
        export CUDA_VISIBLE_DEVICES=${GPU_ID}

        S4B_LOG="${LOG_DIR}/stage4b.log"
        : > "$S4B_LOG"

        python3 -u "${SCRIPT_DIR}/quant_finetune.py" \
            --model_id "$OUT_STAGE3/merged" \
            --true_quant_path "$OUT_STAGE4/true_quant.pth" \
            --out_path "${OUT_STAGE4}_e2e" \
            --train_steps 200 \
            --group_size "$GROUP_SIZE" \
            --asym \
            --use_distill \
            --distill_loss kl_top \
            --dataset c4 \
            --nsamples 1000 >> "$S4B_LOG" 2>&1 &
        PID4B=$!

        monitor_simple "$PID4B" "${MEM_DIR}/mem_stage4b.txt"
        wait "$PID4B"
        S4B_EXIT=$?

        if [ "$S4B_EXIT" -ne 0 ]; then
            echo "ERROR: Stage 4b (quant_finetune.py) 执行失败，退出码=$S4B_EXIT"
            echo "查看日志: $S4B_LOG"
            conda deactivate
            exit 1
        fi

        conda deactivate
        echo "    Stage 4b 完成 -> ${OUT_STAGE4}_e2e"
    fi
fi

# =====================================================================
# 汇总报告
# =====================================================================
{
echo ""
printf "%-30s %-16s %-16s\n" "模块" "耗时(HH:MM:SS)" "峰值显存(MB)"
printf -- "----------------------------------------------------------------\n"

if [ -f "$TIME_ALT" ] && [ -f "$MEM_ALT" ]; then
    printf "%-30s %-16s %-16s\n" "1. 交替优化(ARQ)" "$(human_time $(cat "$TIME_ALT"))" "$(cat "$MEM_ALT")"
fi
if [ -f "$TIME_BLOCK" ] && [ -f "$MEM_BLOCK" ]; then
    printf "%-30s %-16s %-16s\n" "2. Block 训练" "$(human_time $(cat "$TIME_BLOCK"))" "$(cat "$MEM_BLOCK")"
fi
if [ -f "$TIME_E2E" ] && [ -f "$MEM_E2E" ]; then
    printf "%-30s %-16s %-16s\n" "3. E2E 蒸馏" "$(human_time $(cat "$TIME_E2E"))" "$(cat "$MEM_E2E")"
fi
if [ -f "$TIME_LORA" ] && [ -f "$MEM_LORA" ]; then
    printf "%-30s %-16s %-16s\n" "4. LoRA 微调" "$(human_time $(cat "$TIME_LORA"))" "$(cat "$MEM_LORA")"
fi

echo ""
echo "输出目录:"
[ -d "$OUT_STAGE1" ] && echo "  Stage 1: $OUT_STAGE1"
[ -d "$OUT_STAGE2" ] && echo "  Stage 2: $OUT_STAGE2"
[ -d "$OUT_STAGE3" ] && echo "  Stage 3: $OUT_STAGE3"
[ -d "$OUT_STAGE4" ] && echo "  Stage 4: $OUT_STAGE4"
[ -d "${OUT_STAGE4}_e2e" ] && echo "  Stage 4b E2E: ${OUT_STAGE4}_e2e"
echo ""
echo "详细日志: ${LOG_DIR}"
} >> "$REPORT"

echo ""
echo "================ 流水线结束，汇总报告 ================"
cat "$REPORT"

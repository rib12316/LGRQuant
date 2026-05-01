#!/bin/bash
# =====================================================================
# LGRQuant 快速量化流水线（仅 Stage 1 + Stage 2）
#   支持 WBITS=2|4 切换
#   Stage 1: dq_xx  |  Stage 2: ptq1.61
# =====================================================================
set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

# -------------------- 可配置参数 --------------------
BASE_MODEL="${BASE_MODEL:-/data2/llms/Qwen2.5-3b}"
GPU_ID="${GPU_ID:-0}"
WBITS="${WBITS:-4}"
S2_TRAIN_STEPS="${S2_TRAIN_STEPS:-2000}"
OUT_ROOT="${OUT_ROOT:-/data2/xx_llms/LGRQuant_fast}"

# 根据 WBITS 设置量化参数
if [ "$WBITS" = "2" ]; then
    GS=64
    S1_SYM_FLAG=""          # llama.py 默认 asym（不传 --sym）
    QF_ASYM_FLAG="--asym"   # quant_finetune.py 用 --asym
elif [ "$WBITS" = "4" ]; then
    GS=-1                    # per-channel（group quant 不支持 sym）
    S1_SYM_FLAG="--sym"     # llama.py 显式传 --sym
    QF_ASYM_FLAG=""          # quant_finetune.py 不传 --asym = sym
else
    echo "ERROR: WBITS must be 2 or 4"
    exit 1
fi

OUT_S1="${OUT_ROOT}/w${WBITS}/stage1"
OUT_S2="${OUT_ROOT}/w${WBITS}/stage2"
mkdir -p "$OUT_S1" "$OUT_S2"

LOG_DIR="${SCRIPT_DIR}/logs_fast"
mkdir -p "$LOG_DIR"

REPORT="${SCRIPT_DIR}/fast_summary.txt"
: > "$REPORT"

# 时间/显存结果文件
TIME_S1="${LOG_DIR}/time_s1.txt"
MEM_S1="${LOG_DIR}/mem_s1.txt"
TIME_S2="${LOG_DIR}/time_s2.txt"
MEM_S2="${LOG_DIR}/mem_s2.txt"

# conda 初始化
source "$(conda info --base)/etc/profile.d/conda.sh"

# -------------------- 工具函数 --------------------
monitor_simple() {
    local root_pid=$1
    local out_file=$2
    echo 0 > "$out_file"
    while kill -0 "$root_pid" 2>/dev/null; do
        local mem
        mem=$(nvidia-smi --query-compute-apps=pid,used_memory \
              --format=csv,noheader,nounits 2>/dev/null \
              | awk -F',' -v p="$root_pid" \
                   '{gsub(/ /,""); if ($1 == p) print $2}')
        local cur
        cur=$(cat "$out_file" 2>/dev/null || echo 0)
        if [ "${mem:-0}" -gt "${cur:-0}" ]; then
            echo "$mem" > "$out_file"
        fi
        sleep 0.5
    done
}

# =====================================================================
# Stage 1 — ARQ + 逐块训练
# =====================================================================
echo ">>> [Stage 1] ARQ + 逐块训练  (wbits=${WBITS}, gs=${GS})"
rm -f "$TIME_S1" "$MEM_S1"

conda activate dq_xx
export CUDA_VISIBLE_DEVICES=${GPU_ID}

S1_LOG="${LOG_DIR}/stage1_w${WBITS}.log"
: > "$S1_LOG"

python3 -u "${SCRIPT_DIR}/llama.py" \
    --model "$BASE_MODEL" \
    --dataset c4 \
    --true-sequential \
    --act-order \
    --new-eval \
    --wbits "$WBITS" \
    --group-size "$GS" \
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
    --out_path "$OUT_S1" \
    ${S1_SYM_FLAG} >> "$S1_LOG" 2>&1 &
PID1=$!

monitor_simple "$PID1" "$MEM_S1"
wait "$PID1"
S1_EXIT=$?

if [ "$S1_EXIT" -ne 0 ]; then
    echo "ERROR: Stage 1 失败，退出码=$S1_EXIT"
    echo "日志: $S1_LOG"
    conda deactivate
    exit 1
fi

# 提取时间
grep -E '^time cost [0-9.]+, model\.' "$S1_LOG" \
    | awk '{s+=$3} END {printf "%.0f", s+0}' > "$TIME_S1"

conda deactivate
echo "    Stage 1 完成 → $OUT_S1/true_quant.pth"
echo "        时间: $(cat "$TIME_S1")s  显存: $(cat "$MEM_S1")MB"

# =====================================================================
# Stage 2 — E2E 蒸馏
# =====================================================================
echo ">>> [Stage 2] E2E 蒸馏  (train_steps=${S2_TRAIN_STEPS})"
rm -f "$TIME_S2" "$MEM_S2"

if [ ! -f "$OUT_S1/true_quant.pth" ]; then
    echo "ERROR: 未找到 $OUT_S1/true_quant.pth, 跳过 Stage 2"
    exit 1
fi

conda activate ptq1.61
export CUDA_VISIBLE_DEVICES=${GPU_ID}

S2_LOG="${LOG_DIR}/stage2_w${WBITS}.log"
: > "$S2_LOG"

python3 -u "${SCRIPT_DIR}/quant_finetune.py" \
    --model_id "$BASE_MODEL" \
    --true_quant_path "$OUT_S1/true_quant.pth" \
    --out_path "$OUT_S2" \
    --train_steps "$S2_TRAIN_STEPS" \
    --group_size "$GS" \
    --use_distill \
    --distill_loss kl_top \
    --dataset c4 \
    --nsamples 1000 \
    ${QF_ASYM_FLAG} >> "$S2_LOG" 2>&1 &
PID2=$!

monitor_simple "$PID2" "$MEM_S2"
wait "$PID2"
S2_EXIT=$?

if [ "$S2_EXIT" -ne 0 ]; then
    echo "ERROR: Stage 2 失败，退出码=$S2_EXIT"
    echo "日志: $S2_LOG"
    conda deactivate
    exit 1
fi

# 提取时间
grep -oE "'train_runtime': *[0-9.]+" "$S2_LOG" \
    | tail -n1 | grep -oE '[0-9.]+' | awk '{printf "%.0f", $1+0}' > "$TIME_S2"

conda deactivate
echo "    Stage 2 完成 → $OUT_S2/true_quant.pth"
echo "        时间: $(cat "$TIME_S2")s  显存: $(cat "$MEM_S2")MB"

# =====================================================================
# 汇总
# =====================================================================
{
echo "====================================="
echo "    LGRQuant Fast 流水线汇总"
echo "    WBITS=${WBITS}  $(date '+%Y-%m-%d %H:%M:%S')"
echo "====================================="
echo ""
echo "模型: ${BASE_MODEL}"
echo "Stage 1 ckpt: $OUT_S1/true_quant.pth"
echo "Stage 2 ckpt: $OUT_S2/true_quant.pth"
echo ""
echo "详细日志: ${LOG_DIR}"
} >> "$REPORT"

cat "$REPORT"

# LGRQuant 统一量化流水线

基于 decoupleQ + PTQ1.61 的 4 阶段 LLM 量化流水线，所有文件自包含在本目录中。

## 目录结构

```
LGRQuant/
├── pipeline.sh              # 主控脚本
├── llama.py                 # Stage 1/4: ARQ + 逐块训练
├── quant_finetune.py        # Stage 2/4: E2E 蒸馏
├── restorative_lora.py      # Stage 3a: 恢复性 LoRA 微调
├── test_perplexity.py       # Stage 3b: LoRA 合并
├── data_utils.py            # llama/quant_finetune 数据工具
├── datautils.py             # 合并版数据工具（含 get_qat_dataset）
├── pp_utils.py              # perplexity 评估工具
└── decoupleQ/               # decoupleQ 核心包
    ├── quant.py
    ├── moq_quant.py
    ├── linear_w2a16.py
    └── decoupleQ_kernels.so
```

## 运行方式

```bash
cd /data1/xx/LGRQuant
bash pipeline.sh
```

## 环境依赖

- **Stage 1 / Stage 4a** (`llama.py`): `dq_xx` conda 环境
- **Stage 2 / Stage 3 / Stage 4b** (`quant_finetune.py`, `restorative_lora.py`): `ptq1.61` conda 环境

脚本会自动切换环境，无需手动操作。

## 可调参数

通过环境变量覆盖默认值：

```bash
BASE_MODEL=/data2/xx_llms/Qwen2.5-3B \
GPU_ID=0 \
GROUP_SIZE=64 \
OUT_ROOT=/data2/xx_llms/LGRQuant_output \
bash pipeline.sh
```

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `BASE_MODEL` | `/data2/llms/Qwen2.5-3b` | 待量化基座模型 |
| `GPU_ID` | `0` | 使用的 GPU 编号 |
| `GROUP_SIZE` | `64` | 量化分组大小 |
| `OUT_ROOT` | `/data2/xx_llms/LGRQuant_output` | 输出根目录 |
| `RUN_STAGE1` | `1` | 是否运行 Stage 1 |
| `RUN_STAGE2` | `1` | 是否运行 Stage 2 |
| `RUN_STAGE3` | `1` | 是否运行 Stage 3 |
| `RUN_STAGE4` | `1` | 是否运行 Stage 4 |

## 4 阶段流程

1. **Stage 1 — ARQ + 逐块训练**
   - 环境: `dq_xx`
   - 输出: `$OUT_ROOT/stage1_arq_block/true_quant.pth`
   - 监控: 交替优化 + Block 训练 分别记录显存峰值和时间

2. **Stage 2 — E2E 蒸馏**
   - 环境: `ptq1.61`
   - 输入: Stage 1 的 `true_quant.pth`
   - 输出: `$OUT_ROOT/stage2_e2e/quantizers.pth`

3. **Stage 3 — 恢复性 LoRA + 合并**
   - 3a: LoRA 微调 (`restorative_lora.py`)
   - 3b: LoRA 合并 (`test_perplexity.py`)
   - 环境: `ptq1.61`
   - 输出: `$OUT_ROOT/stage3_lora/merged/`

4. **Stage 4 — 第二轮量化**
   - 4a: `llama.py` + `--second_quant`
   - 4b: `quant_finetune.py`
   - 输入: Stage 3b 合并后的模型
   - 输出: `$OUT_ROOT/stage4_second_quant/` 及 `${OUT_STAGE4}_e2e/`

## 监控与汇总

运行结束后自动生成 `summary_report.txt`，包含：

- 4 个核心模块的耗时（HH:MM:SS）
- 4 个核心模块的峰值显存（MB）

详细日志保存在 `logs/` 目录：
- `stage1.log` — llama.py 完整输出
- `stage2.log` — quant_finetune.py 完整输出
- `stage3a_lora.log` — restorative_lora.py 完整输出
- `stage3b_merge.log` — test_perplexity.py 完整输出
- `stage4a.log` / `stage4b.log` — Stage 4 日志

# Findings — 4-bit 推理内核与评估扩展

## 项目结构（已读）
- `pipeline.sh`：4 阶段流水线，Stage 1 用 `llama.py`（dq_xx），Stage 2 用 `quant_finetune.py`（ptq1.61）。本任务只复用 Stage 1+2。
- `llama.py`：支持 `--wbits {2,3,4,8,16}`，已有 4-bit 量化路径（量化算法层面）。当前 pipeline.sh 写死 `--wbits 2`。
- `quant_finetune.py`：E2E 蒸馏，输出 `quantizers.pth`。
- `inference_test.py`：当前推理评估脚本，已具备：generation sample / PPL（wikitext2,c4）/ lm-eval zero-shot / speed benchmark（含 prefill/legacy/peak_mem）/ FP baseline 对比。**目前只挂 W2A16 内核**（`LinearW2A16`，调用 `dQ_asymm_qw2_gemm`）。
- `decoupleQ/linear_w2a16.py`：`LinearW2A16` 装配权重 int8 + scale/zp(fp16) + bias，预处理通过 `dQ_preprocess_weights_int2_for_weight_only`。`decoupleQ_kernels.so` 是预编译 C++ 扩展。
- `run_inference_test.sh`：当前默认跑 wikitext2 PPL + 4 个 zero-shot + benchmark + fp16_main，模型路径 `/data2/llms/Qwen2.5-3b`。

## 硬件 / 环境 (`dq_xx`)
- GPU：L40S × 8，SM 8.9，46 GB
- Python 3.9.23
- torch 2.1.0+cu121
- transformers 4.37.0
- lm_eval 0.4.4
- accelerate 1.10.1, peft 0.9.0, datasets 3.6.0
- **未安装** marlin / auto-gptq / autoawq / bitsandbytes / gptqmodel / vllm / exllama / hqq

## 4-bit 内核候选（待与用户确认）

### A. 独立 Marlin（IST-DASLab/marlin）
- 仓库：`https://github.com/IST-DASLab/marlin`
- 安装：`pip install marlin`（无官方 wheel；通常源码编译）
- 限制：原版 **对称量化**，group_size 必须是 128 或 -1，权重 fp16，sm_80+。L40S(sm_89) ✅
- 体量小，依赖轻；但 decoupleQ 默认 **asymmetric**，需要 sym 重训或转 sym。

### B. vLLM Marlin / GPTQ-Marlin（核心算子）
- 通过安装 `vllm` 或 `gptqmodel` / `auto-gptq` 暴露的 GPTQ-Marlin kernel
- 支持 sym + asym，多 group_size（-1/32/64/128）
- 缺点：vllm 是重依赖，可能与现有 torch 2.1 不兼容（vllm 一般要求 torch 2.3+）。`gptqmodel` / `auto_gptq` 体量更轻。

### C. AutoGPTQ + Marlin format
- `pip install auto-gptq`（有 prebuilt wheel for cu121）
- 内置 marlin kernel 适配；支持加载 GPTQ 权重打包成 marlin。
- 适配工作量：写 quantizers.pth → AutoGPTQ 格式（packed int4 + scale/zp）。

### D. exllamav2 / HQQ
- 主要面向 user-friendly 推理框架，与本工作链对接成本较高。

### 倾向
首选 **C（auto-gptq with Marlin format）** 或 **A（独立 marlin）**：
- 若 stage1+stage2 走 sym + group=128，A 最直接；
- 若想保留 asym + group=64，需走 C（GPTQ-Marlin）。
- 待用户决策对称性 / group_size 是否可调整。

## Marlin 兼容性关键点
| 维度 | 原版 Marlin | GPTQ-Marlin |
|------|-------------|-------------|
| 对称性 | sym only | sym + asym |
| group_size | 128 / -1 | -1 / 32 / 64 / 128 |
| dtype | fp16 | fp16 (+部分 bf16) |
| min sm | 80 | 80 |

## 评估目标量化口径（待用户确认）
- 显存对比基线：fp16/bf16 主干（`inference_test.py` 内已有 FP baseline + `peak_mem_gb`）。
- 速度对比：`benchmark_speed`（per-token + e2e）+ optional `benchmark_prefill`。
- PPL 仅作为质量校验（不作为达标条件）。

## ⚠️ 关键发现：Stage 2 的 `quantizers.pth` vs Stage 1 的 `true_quant.pth`

通过通读 `llama.py:save_quant_model` 与 `quant_finetune.py:save_quantizers / save_quant_model`：

| 文件 | 包含内容 | 来源 |
|------|----------|------|
| **`true_quant.pth`** (Stage 1 产出) | 全部 `state_dict`：`embed_tokens / *_layernorm / norm / lm_head / bias` (FP) + 每个量化 Linear 的 `weight`(int8) + `weight_qscale`(fp32) + `weight_qzero`(fp32) | `llama.py` 在 `--save_true_only` 路径下从 `model.state_dict()` 拷贝 FP 部分 + 用 `quantizers[...]` 注入 int8/scale/zp |
| **`quantizers.pth`** (Stage 2 产出) | **仅** `dict[layer_key → {"weights": int8, "scales": [scale, zp]}]`，**不含** embed/norm/lm_head/bias 等 FP 主干参数 | `quant_finetune.py:line 276 / 386` 直接 `torch.save(quantizers, "quantizers.pth")` |

`inference_test.py` 已经有两条加载路径：
- `--true_quant_path`：直接加载 true_quant 的完整 state_dict ✅ 一站式
- `--quantizers_path`：先 `convert_quantizers_to_state_dict` 再 `replace_linear_with_w2` ❌ **embed/norm/lm_head 仍来自 HF 原始权重，不会反映 Stage 2 蒸馏中可能更新的 LayerNorm/bias 等**

### Stage 2 实际训练了哪些 FP 参数？
`quant_finetune.py:get_finetune_ln_bias_state_dict` 表明 Stage 2 训练时确实会更新 LayerNorm / bias 等"少量 FP 参数"。但当前保存逻辑**没有把它们写回 quantizers.pth**。`save_quant_model` 函数虽然在 quant_finetune.py 里定义了（line 446 可生成 true_quant 格式），但 quant_sequential 后只调用了 `save_quantizers`。

### 适配方案（必须做）
让 Stage 2 也产出一份 `true_quant.pth`，结构与 Stage 1 完全一致：
1. 在 `quant_finetune.py` 训练结束后，调用 `save_quant_model` 或自写一个等价 helper：
   - 读取 `model.state_dict()`，把 embed/norm/lm_head/bias 等 FP 参数原样保留（这一步会把训练中更新的 LayerNorm/bias 写入）；
   - 把每个量化层的 weight 替换为 `quantizers[k]["weights"]`（int8）；
   - 注入 `weight_qscale` / `weight_qzero`；
   - `torch.save(true_quant, out_path/true_quant.pth)`。
2. 这样 `inference_test.py --true_quant_path stage2/true_quant.pth` 就能直接加载 Stage 2 产物，**不再缺失训练后的 LayerNorm/bias**。
3. 验证一致性：写一个 sanity-check 脚本，同时加载 stage1.true_quant 和 stage2.true_quant 对比 wikitext2 PPL，期望 stage2 ≤ stage1。

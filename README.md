# LGRQuant

LLM weight-only quantization toolkit supporting **W2A16** (2-bit) and **W4A16** (4-bit) quantization with high-performance CUDA inference kernels.

Built on [DecoupleQ](https://github.com/ByteDance-Seed/decoupleQ) (W2) and [Marlin](https://github.com/IST-DASLab/marlin) (W4).

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

## Features

- **W2A16 quantization** — 2-bit asymmetric, group_size=64, via DecoupleQ custom CUDA kernel
- **W4A16 quantization** — 4-bit symmetric, per-channel, via Marlin FP16xINT4 kernel
- **Full 4-stage pipeline** (W2): ARQ block-wise training → E2E distillation → restorative LoRA → second-round quantization
- **Fast 2-stage pipeline** (W4): ARQ block-wise training → E2E distillation
- **Unified inference script** with text generation, perplexity evaluation, zero-shot benchmarks (lm-eval), and speed profiling

## Requirements

| Component | Requirement |
|-----------|-------------|
| GPU | NVIDIA with compute capability >= 8.0 (Ampere / Ada / Hopper) |
| CUDA | >= 11.8 |
| cmake | >= 3.21 (for building the W2 kernel) |
| conda | Miniconda or Anaconda |
| Disk | ~20 GB for a 3B model + quantization outputs |

Tested on NVIDIA L40S (48 GB) with CUDA 12.1.

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/<your-org>/LGRQuant.git
cd LGRQuant
```

### 2. Create conda environments

The project uses two conda environments with different PyTorch versions.

#### Environment 1: `dq_xx` (Stage 1 quantization + all inference)

```bash
conda create -n dq_xx python=3.9 -y
conda activate dq_xx

pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.37.0 \
            datasets==3.6.0 \
            accelerate==1.10.1 \
            scipy==1.13.1 \
            numpy==1.26.3 \
            safetensors==0.6.2 \
            sentencepiece==0.2.1 \
            lm-eval==0.4.4 \
            peft==0.9.0
```

#### Environment 2: `ptq1.61` (Stage 2 E2E distillation + LoRA fine-tuning)

```bash
conda create -n ptq1.61 python=3.10 -y
conda activate ptq1.61

pip install torch==2.4.0 torchvision==0.19.0 torchaudio==2.4.0 --index-url https://download.pytorch.org/whl/cu121
pip install transformers==4.40.0 \
            datasets==3.0.1 \
            accelerate==1.10.1 \
            scipy==1.15.3 \
            numpy==2.2.6 \
            safetensors==0.6.2 \
            sentencepiece==0.2.1 \
            lm-eval==0.4.4 \
            peft==0.11.0
```

### 3. Build the W2 CUDA kernel (decoupleQ_kernels)

The W2 inference kernel must be compiled from the [DecoupleQ](https://github.com/ByteDance-Seed/decoupleQ) repository.

```bash
# Clone DecoupleQ (outside LGRQuant)
git clone https://github.com/ByteDance-Seed/decoupleQ.git
cd decoupleQ

# Pull submodules (cutlass + TensorRT-LLM dependencies)
git submodule update --init
```

Edit `build.sh` to match your system paths:

```bash
# In build.sh, update these variables:
export TORCH_CUDA_ARCH_LIST="8.0+PTX"   # adjust for your GPU
cmake -DCMAKE_PREFIX_PATH=<path-to-torch> \
    -DDECOUPLEQ_TORCH_HOME=<path-to-torch> \
    -DCMAKE_BUILD_TYPE=Release \
    -DDECOUPLEQ_CUDA_HOME=/usr/local/cuda \
    -DDECOUPLEQ_CUDNN_HOME=/usr/local/cuda ..
```

To find your torch path:

```bash
conda activate dq_xx
python -c "import torch; print(torch.utils.cmake_prefix_path)"
```

Build and copy the kernel:

```bash
bash build.sh
cp decoupleQ/decoupleQ_kernels.so <path-to-LGRQuant>/decoupleQ/
```

### 4. Install the Marlin W4 kernel

Marlin is included in the `marlin_ist/` directory. Install it into the `dq_xx` environment:

```bash
conda activate dq_xx
cd <path-to-LGRQuant>/marlin_ist
pip install .
cd ..
```

Verify the installation:

```bash
python -c "import marlin; print('Marlin OK')"
```

> **Note:** Marlin requires compute capability >= 8.0 and CUDA >= 11.8. The `pip install .` step compiles CUDA extensions, so `nvcc` must be available and match your PyTorch CUDA version.

## Quick Start

### Download a base model

```bash
# Example: Qwen2.5-3B
# Download from HuggingFace to a local directory, e.g. /data/models/Qwen2.5-3B
```

### W2 Full Pipeline (4-stage)

The full pipeline runs ARQ block-wise training, E2E distillation, restorative LoRA, and a second round of quantization. The script automatically switches between conda environments.

```bash
BASE_MODEL=/data/models/Qwen2.5-3B \
GPU_ID=0 \
bash pipeline.sh
```

| Variable | Default | Description |
|----------|---------|-------------|
| `BASE_MODEL` | `/data2/llms/Qwen2.5-3b` | Path to the HuggingFace model |
| `GPU_ID` | `0` | GPU device ID |
| `GROUP_SIZE` | `64` | Quantization group size |
| `OUT_ROOT` | `/data2/xx_llms/LGRQuant_output` | Output root directory |
| `RUN_STAGE1` | `1` | Run Stage 1 (ARQ block-wise) |
| `RUN_STAGE2` | `1` | Run Stage 2 (E2E distillation) |
| `RUN_STAGE3` | `1` | Run Stage 3 (LoRA + merge) |
| `RUN_STAGE4` | `1` | Run Stage 4 (second-round quantization) |

### W4 Fast Pipeline (2-stage)

The fast pipeline runs only ARQ block-wise training and E2E distillation. Suitable for 4-bit quantization where LoRA restoration is not needed.

```bash
BASE_MODEL=/data/models/Qwen2.5-3B \
GPU_ID=0 \
WBITS=4 \
bash pipeline_fast.sh
```

| Variable | Default | Description |
|----------|---------|-------------|
| `BASE_MODEL` | `/data2/llms/Qwen2.5-3b` | Path to the HuggingFace model |
| `GPU_ID` | `0` | GPU device ID |
| `WBITS` | `2` | Bit width: `2` or `4` |
| `GROUP_SIZE` | `64` (W2) / `-1` (W4) | Group size (`-1` = per-channel) |
| `OUT_ROOT` | `/data2/xx_llms/LGRQuant_fast` | Output root directory |

## Inference & Evaluation

A unified script handles both W2 and W4 inference, including text generation, perplexity, zero-shot evaluation, and speed benchmarking.

```bash
# W2 inference
bash run_inference_test.sh

# W4 inference (Marlin)
KERNEL=w4 bash run_inference_test.sh
```

| Variable | Default | Description |
|----------|---------|-------------|
| `KERNEL` | `w2` | Kernel type: `w2` or `w4` |
| `MODEL_PATH` | `/data2/llms/Qwen2.5-3b` | Path to the base HuggingFace model |
| `QUANT_PT` | *(auto-set by KERNEL)* | Path to `true_quant.pth` checkpoint |
| `GROUP_SIZE` | `64` (W2) / `-1` (W4) | Group size |
| `CUDA_VISIBLE_DEVICES` | `0` | GPU device |

The script runs:
1. **Text generation** — sample output to verify the model is not producing garbage
2. **Perplexity** — WikiText-2 PPL evaluation
3. **Zero-shot tasks** — piqa, hellaswag, winogrande, boolq via lm-eval
4. **Speed benchmark** — token generation throughput and memory usage vs FP16 baseline

### W4 Acceptance Targets

For W4 quantization, use the validation script to check memory and speed targets:

```bash
bash tools/check_w4_targets.sh <path-to-inference-log>
```

Targets:
- Memory ratio (quantized / FP16) <= 0.50
- Token generation speedup >= 1.10x

## Project Structure

```
LGRQuant/
├── pipeline.sh                 # W2 full 4-stage pipeline
├── pipeline_fast.sh            # W2/W4 fast 2-stage pipeline
├── run_inference_test.sh       # Unified inference & evaluation script
│
├── llama.py                    # Stage 1: ARQ block-wise quantization
├── quant_finetune.py           # Stage 2: E2E knowledge distillation
├── restorative_lora.py         # Stage 3a: Restorative LoRA fine-tuning
├── test_perplexity.py          # Stage 3b: LoRA merge + perplexity test
├── inference_test.py           # Inference: generation, PPL, lm-eval, benchmark
│
├── data_utils.py               # Data loading utilities
├── datautils.py                # Extended data utilities (get_loaders)
├── pp_utils.py                 # Perplexity evaluation utilities
│
├── decoupleQ/                  # Core quantization package
│   ├── quant.py                # DecoupleQ algorithm (ARQ, block training)
│   ├── moq_quant.py            # Quantizer implementation
│   ├── linear_w2a16.py         # W2A16 inference layer (DecoupleQ kernel)
│   ├── linear_w4a16.py         # W4A16 inference layer (Marlin kernel)
│   └── decoupleQ_kernels.so    # Compiled W2 CUDA kernel (user-built)
│
├── marlin_ist/                 # Marlin FP16xINT4 kernel (included)
│   ├── marlin/                 # Kernel source
│   ├── setup.py                # pip install .
│   └── README.md
│
└── tools/                      # Testing & validation
    ├── test_marlin_smoke.py    # Marlin installation smoke test
    ├── test_linear_w4a16.py    # W4A16 layer unit tests
    └── check_w4_targets.sh     # W4 acceptance criteria checker
```

## Pipeline Details

### W2 Full Pipeline (4 stages)

| Stage | Script | Conda Env | Description | Output |
|-------|--------|-----------|-------------|--------|
| 1 | `llama.py` | `dq_xx` | ARQ alternating optimization + block-wise training | `true_quant.pth` |
| 2 | `quant_finetune.py` | `ptq1.61` | End-to-end knowledge distillation with teacher model | `true_quant.pth` (refined) |
| 3a | `restorative_lora.py` | `ptq1.61` | LoRA fine-tuning to restore accuracy | LoRA adapters |
| 3b | `test_perplexity.py` | `ptq1.61` | Merge LoRA weights into base model | Merged model |
| 4 | `llama.py` + `quant_finetune.py` | `dq_xx` → `ptq1.61` | Second-round quantization on merged model | Final `true_quant.pth` |

### W4 Fast Pipeline (2 stages)

| Stage | Script | Conda Env | Description | Output |
|-------|--------|-----------|-------------|--------|
| 1 | `llama.py` | `dq_xx` | ARQ block-wise training (4-bit symmetric, per-channel) | `true_quant.pth` |
| 2 | `quant_finetune.py` | `ptq1.61` | E2E distillation (refines scales, keeps int weights) | `true_quant.pth` (refined) |

The W4 path uses symmetric quantization (no zero point) and per-channel scales (`group_size=-1`), which maps directly to Marlin's optimized FP16xINT4 GEMM kernel for inference.

## Acknowledgements

- [DecoupleQ](https://github.com/ByteDance-Seed/decoupleQ) (ByteDance) — W2 quantization algorithm and CUDA kernel
- [Marlin](https://github.com/IST-DASLab/marlin) (IST Austria) — W4 FP16xINT4 inference kernel
- [GPTQ](https://github.com/IST-DASLab/gptq) — foundational quantization framework

## Citation

If you use this work, please cite:

```bibtex
@article{guo2024decoupleq,
  title={decoupleQ: Towards 2-bit Post-Training Uniform Quantization via decoupling Parameters into Integer and Floating Points},
  author={Guo, Yi and Kong, Fanliu and Li, Xiaoyang and Li, Hui and Chen, Wei and Tian, Xiaogang and Cai, Jinping and Zhang, Yang and Liu, Shouda},
  journal={arXiv preprint arXiv:2404.12759},
  year={2024}
}

@article{frantar2024marlin,
  title={MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models},
  author={Frantar, Elias and Castro, Roberto L and Chen, Jiale and Hoefler, Torsten and Alistarh, Dan},
  journal={arXiv preprint arXiv:2408.11743},
  year={2024}
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).

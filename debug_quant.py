#!/usr/bin/env python3
"""
真量化问题调试脚本 - 验证 scale/bias/kernel 的正确性
"""
import torch
import torch.nn as nn
import sys
import os

sys.path.insert(0, '/data1/xx/LGRQuant')
sys.path.insert(0, '/data1/xx/decoupleQ')

from decoupleQ.linear_w2a16 import LinearW2A16

def check_checkpoint_structure():
    """检查 true_quant.pth 的结构"""
    print("="*60)
    print("1. 检查 checkpoint 结构")
    print("="*60)

    ckpt = torch.load('/data2/xx_llms/LGRQuant_output/stage1_arq_block/true_quant.pth', map_location='cpu')

    # 找一个 q_proj 检查
    key = 'model.layers.0.self_attn.q_proj'
    weight = ckpt[f'{key}.weight']
    scale = ckpt[f'{key}.weight_qscale']
    zero = ckpt[f'{key}.weight_qzero']
    bias = ckpt[f'{key}.bias']

    print(f"\n{key}:")
    print(f"  weight: dtype={weight.dtype}, shape={weight.shape}")
    print(f"  scale:  dtype={scale.dtype}, shape={scale.shape}")
    print(f"  zero:   dtype={zero.dtype}, shape={zero.shape}")
    print(f"  bias:   dtype={bias.dtype}, shape={bias.shape}")

    # 检查值范围
    print(f"\n  weight range: [{weight.min()}, {weight.max()}]")
    print(f"  scale range:  [{scale.min()}, {scale.max()}]")
    print(f"  zero range:   [{zero.min()}, {zero.max()}]")

    return ckpt

def test_linear_w2a16_manual():
    """手动测试 LinearW2A16 的计算"""
    print("\n" + "="*60)
    print("2. 手动测试 LinearW2A16 计算")
    print("="*60)

    # 加载 checkpoint
    ckpt = torch.load('/data2/xx_llms/LGRQuant_output/stage1_arq_block/true_quant.pth', map_location='cpu')

    # 获取第一层 q_proj 的参数
    key = 'model.layers.0.self_attn.q_proj'
    weight_int = ckpt[f'{key}.weight']  # int8 存储的 int2 权重
    scale = ckpt[f'{key}.weight_qscale']  # float32
    zero = ckpt[f'{key}.weight_qzero']    # float32
    bias = ckpt[f'{key}.bias']             # bfloat16

    print(f"\n原始参数:")
    print(f"  weight_int: {weight_int.dtype} {weight_int.shape}")
    print(f"  scale: {scale.dtype} {scale.shape}")  # [2048, 32]
    print(f"  zero: {zero.dtype} {zero.shape}")      # [2048, 32]
    print(f"  bias: {bias.dtype} {bias.shape}")        # [2048]

    # 创建 LinearW2A16 模块
    in_features = weight_int.shape[1]  # 2048
    out_features = weight_int.shape[0]  # 2048
    group_size = 64

    print(f"\n创建 LinearW2A16:")
    print(f"  in_features={in_features}, out_features={out_features}, group_size={group_size}")

    linear = LinearW2A16(in_features, out_features, bias=True, group_size=group_size)

    # 设置参数 - 注意原始 decoupleQ 的处理方式
    # scale: [2048, 32] -> transpose -> [32, 2048]
    linear.scale = scale.cuda().half().t().contiguous()
    linear.zp = zero.cuda().half().t().contiguous()
    linear.weight = weight_int.t().contiguous()
    linear.bias = bias.cuda().half()

    print(f"\n设置后的参数:")
    print(f"  linear.scale: {linear.scale.shape} {linear.scale.dtype}")  # 应该是 [32, 2048]
    print(f"  linear.zp: {linear.zp.shape} {linear.zp.dtype}")
    print(f"  linear.weight: {linear.weight.shape} {linear.weight.dtype}")
    print(f"  linear.bias: {linear.bias.shape} {linear.bias.dtype}")

    # 创建测试输入
    batch_size = 2
    seq_len = 10
    x = torch.randn(batch_size, seq_len, in_features, dtype=torch.float16, device='cuda')

    print(f"\n测试输入: {x.shape} {x.dtype}")

    # 前向传播
    try:
        output = linear(x)
        print(f"输出: {output.shape} {output.dtype}")
        print(f"输出范围: [{output.min():.4f}, {output.max():.4f}]")
        print(f"输出均值: {output.mean():.4f}")

        # 检查是否有 nan/inf
        if torch.isnan(output).any():
            print("警告: 输出包含 NaN!")
        if torch.isinf(output).any():
            print("警告: 输出包含 Inf!")

    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    check_checkpoint_structure()
    test_linear_w2a16_manual()

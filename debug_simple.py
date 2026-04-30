"""
简化测试：验证 scale 是否需要转置
"""
import torch
import sys
sys.path.insert(0, '/data1/xx/LGRQuant')

from decoupleQ.linear_w2a16 import LinearW2A16

def test_with_transpose():
    """使用转置的 scale (当前实现)"""
    print("="*60)
    print("测试 1: 使用转置的 scale (scale.t())")
    print("="*60)
    
    # 创建模块
    in_features = 2048
    out_features = 2048
    group_size = 64
    n_groups = in_features // group_size  # 32
    
    linear = LinearW2A16(in_features, out_features, bias=True, group_size=group_size)
    
    # 创建随机参数
    weight_int = torch.randint(-2, 2, (out_features, in_features), dtype=torch.int8)
    scale = torch.randn(out_features, n_groups, dtype=torch.float32)
    zp = torch.randn(out_features, n_groups, dtype=torch.float32)
    bias = torch.randn(out_features, dtype=torch.bfloat16)
    
    # 使用转置 (当前实现)
    linear.weight = weight_int.t().contiguous()
    linear.scale = scale.cuda().half().t().contiguous()
    linear.zp = zp.cuda().half().t().contiguous()
    linear.bias = bias.cuda().half()
    
    # 测试前向传播
    x = torch.randn(2, 10, in_features, dtype=torch.float16, device='cuda')
    
    try:
        output = linear(x)
        print(f"✓ 输出形状: {output.shape}")
        print(f"✓ 输出范围: [{output.min():.4f}, {output.max():.4f}]")
        print(f"✓ 输出均值: {output.mean():.4f}")
        
        if torch.isnan(output).any():
            print("✗ 包含 NaN!")
        if torch.isinf(output).any():
            print("✗ 包含 Inf!")
            
    except Exception as e:
        print(f"✗ 错误: {e}")
        import traceback
        traceback.print_exc()

def test_without_transpose():
    """不使用转置的 scale"""
    print("\n" + "="*60)
    print("测试 2: 不使用转置的 scale (原始布局)")
    print("="*60)
    
    in_features = 2048
    out_features = 2048
    group_size = 64
    n_groups = in_features // group_size
    
    linear = LinearW2A16(in_features, out_features, bias=True, group_size=group_size)
    
    weight_int = torch.randint(-2, 2, (out_features, in_features), dtype=torch.int8)
    scale = torch.randn(out_features, n_groups, dtype=torch.float32)
    zp = torch.randn(out_features, n_groups, dtype=torch.float32)
    bias = torch.randn(out_features, dtype=torch.bfloat16)
    
    # 不使用转置
    linear.weight = weight_int.t().contiguous()
    linear.scale = scale.cuda().half().contiguous()  # 不转置
    linear.zp = zp.cuda().half().contiguous()        # 不转置
    linear.bias = bias.cuda().half()
    
    x = torch.randn(2, 10, in_features, dtype=torch.float16, device='cuda')
    
    try:
        output = linear(x)
        print(f"✓ 输出形状: {output.shape}")
        print(f"✓ 输出范围: [{output.min():.4f}, {output.max():.4f}]")
        print(f"✓ 输出均值: {output.mean():.4f}")
        
        if torch.isnan(output).any():
            print("✗ 包含 NaN!")
        if torch.isinf(output).any():
            print("✗ 包含 Inf!")
            
    except Exception as e:
        print(f"✗ 错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_with_transpose()
    test_without_transpose()

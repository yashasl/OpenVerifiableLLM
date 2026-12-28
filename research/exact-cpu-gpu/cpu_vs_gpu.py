"""Do the CPU and the GPU get exactly the same answer?

Test 1 multiplies two matrices of decimal numbers (float32, like training uses).
Test 2 multiplies two matrices of whole numbers. The GPU has no fast integer matrix
multiply here, so it uses float64, which is exact for whole numbers below 2**53. Our
values stay far below that, so every partial sum is exact and the order can't matter.

Run: .venv/bin/python cpu_vs_gpu.py
"""
import time

import torch

N = 1024
torch.manual_seed(0)


def timed(fn):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out, (time.perf_counter() - start) * 1000


print(f"PyTorch {torch.__version__}, GPU: {torch.cuda.get_device_name()}")
print(f"Matrices: {N} x {N}\n")

# Test 1: decimal numbers
a = torch.randn(N, N)
b = torch.randn(N, N)
cpu, cpu_ms = timed(lambda: a @ b)
gpu, gpu_ms = timed(lambda: (a.cuda() @ b.cuda()).cpu())
diff = (cpu - gpu).abs()
print("Test 1, decimal numbers (float32)")
print(f"  exactly equal:     {torch.equal(cpu, gpu)}")
print(f"  values different:  {(diff > 0).sum().item():,} of {N * N:,}")
print(f"  biggest difference: {diff.max().item():.2e}")
print(f"  time: CPU {cpu_ms:.1f} ms, GPU {gpu_ms:.1f} ms\n")

# Test 2: whole numbers
ai = torch.randint(-127, 128, (N, N), dtype=torch.int64)
bi = torch.randint(-127, 128, (N, N), dtype=torch.int64)
cpu_i, cpu_i_ms = timed(lambda: ai @ bi)
gpu_i, gpu_i_ms = timed(lambda: (ai.cuda().double() @ bi.cuda().double()).cpu().long())
print("Test 2, whole numbers")
print(f"  exactly equal:     {torch.equal(cpu_i, gpu_i)}")
print(f"  time: CPU {cpu_i_ms:.1f} ms, GPU {gpu_i_ms:.1f} ms")

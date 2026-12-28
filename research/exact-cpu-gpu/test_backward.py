"""Check that LayerNorm and GELU gradients are the same bits on the CPU and on the GPU.

Each operation gets identical inputs and an identical incoming gradient on both devices,
at the sizes the OpenVerifiableLLM model uses (batch 2 x 512 tokens, width 384, MLP width
1536). For each one it compares:

- PyTorch's own version: CPU gradients vs GPU gradients
- the exact version from exact_ops.py: CPU vs GPU, and against a float64 reference, to
  check that the exact gradients are also correct, not just equal

Run: .venv/bin/python test_backward.py
"""
import torch
import torch.nn.functional as F

import exact_ops
from exact_ops import _ExactGELUFn, _ExactLayerNormFn

B, T, C, HIDDEN = 2, 512, 384, 1536
gen = torch.Generator().manual_seed(0)


def randn(*shape, scale=1.0, dtype=torch.float32):
    return (torch.randn(*shape, generator=gen) * scale).to(dtype)


def grads(fn, inputs, g, device):
    """Run fn on copies of inputs on device, backpropagate g, return (output, input grads)."""
    xs = [t.detach().clone().to(device).requires_grad_(True) for t in inputs]
    out = fn(*xs)
    out.backward(g.to(device))
    return [out.detach().cpu()] + [t.grad.cpu() for t in xs]


def report(label, cpu, gpu):
    names = ["output"] + [f"grad {i}" for i in range(len(cpu) - 1)]
    parts = []
    for name, a, b in zip(names, cpu, gpu):
        eq = torch.equal(a, b)
        pct = ((a != b).float().mean().item() * 100) if not eq else 0.0
        parts.append(f"{name}: {'equal' if eq else f'{pct:.1f}% differ'}")
    print(f"  {label:28} " + ", ".join(parts))
    return all(torch.equal(a, b) for a, b in zip(cpu, gpu))


def rel_error(got, ref):
    return ((got.double() - ref).abs().max() / ref.abs().max()).item()


def check_layernorm():
    print("LayerNorm (float32 input, as in the model's residual stream)")
    x, w, b, g = randn(B, T, C), 1 + randn(C, scale=0.1), randn(C, scale=0.1), randn(B, T, C, scale=1e-3)
    eps = 1e-5

    def torch_ln(x, w, b):
        return F.layer_norm(x, (C,), w, b, eps)

    def exact_ln(x, w, b):
        return _ExactLayerNormFn.apply(x, w, b, eps)

    report("PyTorch, CPU vs GPU", grads(torch_ln, [x, w, b], g, "cpu"), grads(torch_ln, [x, w, b], g, "cuda"))
    cpu = grads(exact_ln, [x, w, b], g, "cpu")
    ok = report("exact, CPU vs GPU", cpu, grads(exact_ln, [x, w, b], g, "cuda"))
    ref = grads(torch_ln, [x.double(), w.double(), b.double()], g.double(), "cpu")
    errs = [rel_error(a, r) for a, r in zip(cpu[1:], ref[1:])]
    print(f"  exact vs float64 reference: largest relative error {max(errs):.1e} (float32 precision is 6e-08)")
    return ok


def check_gelu():
    print("GELU (bfloat16 input and gradient, as under bfloat16 autocast)")
    x, g = randn(B, T, HIDDEN, scale=2, dtype=torch.bfloat16), randn(B, T, HIDDEN, scale=1e-3, dtype=torch.bfloat16)
    report("PyTorch, CPU vs GPU", grads(F.gelu, [x], g, "cpu"), grads(F.gelu, [x], g, "cuda"))
    cpu = grads(_ExactGELUFn.apply, [x], g, "cpu")
    ok = report("exact, CPU vs GPU", cpu, grads(_ExactGELUFn.apply, [x], g, "cuda"))
    ref = grads(F.gelu, [x.double()], g.double(), "cpu")
    print(f"  exact vs float64 reference: largest relative error {rel_error(cpu[1], ref[1]):.1e} "
          f"(bfloat16 precision is 4e-03)")
    return ok


if __name__ == "__main__":
    print(f"PyTorch {torch.__version__}; GPU {torch.cuda.get_device_name()}\n")
    results = [check_layernorm()]
    print()
    results.append(check_gelu())
    print(f"\nRounding checks: {exact_ops.STATS['checked']:,} values, {exact_ops.STATS['uncertain']:,} not proven")
    print("All exact gradients equal on CPU and GPU:", all(results))

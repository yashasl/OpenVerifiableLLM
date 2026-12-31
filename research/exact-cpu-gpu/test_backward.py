"""Check each operation's gradients (and AdamW's update) for equal bytes on the CPU and the GPU.

Each operation gets identical inputs and an identical incoming gradient on both devices, at the
sizes the OpenVerifiableLLM model uses (batch 2 x 512 tokens, width 384, MLP width 1536, 6
heads of 64, vocabulary 32000), in the dtypes training uses under bfloat16 autocast. For each
one it compares:

- PyTorch's own version: CPU vs GPU
- the exact version from exact_ops.py: CPU vs GPU ("equal" means equal bytes, torch.equal), and
  against a float64 reference, to check the exact result is also correct

Run: python test_backward.py [operation ...]   (no names: all of them)
"""
import sys

import torch
import torch.nn.functional as F

import exact_ops
from exact_ops import (ExactAdamW, _ExactCrossEntropyFn, _ExactEmbeddingFn, _ExactGELUFn,
                       _ExactLayerNormFn, _ExactLinearFn, _ExactMatmulFn, _ExactSoftmaxFn)

B, T, C, HIDDEN, HEADS, VOCAB = 2, 512, 384, 1536, 6, 32000
BF16 = torch.bfloat16
gen = torch.Generator().manual_seed(0)


def randn(*shape, scale=1.0, dtype=torch.float32):
    return (torch.randn(*shape, generator=gen) * scale).to(dtype)


def grads(fn, inputs, g, device, extra=()):
    """Run fn(*inputs, *extra) on device, backpropagate g; return [output, grad of each input]."""
    xs = [t.detach().clone().to(device).requires_grad_(True) for t in inputs]
    out = fn(*xs, *[e.to(device) for e in extra])
    out.backward(g.to(device))
    return [out.detach().cpu()] + [t.grad.cpu() for t in xs]


def report(label, cpu, gpu, names):
    parts = []
    for name, a, b in zip(names, cpu, gpu):
        eq = torch.equal(a, b)
        parts.append(f"{name} {'equal' if eq else f'{(a != b).float().mean().item() * 100:.2f}% differ'}")
    print(f"  {label:22} " + ", ".join(parts))
    return all(torch.equal(a, b) for a, b in zip(cpu, gpu))


def rel_error(got, ref):
    return ((got.double() - ref.double()).abs().max() / ref.double().abs().max()).item()


def check(title, torch_fn, exact_fn, inputs, g, names, precision, extra=(), ref_inputs=None):
    """Compare PyTorch and exact versions; ref_inputs are the inputs the float64 reference uses
    (default: inputs, in float64)."""
    print(title)
    before = exact_ops.STATS["uncertain"]
    report("PyTorch, CPU vs GPU", grads(torch_fn, inputs, g, "cpu", extra), grads(torch_fn, inputs, g, "cuda", extra), names)
    cpu = grads(exact_fn, inputs, g, "cpu", extra)
    ok = report("exact, CPU vs GPU", cpu, grads(exact_fn, inputs, g, "cuda", extra), names)
    ref_in = [t.double() for t in (ref_inputs or inputs)]
    ref = grads(torch_fn, ref_in, g.double(), "cpu", extra)
    err = max(rel_error(a, r) for a, r in zip(cpu, ref))
    print(f"  exact vs float64 reference: largest relative error {err:.1e} ({precision})")
    print(f"  roundings not proven: {exact_ops.STATS['uncertain'] - before:,}\n")
    return ok


def check_layernorm():
    x, w, b = randn(B, T, C), 1 + randn(C, scale=0.1), randn(C, scale=0.1)
    g, eps = randn(B, T, C, scale=1e-3), 1e-5
    return check("LayerNorm: float32 in and out",
                 lambda x, w, b: F.layer_norm(x, (C,), w, b, eps),
                 lambda x, w, b: _ExactLayerNormFn.apply(x, w, b, eps),
                 [x, w, b], g, ["output", "grad x", "grad weight", "grad bias"], "float32 precision is 6e-08")


def check_gelu():
    x, g = randn(B, T, HIDDEN, scale=2, dtype=BF16), randn(B, T, HIDDEN, scale=1e-3, dtype=BF16)
    return check("GELU: bfloat16 in and out", F.gelu, _ExactGELUFn.apply, [x], g,
                 ["output", "grad x"], "bfloat16 precision is 4e-03")


def check_linear():
    # c_attn's size: float32 input from LayerNorm, float32 parameters, bfloat16 output under autocast.
    x, w, b = randn(B, T, C), randn(3 * C, C, scale=0.02), randn(3 * C, scale=0.02)
    g = randn(B, T, 3 * C, scale=1e-3, dtype=BF16)

    def torch_linear(x, w, b):
        if x.dtype == torch.float64:
            return F.linear(x, w, b)
        with torch.autocast(x.device.type, dtype=BF16):
            return F.linear(x, w, b)

    def exact_linear(x, w, b):
        return _ExactLinearFn.apply(x.to(BF16), w.to(BF16), b.to(BF16))
    return check("Linear (c_attn, 384 -> 1152): bfloat16 matmul under autocast", torch_linear, exact_linear,
                 [x, w, b], g, ["output", "grad x", "grad weight", "grad bias"], "bfloat16 precision is 4e-03",
                 ref_inputs=[x.to(BF16), w.to(BF16), b.to(BF16)])


def check_lm_head():
    # The biggest Linear: 384 -> 32000 (the vocabulary), no bias, weight tied to the token embedding.
    x, w = randn(B, T, C), randn(VOCAB, C, scale=0.02)
    g = randn(B, T, VOCAB, scale=1e-4, dtype=BF16)

    def torch_linear(x, w):
        if x.dtype == torch.float64:
            return F.linear(x, w)
        with torch.autocast(x.device.type, dtype=BF16):
            return F.linear(x, w)

    def exact_linear(x, w):
        return _ExactLinearFn.apply(x.to(BF16), w.to(BF16), None)
    return check("Linear (lm_head, 384 -> 32000, no bias): bfloat16 matmul under autocast", torch_linear,
                 exact_linear, [x, w], g, ["output", "grad x", "grad weight"], "bfloat16 precision is 4e-03",
                 ref_inputs=[x.to(BF16), w.to(BF16)])


def check_attention_values():
    # att @ v: causal softmax probabilities (rounded to bfloat16, as the model does) times the values.
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    att = F.softmax(randn(B, HEADS, T, T, scale=3).masked_fill(~mask, float("-inf")), dim=-1).to(BF16)
    v, g = randn(B, HEADS, T, 64, dtype=BF16), randn(B, HEADS, T, 64, scale=1e-3, dtype=BF16)
    return check("Attention matmul (att @ v, per head): bfloat16", torch.matmul, _ExactMatmulFn.apply,
                 [att, v], g, ["output", "grad att", "grad v"], "bfloat16 precision is 4e-03")


def check_attention_matmul():
    q, k = randn(B, HEADS, T, 64, dtype=BF16), randn(B, HEADS, 64, T, dtype=BF16)
    g = randn(B, HEADS, T, T, scale=1e-3, dtype=BF16)
    return check("Attention matmul (q @ k.T, per head): bfloat16", torch.matmul, _ExactMatmulFn.apply,
                 [q, k], g, ["output", "grad q", "grad k"], "bfloat16 precision is 4e-03")


def check_softmax():
    mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
    x = randn(B, HEADS, T, T, scale=3, dtype=BF16).masked_fill(~mask, float("-inf"))
    g = randn(B, HEADS, T, T, scale=1e-3, dtype=BF16).float()  # arrives from a bfloat16 matmul

    def torch_softmax(x):
        return F.softmax(x.float(), dim=-1)
    return check("Softmax (causal attention scores): bfloat16 in, float32 out", torch_softmax,
                 _ExactSoftmaxFn.apply, [x], g, ["output", "grad x"],
                 "float32 output, 6e-08; the gradient is bfloat16, 4e-03")


def check_cross_entropy():
    logits = randn(B, T, VOCAB, scale=2, dtype=BF16)
    targets = torch.randint(0, VOCAB, (B, T), generator=gen)
    mask = torch.rand(B, T, generator=gen) < 0.9

    def torch_loss(logits, targets, mask):  # as ovl.step computes it
        losses = F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(), reduction="none")
        m = mask.flatten()
        return losses[m].sum() / m.sum()
    return check("Cross-entropy loss with mask (as ovl.step): bfloat16 logits, float32 loss", torch_loss,
                 _ExactCrossEntropyFn.apply, [logits], torch.tensor(1.0), ["loss", "grad logits"],
                 "float32 loss, 6e-08; the gradient is bfloat16, 4e-03", extra=(targets, mask))


def check_embedding():
    # Token ids drawn from a small range, so many positions share an id and their gradients add up.
    idx = torch.randint(0, 200, (B, T), generator=gen)
    w, g = randn(VOCAB, C, scale=0.02), randn(B, T, C, scale=1e-3)

    def torch_embedding(w, idx):
        return F.embedding(idx, w)

    def exact_embedding(w, idx):
        return _ExactEmbeddingFn.apply(idx, w)
    return check("Embedding (token ids with repeats): float32", torch_embedding, exact_embedding,
                 [w], g, ["output", "grad weight"], "float32 precision is 6e-08", extra=(idx,))


def check_adamw():
    print("AdamW: 3 steps on a float32 (1152, 384) parameter, settings of ovl.optimizer")
    p0 = randn(3 * C, C, scale=0.02)
    gs = [randn(3 * C, C, scale=1e-3) for _ in range(3)]

    def run(make, device, dtype=torch.float32):
        p = torch.nn.Parameter(p0.clone().to(device, dtype))  # a copy: .to("cpu") would share p0
        opt = make([p])
        for i, g in enumerate(gs):
            for grp in opt.param_groups:
                grp["lr"] = 6e-4 * (i + 1) / 2000  # warm-up rates, as ovl.learning_rate gives
            p.grad = g.clone().to(device, dtype)
            opt.step()
        st = opt.state[p]
        return [p.detach().cpu(), st["exp_avg"].cpu(), st["exp_avg_sq"].cpu()]

    def torch_adamw(params):
        return torch.optim.AdamW(params, lr=6e-4, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8,
                                 foreach=True, fused=False)

    def exact_adamw(params):
        return ExactAdamW(params, lr=6e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    names = ["weights", "exp_avg", "exp_avg_sq"]
    report("PyTorch, CPU vs GPU", run(torch_adamw, "cpu"), run(torch_adamw, "cuda"), names)
    cpu = run(exact_adamw, "cpu")
    ok = report("exact, CPU vs GPU", cpu, run(exact_adamw, "cuda"), names)
    ref = run(torch_adamw, "cpu", torch.float64)
    err = max(rel_error(a, r) for a, r in zip(cpu, ref))
    print(f"  exact vs float64 PyTorch AdamW: largest relative error {err:.1e} (float32 precision is 6e-08)")
    return ok


def check_zero_sign():
    """A dot product whose products are all -0 (here +0 times negative weights) sums to -0 or +0
    depending on the float64 matmul kernel (found by darshith2527-sketch on an Apple M5). The exact
    versions define an exact zero sum as +0, for every K, on every device."""
    print("Zero sign: all-negative-zero dot products, K = 1 to 384, matmul and Linear (with a -0 bias)")
    ok = True
    for k in (1, 2, 4, 64, 384):
        a = torch.zeros(4, k, dtype=torch.bfloat16)
        w = -torch.ones(6, k, dtype=torch.bfloat16)
        bias = -torch.zeros(6, dtype=torch.bfloat16)
        for dev in ("cpu", "cuda"):
            outs = [exact_ops.exact_matmul(a.to(dev), w.T.to(dev), torch.bfloat16),
                    exact_ops._ExactLinearFn.apply(a.to(dev), w.to(dev), None),
                    exact_ops._ExactLinearFn.apply(a.to(dev), w.to(dev), bias.to(dev))]
            ok &= all(not torch.signbit(o).any().item() for o in outs)
    print(f"  exact, every result is +0 on CPU and GPU: {ok}")
    return ok


CHECKS = {"layernorm": check_layernorm, "gelu": check_gelu, "linear": check_linear,
          "lm_head": check_lm_head, "attention": check_attention_matmul,
          "attention_v": check_attention_values, "softmax": check_softmax, "loss": check_cross_entropy,
          "embedding": check_embedding, "adamw": check_adamw, "zero_sign": check_zero_sign}

if __name__ == "__main__":
    names = sys.argv[1:] or list(CHECKS)
    print(f"PyTorch {torch.__version__}; GPU {torch.cuda.get_device_name()}\n")
    results = {n: CHECKS[n]() for n in names}
    print(f"Rounding checks: {exact_ops.STATS['checked']:,} values, {exact_ops.STATS['uncertain']:,} not proven "
          f"({exact_ops.STATS['exact']:,} rounded from their exact value because the float64 bound wasn't enough)")
    print("Exact version equal on CPU and GPU:", ", ".join(f"{n} {ok}" for n, ok in results.items()))

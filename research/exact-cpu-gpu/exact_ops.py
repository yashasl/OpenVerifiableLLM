"""Versions of model operations that give the same bits on the CPU and on the GPU.

The idea: every floating-point step must be the same operation, on the same numbers, in the
same order, on both devices. Measured on PyTorch 2.14 (x86 CPU vs RTX 3050), three things
differ:

- Sums: each library splits a sum across threads its own way. Here every sum is spelled out
  as a fixed tree of element-wise additions.
- Dividing a tensor by a plain number: the GPU multiplies by the reciprocal instead, which
  is not exactly rounded. Dividing by a tensor of the same value is exact on both.
- Square root: the CPU's vectorized float32 sqrt is not exactly rounded. A float64 sqrt
  rounded back to float32 is (float64 has more than twice float32's precision).

Element-wise +, -, * and tensor / tensor in float32 matched exactly.
"""
import torch
import torch.nn as nn


def fixed_order_sum(x):
    """Sum over the last dimension in a fixed order, the same on every device.

    Adds the two halves element-wise while the length is even (a fixed tree), then adds
    the remaining values one by one, left to right.
    """
    while x.shape[-1] % 2 == 0 and x.shape[-1] > 1:
        half = x.shape[-1] // 2
        x = x[..., :half] + x[..., half:]
    total = x[..., 0]
    for i in range(1, x.shape[-1]):
        total = total + x[..., i]
    return total.unsqueeze(-1)


def exact_divide(x, number):
    """x / number, exactly rounded on every device (see the module docstring)."""
    return x / torch.full_like(x, number)


def exact_sqrt(x):
    """sqrt(x) for float32, exactly rounded on every device."""
    return torch.sqrt(x.double()).float()


class ExactLayerNorm(nn.Module):
    """LayerNorm computed in float32 with fixed-order sums.

    Same formula as torch.nn.LayerNorm: (x - mean) / sqrt(var + eps) * weight + bias, with
    the biased variance. It shares the weight and bias of the LayerNorm it replaces. Its
    results differ slightly from torch's LayerNorm, which sums in another order and uses an
    approximate reciprocal square root, but they are the same on every device.
    """

    def __init__(self, ln):
        super().__init__()
        self.weight, self.bias, self.eps = ln.weight, ln.bias, ln.eps

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):
            return _ExactLayerNormFn.apply(x, self.weight, self.bias, self.eps)


def sum_over_rows(x):
    """Sum a (..., C) tensor over every dimension but the last, in a fixed order: the
    per-parameter sums that weight and bias gradients need. Returns shape (C,)."""
    rows = x.reshape(-1, x.shape[-1]).T.contiguous()
    return fixed_order_sum(rows).squeeze(-1)


class _ExactLayerNormFn(torch.autograd.Function):
    """LayerNorm forward and backward, in float32, with fixed-order sums.

    Backward uses the standard LayerNorm gradient, with xhat = (x - mean) / std:
        grad_weight = sum over rows of (g * xhat)
        grad_bias   = sum over rows of g
        grad_x      = (d - mean(d) - xhat * mean(d * xhat)) / std,   where d = g * weight
    Every step is an element-wise float32 operation, a fixed-order sum or an exact division,
    so it gives the same bits on every device.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, eps):
        in_dtype = x.dtype
        x = x.float()
        n = x.shape[-1]
        mean = exact_divide(fixed_order_sum(x), n)
        centered = x - mean
        var = exact_divide(fixed_order_sum(centered * centered), n)
        std = exact_sqrt(var + torch.full_like(var, eps))
        ctx.save_for_backward(centered, std, weight)
        ctx.in_dtype, ctx.has_bias = in_dtype, bias is not None
        out = centered / std * weight
        return out + bias if bias is not None else out

    @staticmethod
    def backward(ctx, g):
        centered, std, weight = ctx.saved_tensors
        g = g.float()
        n = g.shape[-1]
        xhat = centered / std
        grad_weight = sum_over_rows(g * xhat)
        grad_bias = sum_over_rows(g) if ctx.has_bias else None
        d = g * weight
        mean_d = exact_divide(fixed_order_sum(d), n)
        mean_dx = exact_divide(fixed_order_sum(d * xhat), n)
        grad_x = (d - mean_d - xhat * mean_dx) / std
        return grad_x.to(ctx.in_dtype), grad_weight, grad_bias, None


def use_exact_layernorm(model):
    """Replace every nn.LayerNorm in the model, in place. Returns how many were replaced."""
    replaced = 0
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.LayerNorm):
                setattr(parent, name, ExactLayerNorm(child))
                replaced += 1
    return replaced


# --------------------------------------------------------------------------------------------
# The rest of the forward pass: matrix multiplication, softmax, GELU and the loss, and the
# GELU backward pass.
#
# These use float64 and then round to the precision training uses (bfloat16 or float32).
# float64 has far more precision than needed, so the rounded result is the same on every
# device, except when the float64 value lands extremely close to a point where the rounded
# result switches. certified_round() checks that for every value, using a strict bound on
# how far the float64 result can be from the true one, and counts the values it can't prove.
# If STATS["uncertain"] stays 0, every rounded value is proven to be the same on any device
# that follows IEEE 754 float64 and computes within the bounds. The bounds assume each float64
# function is accurate relative to its result; that fails where a formula cancels (1 + erf(x)
# for very negative x did, see _ExactGELUFn), so each formula has to avoid cancellation.
# --------------------------------------------------------------------------------------------
import math  # noqa: E402

import torch.nn.functional as F  # noqa: E402

STATS = {"checked": 0, "uncertain": 0}
_MANTISSA_BITS = {torch.bfloat16: 8, torch.float32: 24}


def _lowest_bit_exponent(x, dim):
    """For bfloat16-valued x: the exponent of the lowest set bit any non-zero value along dim
    can have (each value is a multiple of 2**that)."""
    _, e = torch.frexp(x)
    e = torch.where(x == 0, torch.full_like(e, 10_000), e - 8)
    return e.min(dim=dim, keepdim=True).values.double()


def exact_sum_mask(a, b, abs_sum):
    """Where the float64 sum of a @ b is computed with no rounding at all, in any order.

    Every product is a multiple of 2**(lowA + lowB). If the sum of |products| is below
    2**(lowA + lowB + 53), every partial sum fits in float64's 53 bits, so no addition rounds
    and the order of additions can't change the result.
    """
    low = _lowest_bit_exponent(a, -1) + _lowest_bit_exponent(b, -2)
    return abs_sum < torch.exp2(low + 53)


def round_to(r, dtype):
    """Round float64 values to dtype, always through float32: float64 -> float32 -> dtype.

    PyTorch converts float64 to bfloat16 this way on both the CPU and the GPU (it rounds twice,
    which can differ from one direct rounding when float32 lands exactly on a bfloat16 halfway
    point). Writing the two steps out makes it the same defined operation on every device.
    """
    out = r.to(torch.float32)
    return out if dtype == torch.float32 else out.to(dtype)


def certified_round(r, dtype, bound, proven=None):
    """Round float64 values r to dtype, and count values whose rounding can't be proven.

    bound is how far r may be from the true value. round_to is monotonic (a larger input never
    rounds to a smaller output), so if the lowest and the highest value the true result can
    have both round to the same output, every value in between does too, and that output is
    the one any device computing within the bound gets. The bound is doubled to cover the
    rounding of r - bound and r + bound themselves.
    """
    out = round_to(r, dtype)
    wide = 2 * bound
    same = (round_to(r - wide, dtype) == out) & (round_to(r + wide, dtype) == out)
    unsure = ~same & torch.isfinite(r) & (r != 0)
    if proven is not None:
        unsure = unsure & ~proven
    STATS["checked"] += r.numel()
    STATS["uncertain"] += int(unsure.sum())
    return out


def exact_matmul(a, b, out_dtype):
    """a @ b for bfloat16-valued inputs, rounded to out_dtype.

    Each product of two bfloat16 values fits exactly in float64. The float64 sum of K products
    is within (K + 1) * 2**-53 * sum(|a| * |b|) of the true sum, in any order.
    """
    a, b = a.double(), b.double()
    r = a @ b
    k = a.shape[-1]
    abs_sum = a.abs() @ b.abs()
    bound = (k + 1) * 2.0 ** -52 * abs_sum
    return certified_round(r, out_dtype, bound, exact_sum_mask(a, b, abs_sum))


class ExactLinear(nn.Module):
    """nn.Linear as it runs under bfloat16 autocast (bfloat16 inputs, bfloat16 output)."""

    def __init__(self, lin):
        super().__init__()
        self.weight, self.bias = lin.weight, lin.bias

    def forward(self, x):
        x = x.to(torch.bfloat16).double()
        w = self.weight.to(torch.bfloat16).double()
        r = x @ w.T
        bound_sum = x.abs() @ w.abs().T
        proven = exact_sum_mask(x, w.T, bound_sum)
        if self.bias is not None:
            b = self.bias.to(torch.bfloat16).double()
            r = r + b
            bound_sum = bound_sum + b.abs()
            # The bias addition is exact too if it is a multiple of the same lowest bit.
            low = _lowest_bit_exponent(x, -1) + _lowest_bit_exponent(w.T, -2)
            proven = proven & (bound_sum < torch.exp2(torch.minimum(low, _lowest_bit_exponent(b.unsqueeze(0), 0)) + 53))
        bound = (x.shape[-1] + 2) * 2.0 ** -52 * bound_sum
        return certified_round(r, torch.bfloat16, bound, proven)


def _f64_func(x, fn, out_dtype, rel_error=2.0 ** -48):
    """fn(x) in float64, rounded to out_dtype. float64 exp, log and erf are within a few
    float64 units of the true value; rel_error allows a wide safety factor on top."""
    r = fn(x.double())
    return certified_round(r, out_dtype, r.abs() * rel_error)


def exact_exp(x):
    return _f64_func(x, torch.exp, torch.float32)


def exact_log(x):
    return _f64_func(x, torch.log, torch.float32)


class ExactGELU(nn.Module):
    """GELU (the erf form) on bfloat16 input, rounded to bfloat16."""

    def forward(self, x):
        return _ExactGELUFn.apply(x)


class _ExactGELUFn(torch.autograd.Function):
    """GELU forward and backward, computed in float64 and rounded with certified_round.

    GELU(x) = x * Phi(x), so its derivative is Phi(x) + x * phi(x), where Phi is the normal
    distribution's CDF and phi its density. The two terms can nearly cancel (around x = -0.75),
    so the error bound is relative to the size of the terms, not of the result.

    Phi(x) is computed as erfc(-x / sqrt(2)) / 2, not (1 + erf(x / sqrt(2))) / 2. For very
    negative x, erf is almost exactly -1, so 1 + erf cancels and keeps almost none of its
    precision: the CPU's and the GPU's erf differ in their last bit, and their results differed
    a lot (seen at x = -8). erfc is accurate there, so the relative error bound holds.
    """

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)

        def gelu(v):
            return 0.5 * v * torch.special.erfc(-v / math.sqrt(2.0))
        return _f64_func(x, gelu, x.dtype if x.dtype in _MANTISSA_BITS else torch.float32, 2.0 ** -45)

    @staticmethod
    def backward(ctx, g):
        (x,) = ctx.saved_tensors
        v = x.double()
        cdf = 0.5 * torch.special.erfc(-v / math.sqrt(2.0))
        x_pdf = v * torch.exp(-0.5 * v * v) / math.sqrt(2.0 * math.pi)
        g64 = g.double()
        r = g64 * (cdf + x_pdf)
        bound = g64.abs() * (cdf.abs() + x_pdf.abs()) * 2.0 ** -45
        out_dtype = g.dtype if g.dtype in _MANTISSA_BITS else torch.float32
        return certified_round(r, out_dtype, bound)


def exact_softmax(x):
    """Softmax over the last dimension, in float32 as autocast runs it."""
    x = x.float()
    m = x.max(dim=-1, keepdim=True).values  # a maximum doesn't depend on the order
    e = exact_exp(x - m)
    return e / fixed_order_sum(e)


def exact_attention_forward(self, x):
    """CausalSelfAttention.forward from simple/model.py ("manual" attention), with exact ops."""
    B, T, C = x.size()
    hd = C // self.n_head
    q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
    k = k.view(B, T, self.n_head, hd).transpose(1, 2)
    q = q.view(B, T, self.n_head, hd).transpose(1, 2)
    v = v.view(B, T, self.n_head, hd).transpose(1, 2)
    att = exact_matmul(q, k.transpose(-2, -1), torch.bfloat16)
    att = att * (1.0 / math.sqrt(hd))  # a power of two for hd = 64, so exact
    att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
    att = self.attn_dropout(exact_softmax(att))
    y = exact_matmul(att.to(torch.bfloat16), v, torch.bfloat16)
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return self.c_proj(y)


def exact_cross_entropy(logits, targets):
    """Mean cross-entropy over all tokens, as F.cross_entropy(logits.float(), targets)."""
    x = logits.float().flatten(0, -2)
    m = x.max(dim=-1, keepdim=True).values
    lse = m + exact_log(fixed_order_sum(exact_exp(x - m)))
    losses = (lse - x.gather(-1, targets.reshape(-1, 1))).reshape(1, -1)
    return exact_divide(fixed_order_sum(losses), losses.shape[-1]).reshape(())


def use_exact_forward(model):
    """Swap LayerNorm, Linear, GELU and attention for their exact versions, in place.
    The tied embedding stays tied, because ExactLinear keeps the same weight tensor."""
    import types
    use_exact_layernorm(model)
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, nn.Linear):
                setattr(parent, name, ExactLinear(child))
            elif isinstance(child, nn.GELU):
                setattr(parent, name, ExactGELU())
    for m in model.modules():
        if type(m).__name__ == "CausalSelfAttention":
            m.forward = types.MethodType(exact_attention_forward, m)

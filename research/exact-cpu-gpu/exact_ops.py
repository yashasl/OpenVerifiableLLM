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

STATS = {"checked": 0, "uncertain": 0, "exact": 0}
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


def certified_round(r, dtype, bound, proven=None, exact=None):
    """Round float64 values r to dtype, and count values whose rounding can't be proven.

    bound is how far r may be from the true value. round_to is monotonic (a larger input never
    rounds to a smaller output), so if the lowest and the highest value the true result can
    have both round to the same output, every value in between does too, and that output is
    the one any device computing within the bound gets. The bound is doubled to cover the
    rounding of r - bound and r + bound themselves.

    exact, if given, computes the true value of chosen elements as exact fractions (for sums
    of products, which have no rounding in exact arithmetic). The few values the bound can't
    prove are then rounded from their exact value instead, the same way on every device.
    Without it, they are counted in STATS["uncertain"].
    """
    out = round_to(r, dtype)
    wide = 2 * bound
    same = (round_to(r - wide, dtype) == out) & (round_to(r + wide, dtype) == out)
    # A float64 result of exactly 0 is not safe when its bound isn't 0: the true value can be a
    # tiny non-zero number whose float64 sum cancelled out.
    unsure = ~same & torch.isfinite(r)
    if proven is not None:
        unsure = unsure & ~proven
    STATS["checked"] += r.numel()
    n = int(unsure.sum())
    if n and exact is not None:
        idx = unsure.nonzero().cpu()
        values = [round_fraction(q, dtype) for q in exact(idx)]
        out[tuple(idx.T.to(out.device))] = torch.tensor(values, dtype=torch.float32).to(dtype).to(out.device)
        STATS["exact"] += n
    else:
        STATS["uncertain"] += n
    return out


def round_fraction(q, dtype):
    """An exact fraction rounded as round_to rounds: to the nearest float32 (ties to even), then
    to dtype. Returns a Python float holding that float32 value."""
    import numpy as np
    from fractions import Fraction
    if q == 0:
        return 0.0
    f = np.float32(float(q))  # within one float32 step of the answer
    cands = [np.nextafter(f, np.float32(-np.inf)), f, np.nextafter(f, np.float32(np.inf))]
    best = min(cands, key=lambda c: (abs(Fraction(float(c)) - q), int(np.array(c).view(np.int32)) & 1))
    return float(best)


def _exact_dot(rows, cols, idx_rows, idx_cols, extra=None):
    """Exact sums of products for chosen elements: sum over k of rows[i][k] * cols[k][j] (+ extra)."""
    from fractions import Fraction
    out = []
    for n, (ri, ci) in enumerate(zip(idx_rows, idx_cols)):
        total = sum(Fraction(x) * Fraction(y) for x, y in zip(rows(ri), cols(ci)))
        out.append(total + (Fraction(extra(n)) if extra is not None else 0))
    return out


def exact_matmul(a, b, out_dtype):
    """a @ b for bfloat16-valued inputs, rounded to out_dtype.

    Each product of two bfloat16 values fits exactly in float64. The float64 sum of K products
    is within (K + 1) * 2**-53 * sum(|a| * |b|) of the true sum, in any order.
    """
    a, b = a.double(), b.double()
    r = a @ b + 0.0  # an exact zero sum is +0: the sign of a float64 matmul's zero depends on its kernel
    k = a.shape[-1]
    abs_sum = a.abs() @ b.abs()
    bound = (k + 1) * 2.0 ** -52 * abs_sum

    def exact(idx):  # idx rows: (batch..., i, j) of the output; batch dimensions broadcast as in @
        ac, bc = a.cpu(), b.cpu()

        def batch_of(t, x):  # the output's batch index, as x's own batch index (right-aligned)
            nb = x.dim() - 2
            own = t[len(t) - 2 - nb:len(t) - 2] if nb else ()
            return tuple(0 if x.shape[d] == 1 else i for d, i in enumerate(own))
        ts = [tuple(t) for t in idx.tolist()]
        return _exact_dot(lambda t: ac[batch_of(t, ac) + (t[-2],)].tolist(),
                          lambda t: bc[batch_of(t, bc) + (slice(None), t[-1])].tolist(), ts, ts)
    return certified_round(r, out_dtype, bound, exact_sum_mask(a, b, abs_sum), exact)


class ExactLinear(nn.Module):
    """nn.Linear as it runs under bfloat16 autocast (bfloat16 inputs, bfloat16 output)."""

    def __init__(self, lin):
        super().__init__()
        self.weight, self.bias = lin.weight, lin.bias

    def forward(self, x):
        # The casts stay outside the Function, so autograd turns the bfloat16 gradients back into
        # the dtypes of x and of the float32 parameters (an exact conversion), as autocast does.
        b = self.bias.to(torch.bfloat16) if self.bias is not None else None
        return _ExactLinearFn.apply(x.to(torch.bfloat16), self.weight.to(torch.bfloat16), b)


class _ExactLinearFn(torch.autograd.Function):
    """y = x @ w.T + b for bfloat16 x, w, b, rounded once to bfloat16.

    Backward, with g the bfloat16 gradient of y, each a float64 matmul of bfloat16 values with
    a certified rounding to bfloat16:
        grad_x = g @ w              (a sum over output features)
        grad_w = g.T @ x            (a sum over every token in the batch)
        grad_b = ones @ g           (a sum over every token)
    """

    @staticmethod
    def forward(ctx, x, w, bias):
        ctx.save_for_backward(x, w)
        ctx.has_bias = bias is not None
        x64, w64 = x.double(), w.double()
        r = x64 @ w64.T
        bound_sum = x64.abs() @ w64.abs().T
        proven = exact_sum_mask(x64, w64.T, bound_sum)
        if bias is not None:
            b = bias.double()
            r = r + b
            bound_sum = bound_sum + b.abs()
            # The bias addition is exact too if it is a multiple of the same lowest bit.
            low = _lowest_bit_exponent(x64, -1) + _lowest_bit_exponent(w64.T, -2)
            proven = proven & (bound_sum < torch.exp2(torch.minimum(low, _lowest_bit_exponent(b.unsqueeze(0), 0)) + 53))
        r = r + 0.0  # an exact zero sum is +0, as in exact_matmul
        bound = (x.shape[-1] + 2) * 2.0 ** -52 * bound_sum

        def exact(idx):  # idx rows: (batch..., token, out feature)
            xc, wc = x64.cpu(), w64.cpu()
            bc = bias.double().cpu() if bias is not None else None
            ts = idx.tolist()
            return _exact_dot(lambda t: xc[t].tolist(), lambda j: wc[j].tolist(),
                              [tuple(t[:-1]) for t in ts], [t[-1] for t in ts],
                              (lambda n: bc[ts[n][-1]].item()) if bc is not None else None)
        return certified_round(r, torch.bfloat16, bound, proven, exact)

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        g = g.to(torch.bfloat16)
        g2, x2 = g.reshape(-1, g.shape[-1]), x.reshape(-1, x.shape[-1])
        grad_x = exact_matmul(g, w, torch.bfloat16)
        grad_w = exact_matmul(g2.T, x2, torch.bfloat16)
        grad_b = None
        if ctx.has_bias:
            ones = torch.ones(1, g2.shape[0], dtype=torch.bfloat16, device=g.device)
            grad_b = exact_matmul(ones, g2, torch.bfloat16).squeeze(0)
        return grad_x, grad_w, grad_b


class _ExactMatmulFn(torch.autograd.Function):
    """a @ b for bfloat16 a and b (the two attention matmuls), rounded to bfloat16.
    Backward: grad_a = g @ b.T and grad_b = a.T @ g, the same way."""

    @staticmethod
    def forward(ctx, a, b):
        ctx.save_for_backward(a, b)
        return exact_matmul(a, b, torch.bfloat16)

    @staticmethod
    def backward(ctx, g):
        a, b = ctx.saved_tensors
        g = g.to(torch.bfloat16)
        return (exact_matmul(g, b.transpose(-2, -1), torch.bfloat16),
                exact_matmul(a.transpose(-2, -1), g, torch.bfloat16))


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


class _ExactSoftmaxFn(torch.autograd.Function):
    """Softmax over the last dimension, in float32 as autocast runs it.

    Backward: grad_x = y * (g - sum(g * y)), element-wise float32 with a fixed-order sum. The
    saved output y is the same bits on every device, so the gradient is too. (Letting autograd
    differentiate the float64 exp would use float64 values that differ in their last bit.)
    """

    @staticmethod
    def forward(ctx, x):
        ctx.in_dtype = x.dtype
        x = x.float()
        m = x.max(dim=-1, keepdim=True).values  # a maximum doesn't depend on the order
        e = exact_exp(x - m)
        y = e / fixed_order_sum(e)
        ctx.save_for_backward(y)
        return y

    @staticmethod
    def backward(ctx, g):
        (y,) = ctx.saved_tensors
        g = g.float()
        return (y * (g - fixed_order_sum(g * y))).to(ctx.in_dtype)


def exact_softmax(x):
    return _ExactSoftmaxFn.apply(x)


def exact_attention_forward(self, x):
    """CausalSelfAttention.forward from simple/model.py ("manual" attention), with exact ops."""
    B, T, C = x.size()
    hd = C // self.n_head
    q, k, v = self.c_attn(x).split(self.n_embd, dim=2)
    k = k.view(B, T, self.n_head, hd).transpose(1, 2)
    q = q.view(B, T, self.n_head, hd).transpose(1, 2)
    v = v.view(B, T, self.n_head, hd).transpose(1, 2)
    att = _ExactMatmulFn.apply(q, k.transpose(-2, -1))
    att = att * (1.0 / math.sqrt(hd))  # a power of two for hd = 64, so exact (and its gradient too)
    att = att.masked_fill(self.bias[:, :, :T, :T] == 0, float("-inf"))
    att = self.attn_dropout(exact_softmax(att))
    y = _ExactMatmulFn.apply(att.to(torch.bfloat16), v)
    y = y.transpose(1, 2).contiguous().view(B, T, C)
    return self.c_proj(y)


class _ExactCrossEntropyFn(torch.autograd.Function):
    """The training loss: sum of the per-token cross-entropy over the tokens in mask, divided by
    their count, as ovl.step computes it (losses[m].sum() / m.sum()), in float32.

    Backward: grad_logits = (softmax(logits) - one_hot(target)) * mask / count * g, element-wise.
    """

    @staticmethod
    def forward(ctx, logits, targets, mask):
        x = logits.float().flatten(0, -2)
        m = x.max(dim=-1, keepdim=True).values
        e = exact_exp(x - m)
        s = fixed_order_sum(e)
        lse = m + exact_log(s)
        losses = lse - x.gather(-1, targets.reshape(-1, 1))
        keep = mask.reshape(-1, 1).float()
        count = fixed_order_sum(keep.reshape(1, -1))  # whole numbers: exact in any order
        loss = fixed_order_sum((losses * keep).reshape(1, -1)) / count
        ctx.save_for_backward(e / s, targets, keep, count)
        ctx.shape, ctx.in_dtype = logits.shape, logits.dtype
        return loss.reshape(())

    @staticmethod
    def backward(ctx, g):
        p, targets, keep, count = ctx.saved_tensors
        one_hot = torch.zeros_like(p).scatter_(-1, targets.reshape(-1, 1), 1.0)
        grad = (p - one_hot) * keep / count * g.float()
        return grad.reshape(ctx.shape).to(ctx.in_dtype), None, None


def exact_cross_entropy(logits, targets, mask=None):
    """Mean cross-entropy over the tokens in mask (all tokens when mask is None)."""
    if mask is None:
        mask = torch.ones_like(targets, dtype=torch.bool)
    return _ExactCrossEntropyFn.apply(logits, targets, mask)


class _ExactEmbeddingFn(torch.autograd.Function):
    """weight[idx]. Backward adds the gradient rows of every position that used each token id.

    The float64 sum of n float32 values is within (n + 1) * 2**-53 * sum(|values|) of the exact
    sum in any order, so index_add_ (whose order differs between devices) is used in float64,
    followed by a certified rounding to float32. n is at most the number of positions.
    """

    @staticmethod
    def forward(ctx, idx, weight):
        ctx.save_for_backward(idx)
        ctx.rows, ctx.w_dtype = weight.shape[0], weight.dtype
        return weight[idx]

    @staticmethod
    def backward(ctx, g):
        (idx,) = ctx.saved_tensors
        flat, g2 = idx.reshape(-1), g.reshape(-1, g.shape[-1]).double()
        total = torch.zeros(ctx.rows, g2.shape[1], dtype=torch.float64, device=g.device)
        abs_total = torch.zeros_like(total)
        total.index_add_(0, flat, g2)
        abs_total.index_add_(0, flat, g2.abs())
        bound = (flat.numel() + 1) * 2.0 ** -53 * abs_total
        # Many sums are exact: every float32 value is a multiple of 2**(its exponent - 24), and
        # if the sum of |values| is below 2**(smallest such exponent + 53), no float64 addition
        # rounds, in any order. An exact sum can sit exactly halfway between two float32 values;
        # that tie rounds the same way everywhere, but only this proof shows the sum is exact.
        _, e = torch.frexp(g2)
        low = torch.where(g2 == 0, torch.full_like(e, 10_000), e - _MANTISSA_BITS[torch.float32])
        row_low = torch.full(total.shape, 10_000, dtype=low.dtype, device=g.device)
        row_low.scatter_reduce_(0, flat.unsqueeze(1).expand_as(low), low, "amin")
        proven = abs_total < torch.exp2(row_low.double() + 53)
        return None, certified_round(total, ctx.w_dtype, bound, proven)


def exact_model_forward(self, idx):
    """TinyGPT.forward from simple/model.py with exact embeddings. The position embedding is
    looked up for every (batch, position), not broadcast over the batch, so its gradient goes
    through the same exact sum instead of a broadcast reduction."""
    B, T = idx.size()
    pos = torch.arange(0, T, dtype=torch.long, device=idx.device).expand(B, T)
    x = _ExactEmbeddingFn.apply(idx, self.transformer["wte"].weight) + \
        _ExactEmbeddingFn.apply(pos, self.transformer["wpe"].weight)
    for block in self.transformer["h"]:
        x = block(x)
    x = self.transformer["ln_f"](x)
    return self.lm_head(x)


def use_exact_forward(model):
    """Swap LayerNorm, Linear, GELU, attention and the embeddings for their exact versions, in
    place; each has an exact backward too. The tied embedding stays tied, because ExactLinear
    keeps the same weight tensor."""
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
    model.forward = types.MethodType(exact_model_forward, model)


class ExactAdamW(torch.optim.Optimizer):
    """torch.optim.AdamW's update (the single-tensor algorithm, as ovl.optimizer configures it),
    written out in a fixed order with exactly rounded float32 operations.

    Per parameter, with t the step number:
        p = p * (1 - lr * wd)
        m = m + (g - m) * (1 - beta1)
        v = v * beta2 + (g * g) * (1 - beta2)
        p = p - m / (sqrt(v) / sqrt(1 - beta2**t) + eps) * (lr / (1 - beta1**t))
    Constants are computed in Python (float64) and rounded to float32 once, by torch.full_like,
    and every multiplication is tensor * tensor. sqrt and the division by a Python number use
    exact_sqrt and exact_divide. State keys and dtypes are torch's (step, exp_avg, exp_avg_sq),
    so ovl.state_digest covers it the same way.
    """

    def __init__(self, params, lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @staticmethod
    def like(opt):
        """An ExactAdamW with the parameters and settings of a torch AdamW."""
        g = opt.param_groups[0]
        return ExactAdamW([p for grp in opt.param_groups for p in grp["params"]], lr=g["lr"],
                          betas=g["betas"], eps=g["eps"], weight_decay=g["weight_decay"])

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, (b1, b2), eps, wd = group["lr"], group["betas"], group["eps"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = torch.tensor(0.0)
                    st["exp_avg"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                    st["exp_avg_sq"] = torch.zeros_like(p, memory_format=torch.preserve_format)
                st["step"] += 1
                t = int(st["step"].item())
                g, m, v = p.grad, st["exp_avg"], st["exp_avg_sq"]

                def c(value):
                    return torch.full_like(p, value)
                p.copy_(p * c(1 - lr * wd))
                m.copy_(m + (g - m) * c(1 - b1))
                v.copy_(v * c(b2) + (g * g) * c(1 - b2))
                denom = exact_divide(exact_sqrt(v), math.sqrt(1 - b2 ** t)) + c(eps)
                p.copy_(p - m / denom * c(lr / (1 - b1 ** t)))

# Bit-identical training on CPU and GPU: experiment code for #534

Experiment code and results for [issue #534](https://github.com/AOSSIE-Org/OpenVerifiableLLM/issues/534).
It does not change `simple/`: the scripts import `simple/ovl.py` and `simple/model.py` and swap
operations at run time.

## What "match" means

Every comparison here is between a CPU and a GPU in the same machine, on identical inputs, and
"match" or "equal" means **equal bytes** (`torch.equal`), not a tolerance. The dtype of each
compared tensor is the one training uses under bfloat16 autocast: float32 for LayerNorm and the
residual stream, bfloat16 for Linear, attention matmuls and GELU, float32 for softmax and the loss.

## Setup the results were produced on

- PyTorch 2.14.0+cu132 (`pip install "torch==2.14.0+cu132" --index-url https://download.pytorch.org/whl/cu132`), numpy, Python 3.12
- CPU: AMD Ryzen 5 7235HS (4 threads used); GPU: NVIDIA GeForce RTX 3050 6GB Laptop GPU, driver 620.85.02; Linux
- OpenVerifiableLLM at commit `a60674b` for `result-1` to `result-4`; the same `simple/` code for `result-5` and `result-6`

## Files

| File | What it does |
| --- | --- |
| `exact_ops.py` | The exact operations: fixed-order sums, exact division and square root, float64 compute with a rounding check, and exact backward passes for LayerNorm and GELU |
| `first_difference.py` | One training step of the real model on CPU and GPU; prints every layer's output comparison, the loss, gradients and weights. `--exact-layernorm` or `--exact-forward` swap in the exact operations |
| `test_backward.py` | LayerNorm and GELU gradients on their own, CPU vs GPU, PyTorch vs exact, and against a float64 reference |
| `speed.py` | GPU time of the forward pass and loss, normal vs exact |
| `cpu_vs_gpu.py` | The basic effect: a float32 matmul differs on CPU and GPU, an integer-valued one does not |
| `result-*.txt` | The output of each run, as posted in #534 |

## Run

From this folder, with the environment above (no prepared data is needed: the batch is random token ids):

```
python cpu_vs_gpu.py
python first_difference.py                   # result-1
python first_difference.py --exact-layernorm # result-2
python first_difference.py --exact-forward   # result-3 (before the GELU fix), result-6
python speed.py                              # result-4
python test_backward.py                      # result-5
```

`first_difference.py` and `speed.py` find the checkout this folder is in; pass another
OpenVerifiableLLM path as an argument to use that one.

## Rounding check

Operations computed in float64 are rounded to bfloat16 or float32 by `certified_round`, which
counts every value whose rounding it can't prove to be the same on any IEEE 754 device. The scripts
print that count as "not proven"; every result posted so far has 0. The proof assumes each float64
formula avoids cancellation; `1 + erf(x)` for very negative x did not, which was fixed on 28
December (see #534).

AI disclosure: written with help from Claude Code (Anthropic).

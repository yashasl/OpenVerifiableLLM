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
- OpenVerifiableLLM at commit `a60674b` for `result-1` to `result-4`; the same `simple/` code for `result-5` to `result-15`

## Files

| File | What it does |
| --- | --- |
| `exact_ops.py` | The exact operations: fixed-order sums, exact division and square root, float64 compute with a rounding check (and an exact-fraction fallback for sums of products), exact backward passes, and `ExactAdamW`, the optimizer. Results are posted for every operation and for AdamW |
| `first_difference.py` | One training step of the real model on CPU and GPU; prints every layer's output comparison, the loss, gradients and weights. `--exact-layernorm` or `--exact-forward` swap in the exact operations |
| `test_backward.py` | Each operation's gradients on their own, CPU vs GPU, PyTorch vs exact, and against a float64 reference; pass operation names to run only some |
| `full_step.py` | Several full training steps of the real model (exact operations, exact loss and `ExactAdamW`) on CPU and GPU, comparing the project's `ovl.state_digest` after each step; `--pytorch` runs the project's own code for comparison |
| `speed.py` | GPU time of the forward pass and loss, normal vs exact |
| `cpu_vs_gpu.py` | The basic effect: a float32 matmul differs on CPU and GPU, an integer-valued one does not |
| `result-*.txt` | The output of each run, as posted in #534 |

## Run

From this folder, with the environment above (no prepared data is needed: the batch is random token ids):

```
python cpu_vs_gpu.py
python first_difference.py                   # result-1
python first_difference.py --exact-layernorm # result-2
python first_difference.py --exact-forward   # result-3 (before the GELU fix), result-6 (28 Dec)
python speed.py                              # result-4
python test_backward.py layernorm gelu       # result-5 (made with the 28 Dec version, commit 3eddf79)
python test_backward.py linear lm_head attention attention_v  # result-7
python test_backward.py softmax loss embedding  # result-8 (with first_difference.py --exact-forward)
python test_backward.py adamw                # result-9
python full_step.py --steps=10               # result-10, then: python full_step.py --steps=10 --pytorch
python test_backward.py zero_sign            # result-11 (an exact zero sum is +0)
python full_step.py --steps=10 --start=ckpt-00000.pt  # result-12: from the release's recorded start
python full_step.py --steps=10 --start=ckpt-00000.pt --save-batches=batches-10-steps.bin  # result-14: full digests
```

To compare runs between machines, start them from the same weights: `ovl.fresh()` gives different
starting weights on Windows and some other CPUs (#438). `--start=ckpt-00000.pt` uses the release's
recorded start, chain entry 0 ([download](https://huggingface.co/datasets/AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence/resolve/main/release/simple-run/ckpt-00000.pt), 99 MB); the script prints
whether the start is entry 0.

From that start, other machines give the same bytes as the RTX 3050 of `result-12`: an Apple M5
CPU (reported on #534 by @darshith2527-sketch) and an RTX 4070 Laptop GPU and its CPU
(`result-13`, run by @DrishaantSarkar).

`full_step.py` prints the full 64-character `state_digest` after each step. `batches-10-steps.bin`
holds the exact input of those 10 steps (token ids and loss mask; the format is in the script's
docstring): run with `--batches=batches-10-steps.bin` to use exactly the same input on another machine
(`result-14`).

`--restart=K` checks a save and restart (`result-15`): after the uninterrupted CPU and GPU runs, it saves
each one's state after step K to a file (control, model and opt, as the project's checkpoints hold them),
loads the CPU's file on the GPU and the GPU's on the CPU, runs the remaining steps and compares the
weights, the optimizer state and the control (next step and input position) separately, and the
`state_digest` after every step. `--resume=FILE` runs the remaining steps from a state file made on
another machine, on this machine's CPU and GPU, to compare with that machine's uninterrupted run:

```
python full_step.py --steps=10 --restart=5 --start=ckpt-00000.pt --batches=batches-10-steps.bin  # result-15
python full_step.py --steps=10 --resume=restart-state-5.pt --start=ckpt-00000.pt --batches=batches-10-steps.bin
```

The state files are about 333 MB, so they aren't in this folder; `result-15` gives their SHA-256.

`first_difference.py`, `full_step.py` and `speed.py` find the checkout this folder is in; pass another
OpenVerifiableLLM path as an argument to use that one.

## Rounding check

Operations computed in float64 are rounded to bfloat16 or float32 by `certified_round`, which
counts every value whose rounding it can't prove to be the same on any IEEE 754 device. The scripts
print that count as "not proven"; every result posted so far has 0. For sums of products (matmuls), values
the float64 bound can't prove are recomputed exactly with Python fractions and rounded from the exact
value (29 December), so those are proven too; the scripts print how many. The proof assumes each float64
formula avoids cancellation; `1 + erf(x)` for very negative x did not, which was fixed on 28
December (see #534).

AI disclosure: written with help from Claude Code (Anthropic).

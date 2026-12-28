"""Run one training step of the real OpenVerifiableLLM model on the CPU and on the GPU,
and find the first place where the two disagree.

It uses the project's own code (simple/ovl.py and simple/model.py) without changing it:
the same seeded start, model settings, bfloat16 autocast, loss and AdamW optimizer. The
batch is random token ids, so the 22 GB of prepared data isn't needed.

Run: .venv/bin/python first_difference.py [--exact-layernorm | --exact-forward] [path to OpenVerifiableLLM]

--exact-layernorm swaps every LayerNorm for exact_ops.ExactLayerNorm.
--exact-forward swaps LayerNorm, Linear, GELU, attention and the loss for exact versions.
"""
import copy
import hashlib
import os
import sys
from pathlib import Path

EXACT_FORWARD = "--exact-forward" in sys.argv
EXACT_LAYERNORM = "--exact-layernorm" in sys.argv or EXACT_FORWARD
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
def default_repo():
    """The OpenVerifiableLLM checkout this folder sits in (research/exact-cpu-gpu/), or else an
    OpenVerifiableLLM folder next to this one."""
    here = Path(__file__).resolve().parent
    for repo in (here.parents[1], here.parent / "OpenVerifiableLLM"):
        if (repo / "simple" / "ovl.py").is_file():
            return repo
    sys.exit("OpenVerifiableLLM not found: pass its path as an argument")


REPO = Path(ARGS[0]) if ARGS else default_repo()
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ["OVL_DEVICE"] = "cpu"  # build the seeded start on the CPU, as the project does
sys.path.insert(0, str(REPO / "simple"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import ovl  # noqa: E402
import exact_ops  # noqa: E402
from exact_ops import use_exact_forward, use_exact_layernorm  # noqa: E402

BATCH, CONTEXT = 2, ovl.RECIPE["context"]


def digest(t):
    return hashlib.sha256(t.detach().float().cpu().contiguous().numpy().tobytes()).hexdigest()[:12]


def model_for(device, start):
    model = copy.deepcopy(start).to(device)
    model.lm_head.weight = model.transformer["wte"].weight  # keep the tied embedding tied
    if EXACT_FORWARD:
        use_exact_forward(model)
    elif EXACT_LAYERNORM:
        use_exact_layernorm(model)
    return model, ovl.optimizer(model)


def one_step(device, start, x, y):
    """Forward, backward and optimizer step, recording every layer's output in order."""
    model, opt = model_for(device, start)
    record = []
    hooks = [m.register_forward_hook(lambda m, i, o, name=name: record.append((name, o.detach().float().cpu())))
             for name, m in model.named_modules() if name and not list(m.children())]
    x, y = x.to(device), y.to(device)
    with torch.autocast(device, dtype=torch.bfloat16, cache_enabled=False):
        logits = model(x)
        if EXACT_FORWARD:
            loss = exact_ops.exact_cross_entropy(logits, y)
        else:
            loss = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())
    loss.backward()
    grads = {n: p.grad.detach().cpu() for n, p in model.named_parameters()}
    opt.step()
    weights = {n: p.detach().cpu() for n, p in model.named_parameters()}
    for h in hooks:
        h.remove()
    return record, loss.detach().cpu(), grads, weights


def compare(a, b):
    diff = (a - b).abs()
    return torch.equal(a, b), (diff > 0).float().mean().item() * 100, diff.max().item()


def main():
    ovl.deterministic()
    start, _ = ovl.fresh()
    gen = torch.Generator().manual_seed(0)
    tokens = torch.randint(ovl.OFFSET, ovl.RECIPE["model"]["vocab_size"], (BATCH, CONTEXT + 1), generator=gen)
    x, y = tokens[:, :-1], tokens[:, 1:]

    print(f"PyTorch {torch.__version__}; GPU {torch.cuda.get_device_name()}")
    print(f"CPU threads: {torch.get_num_threads()}; exact LayerNorm: {EXACT_LAYERNORM}; "
          f"exact forward: {EXACT_FORWARD}", flush=True)
    print(f"Model {sum(p.numel() for p in start.parameters()):,} parameters; batch {BATCH} x {CONTEXT} tokens\n")

    import time
    runs = []
    for label, device in (("CPU", "cpu"), ("GPU", "cuda"), ("GPU again", "cuda")):
        t = time.perf_counter()
        runs.append(one_step(device, start, x, y))
        print(f"  {label} step done in {time.perf_counter() - t:.1f} s", flush=True)
    cpu, gpu, gpu_again = runs
    print()

    same_gpu = all(torch.equal(a[1], b[1]) for a, b in zip(gpu[0], gpu_again[0])) and torch.equal(gpu[3]["transformer.wte.weight"], gpu_again[3]["transformer.wte.weight"])
    print(f"GPU run twice, same bits: {same_gpu}\n")

    print("Forward pass, CPU vs GPU, in the order the layers run:")
    print(f"  {'layer':32} {'equal':6} {'% values different':>19} {'biggest diff':>13}")
    first = None
    for (name, a), (_, b) in zip(cpu[0], gpu[0]):
        eq, pct, mx = compare(a, b)
        if not eq and first is None:
            first = name
        print(f"  {name:32} {str(eq):6} {pct:18.2f}% {mx:13.3e}")
    print(f"\nFirst layer that differs: {first}\n")

    print(f"Loss: CPU {cpu[1].item():.9f}, GPU {gpu[1].item():.9f}, equal: {torch.equal(cpu[1], gpu[1])}")
    grads_equal = sum(torch.equal(cpu[2][n], gpu[2][n]) for n in cpu[2])
    weights_equal = sum(torch.equal(cpu[3][n], gpu[3][n]) for n in cpu[3])
    print(f"Gradients equal: {grads_equal} of {len(cpu[2])} tensors")
    print(f"Weights equal after the step: {weights_equal} of {len(cpu[3])} tensors")
    if EXACT_FORWARD:
        print(f"Rounding checks: {exact_ops.STATS['checked']:,} values, "
              f"{exact_ops.STATS['uncertain']:,} not proven")
    print(f"Embedding weights after the step: CPU {digest(cpu[3]['transformer.wte.weight'])}, "
          f"GPU {digest(gpu[3]['transformer.wte.weight'])}")


if __name__ == "__main__":
    main()

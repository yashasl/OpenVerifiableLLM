"""Time the forward pass and loss of the real model on the GPU: normal vs exact.

Run: .venv/bin/python speed.py [path to OpenVerifiableLLM]
"""
import copy
import os
import sys
import time
from pathlib import Path

def default_repo():
    """The OpenVerifiableLLM checkout this folder sits in (research/exact-cpu-gpu/), or else an
    OpenVerifiableLLM folder next to this one."""
    here = Path(__file__).resolve().parent
    for repo in (here.parents[1], here.parent / "OpenVerifiableLLM"):
        if (repo / "simple" / "ovl.py").is_file():
            return repo
    sys.exit("OpenVerifiableLLM not found: pass its path as an argument")


REPO = Path(sys.argv[1]) if len(sys.argv) > 1 else default_repo()
os.environ["OVL_DEVICE"] = "cpu"
sys.path.insert(0, str(REPO / "simple"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import exact_ops  # noqa: E402
import ovl  # noqa: E402

BATCH, CONTEXT, REPEATS = 2, ovl.RECIPE["context"], 5


def build(exact):
    model = copy.deepcopy(start).to("cuda")
    model.lm_head.weight = model.transformer["wte"].weight
    if exact:
        exact_ops.use_exact_forward(model)
    return model


def forward(model, exact):
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=False):
        logits = model(x)
        if exact:
            return exact_ops.exact_cross_entropy(logits, y)
        return F.cross_entropy(logits.flatten(0, 1).float(), y.flatten())


def timed(exact):
    model = build(exact)
    forward(model, exact)  # warm-up
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(REPEATS):
        forward(model, exact)
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / REPEATS * 1000


start, _ = ovl.fresh()
gen = torch.Generator().manual_seed(0)
tokens = torch.randint(ovl.OFFSET, ovl.RECIPE["model"]["vocab_size"], (BATCH, CONTEXT + 1), generator=gen)
x, y = tokens[:, :-1].cuda(), tokens[:, 1:].cuda()
normal, exact = timed(False), timed(True)
print(f"GPU {torch.cuda.get_device_name()}, batch {BATCH} x {CONTEXT}, average of {REPEATS} runs after a warm-up")
print(f"Forward pass + loss, normal: {normal:8.1f} ms")
print(f"Forward pass + loss, exact:  {exact:8.1f} ms  ({exact / normal:.0f}x slower)")

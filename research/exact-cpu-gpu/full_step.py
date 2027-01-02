"""Run several full training steps of the real model on the CPU and on the GPU, and compare the
project's own fingerprint after each one: ovl.state_digest(model, optimizer), which covers every
weight and the optimizer state.

A step here is ovl.step's arithmetic: forward under bfloat16 autocast, the masked mean
cross-entropy loss, backward, then AdamW at the learning rate ovl.learning_rate gives for that
step. The batches are random token ids (seeded), so the prepared data isn't needed; the mask
drops about 10% of the target tokens, as the conversation data's mask does, so the masked mean is tested.

Run: python full_step.py [--steps=N] [--pytorch] [--start=ckpt-00000.pt] [--save-batches=FILE | --batches=FILE]
     [path to OpenVerifiableLLM]

By default every operation, the loss and AdamW are the exact versions from exact_ops.py.
--start=FILE starts from the weights in FILE (a release checkpoint such as ckpt-00000.pt, or a state
dict) instead of ovl.fresh(). ovl.fresh() regenerates the starting weights from the seed, and on
Windows and some other CPUs it gives different weights (#438), so runs on those machines can't be
compared with others. The release's ckpt-00000.pt holds the recorded starting weights, chain entry 0:
https://huggingface.co/datasets/AOSSIE/openverifiable-enwiki-20260901-20260918-r1-evidence/resolve/main/release/simple-run/ckpt-00000.pt
The script prints the start's model_digest; the release's entry 0 is ENTRY_0 below.

--pytorch runs the project's own code instead (torch operations and torch.optim.AdamW), for
comparison.

--save-batches=FILE writes the exact batches used (the input token ids and the loss mask) to FILE and
prints its SHA-256; --batches=FILE runs on the batches in such a file instead of generating them, so
another machine can use exactly the same input. The format is raw little-endian bytes: the token ids
as int32 of shape (steps, batch, context + 1), then the mask as uint8 of shape (steps, batch, context).
The script prints the full 64-character state_digest after each step.
"""
import copy
import hashlib
import os
import sys
import time
from pathlib import Path

PYTORCH = "--pytorch" in sys.argv
STEPS = next((int(a.split("=", 1)[1]) for a in sys.argv if a.startswith("--steps=")), 10)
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

import exact_ops  # noqa: E402
import ovl  # noqa: E402

BATCH, CONTEXT = 2, ovl.RECIPE["context"]
START = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--start=")), None)
ENTRY_0 = "2b167bcb407f94ac3f1dead8f316ea180823a1cb40489b8a1ff974bf2bcd959d"  # the release's chain entry 0
BATCHES = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--batches=")), None)
SAVE_BATCHES = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--save-batches=")), None)


def generated_batches():
    """The seeded random batches: token ids (STEPS, BATCH, CONTEXT + 1) and the mask (STEPS, BATCH, CONTEXT)."""
    gen = torch.Generator().manual_seed(0)
    tokens, masks = [], []
    for _ in range(STEPS):
        tokens.append(torch.randint(ovl.OFFSET, ovl.RECIPE["model"]["vocab_size"], (BATCH, CONTEXT + 1), generator=gen))
        masks.append(torch.rand(BATCH, CONTEXT, generator=gen) >= 0.1)
    return torch.stack(tokens), torch.stack(masks)


def batches_to_bytes(tokens, masks):
    return tokens.to(torch.int32).numpy().astype("<i4").tobytes() + masks.to(torch.uint8).numpy().tobytes()


def batches_from_bytes(data):
    import numpy as np
    n_tok = STEPS * BATCH * (CONTEXT + 1)
    if len(data) != n_tok * 4 + STEPS * BATCH * CONTEXT:
        sys.exit(f"{BATCHES}: wrong size for {STEPS} steps of batch {BATCH} x {CONTEXT}; pass the same --steps")
    tokens = torch.from_numpy(np.frombuffer(data[:n_tok * 4], dtype="<i4").astype(np.int64))
    masks = torch.from_numpy(np.frombuffer(data[n_tok * 4:], dtype=np.uint8).copy()).bool()
    return tokens.view(STEPS, BATCH, CONTEXT + 1), masks.view(STEPS, BATCH, CONTEXT)


def load_batches():
    if BATCHES:
        data = Path(BATCHES).read_bytes()
        tokens, masks = batches_from_bytes(data)
        return tokens, masks, f"from {BATCHES}", data
    tokens, masks = generated_batches()
    return tokens, masks, "seeded random (seed 0)", batches_to_bytes(tokens, masks)


def batches():
    for tokens, mask in zip(BATCH_TOKENS, BATCH_MASKS):
        yield tokens[:, :-1], tokens[:, 1:], mask


def run(device, start):
    model = copy.deepcopy(start).to(device)
    model.lm_head.weight = model.transformer["wte"].weight  # keep the tied embedding tied
    opt = ovl.optimizer(model)
    if not PYTORCH:
        exact_ops.use_exact_forward(model)
        opt = exact_ops.ExactAdamW.like(opt)
    record = []
    for i, (x, y, m) in enumerate(batches()):
        for g in opt.param_groups:
            g["lr"] = ovl.learning_rate({"phase": "wikipedia", "global_step": i})
        x, y, m = x.to(device), y.to(device), m.to(device)
        with torch.autocast(device, dtype=torch.bfloat16, cache_enabled=False):
            logits = model(x)
            if PYTORCH:  # ovl.step's loss
                losses = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none")
                mf = m.flatten()
                loss = losses[mf].sum() / mf.sum()
            else:
                loss = exact_ops.exact_cross_entropy(logits, y, m)
        loss.backward()
        grads = {n: p.grad.detach().cpu() for n, p in model.named_parameters()} if i == 0 else None
        opt.step()
        opt.zero_grad(set_to_none=True)
        record.append((loss.item(), loss.detach().cpu(), ovl.state_digest(model, opt), grads))
    return record


def main():
    global BATCH_TOKENS, BATCH_MASKS
    ovl.deterministic()
    BATCH_TOKENS, BATCH_MASKS, source, data = load_batches()
    if SAVE_BATCHES:
        Path(SAVE_BATCHES).write_bytes(data)
    start, _ = ovl.fresh()
    if START:
        ck = torch.load(START, map_location="cpu", weights_only=True)
        start.load_state_dict(ck["model"] if isinstance(ck, dict) and "model" in ck else ck)
        start.lm_head.weight = start.transformer["wte"].weight
    digest = ovl.model_digest(start.state_dict())
    print(f"Start: {START or 'ovl.fresh()'}, model_digest {digest[:16]}"
          f"{' (the release chain entry 0)' if digest == ENTRY_0 else ' (NOT the release chain entry 0)'}")
    print(f"PyTorch {torch.__version__}; GPU {torch.cuda.get_device_name()}; CPU threads {torch.get_num_threads()}")
    print(f"{'PyTorch operations and torch AdamW' if PYTORCH else 'Exact operations and ExactAdamW'}; "
          f"{STEPS} steps of batch {BATCH} x {CONTEXT} tokens")
    print(f"Batches: {source}, SHA-256 {hashlib.sha256(data).hexdigest()}"
          f"{f' (saved to {SAVE_BATCHES})' if SAVE_BATCHES else ''}\n", flush=True)
    runs = {}
    for label, device in (("CPU", "cpu"), ("GPU", "cuda")):
        t = time.perf_counter()
        runs[label] = run(device, start)
        print(f"  {label}: {STEPS} steps in {time.perf_counter() - t:.1f} s", flush=True)
    cpu, gpu = runs["CPU"], runs["GPU"]
    g0c, g0g = cpu[0][3], gpu[0][3]
    print(f"\nStep 1 gradients equal: {sum(torch.equal(g0c[n], g0g[n]) for n in g0c)} of {len(g0c)} tensors\n")
    print(f"  {'step':>4}  {'loss CPU':>12}  {'loss GPU':>12}  {'loss equal':10}  {'state_digest CPU':18}  {'state_digest GPU':18}  equal")
    for i, (c, g) in enumerate(zip(cpu, gpu), 1):
        print(f"  {i:>4}  {c[0]:12.9f}  {g[0]:12.9f}  {str(torch.equal(c[1], g[1])):10}  {c[2][:16]:18}  {g[2][:16]:18}  {c[2] == g[2]}")
    same = sum(c[2] == g[2] for c, g in zip(cpu, gpu))
    print(f"\nstate_digest equal after {same} of {STEPS} steps")
    if not PYTORCH:
        print(f"Rounding checks: {exact_ops.STATS['checked']:,} values, {exact_ops.STATS['uncertain']:,} not proven")
    print("\nFull state_digest after each step:")
    for i, (c, g) in enumerate(zip(cpu, gpu), 1):
        print(f"  {i:>4}  CPU {c[2]}" + ("  (GPU equal)" if c[2] == g[2] else f"\n        GPU {g[2]}"))


if __name__ == "__main__":
    main()

"""Find the largest max_tokens (per micro-batch) that fits in GPU memory.

Runs one full training step (forward + backward + Adam step) on a worst-case
batch of the longest sentences for each size, and reports peak GPU memory.

Usage:
    uv run python scripts/probe_memory.py
"""
import gc
import math
from pathlib import Path

import torch
from tokenizers import Tokenizer

from transformer.model import Transformer
from transformer.train_util import seq2seq_loss

SIZES = [2000, 4000, 6000, 8000, 10000, 12000, 14000, 16000, 20000]
T = 130                  # worst case: 128 tokens + <bos>/<eos>
TARGET_TOKENS = 25_000   # effective batch size from the paper
SAFETY = 0.80            # use at most 80% of the GPU, leave headroom
GB = 2**30


def get_vocab_size(path="data/tokenizer.json"):
    if Path(path).exists():
        return Tokenizer.from_file(path).get_vocab_size()
    print(f"{path} not found, assuming vocab_size=37000")
    return 37_000


def train_step(model, opt, max_tokens, vocab):
    """One real training step. All tensors are freed when this returns."""
    B = max(1, max_tokens // T)
    src = torch.randint(4, vocab, (B, T), device="cuda")
    tgt = torch.randint(4, vocab, (B, T + 1), device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(src, tgt[:, :-1])
        loss = seq2seq_loss(logits, tgt[:, 1:], pad_id=0, label_smoothing=0.1)
    loss.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)


def free():
    gc.collect()
    torch.cuda.empty_cache()


def main():
    assert torch.cuda.is_available(), "CUDA not available"
    torch.set_float32_matmul_precision("high")

    vocab = get_vocab_size()
    model = Transformer(vocab).cuda()      # paper's base configuration (defaults)
    model.train()                          # dropout on, as in real training
    # tiny lr: we only care about memory, not about what the weights become
    opt = torch.optim.Adam(model.parameters(), lr=1e-9, betas=(0.9, 0.98), eps=1e-9)

    total = torch.cuda.get_device_properties(0).total_memory
    free_now, _ = torch.cuda.mem_get_info()
    print(f"GPU: {torch.cuda.get_device_name(0)} | total {total / GB:.2f} GB "
          f"| free before model {free_now / GB:.2f} GB")
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    # One tiny step first, so Adam's m and v buffers exist: they are part of
    # the steady-state memory during real training.
    train_step(model, opt, T, vocab)
    free()
    base = torch.cuda.memory_allocated()
    print(f"weights + grads-free Adam state: {base / GB:.2f} GB\n")

    results = []
    for mt in SIZES:
        free()
        torch.cuda.reset_peak_memory_stats()
        ok = True
        try:
            train_step(model, opt, mt, vocab)
            torch.cuda.synchronize()
        except torch.OutOfMemoryError:
            ok = False                     # no GPU work inside the except block
        free()

        if not ok:
            print(f"{mt:6d} tokens: OOM")
            break
        peak = torch.cuda.max_memory_allocated()
        results.append((mt, peak))
        print(f"{mt:6d} tokens (B={mt // T:3d}, T={T}): peak {peak / GB:5.2f} GB "
              f"({peak / total:4.0%})")

    if not results:
        print("\nEven the smallest size did not fit. Check for other processes "
              "on the GPU with nvidia-smi.")
        return

    fits = [mt for mt, peak in results if peak <= SAFETY * total]
    if not fits:
        print(f"\nNo size stayed under {SAFETY:.0%} of memory; try smaller sizes.")
        return
    best = max(fits)
    accum = math.ceil(TARGET_TOKENS / best)
    print(f"\nRecommended for Config: max_tokens={best}, accum_steps={accum} "
          f"(≈{best * accum:,} tokens per optimizer step)")


if __name__ == "__main__":
    main()

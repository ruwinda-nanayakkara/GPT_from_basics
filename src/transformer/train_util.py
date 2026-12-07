import math

import torch
import torch.nn.functional as F


def noam_lambda(d_model, warmup):
    def f(step):
        step = max(step, 1)
        return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)
    return f


def seq2seq_loss(logits, tgt_out, pad_id, label_smoothing=0.0, reduction="mean"):
    """logits: (B, T, V), tgt_out: (B, T)"""
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        tgt_out.reshape(-1),
        ignore_index=pad_id,
        label_smoothing=label_smoothing,
        reduction=reduction,
    )


@torch.no_grad()
def evaluate(model, loader, pad_id, device):
    """Unsmoothed per-token loss and perplexity over a whole loader."""
    model.eval()
    total_nll, total_tok = 0.0, 0
    for src, tgt in loader:
        src = src.to(device, non_blocking=True)
        tgt = tgt.to(device, non_blocking=True)
        tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(src, tgt_in)
        total_nll += seq2seq_loss(logits.float(), tgt_out, pad_id, reduction="sum").item()
        total_tok += (tgt_out != pad_id).sum().item()
    model.train()
    avg = total_nll / total_tok
    return avg, math.exp(avg)

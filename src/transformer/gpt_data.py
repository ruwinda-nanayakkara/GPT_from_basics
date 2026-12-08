import numpy as np
import torch


class TokenStream:
    """Random fixed-length windows from a memory-mapped uint16 token file."""

    def __init__(self, path, ctx, device="cuda"):
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.ctx = ctx
        self.device = device

    def __len__(self):
        return len(self.data)

    def batch(self, B):
        ix = np.random.randint(0, len(self.data) - self.ctx - 1, size=B)
        w = np.stack([self.data[i: i + self.ctx + 1] for i in ix]).astype(np.int64)
        w = torch.from_numpy(w).pin_memory().to(self.device, non_blocking=True)
        return w[:, :-1], w[:, 1:]                 # x: (B, ctx), y: (B, ctx), shifted by one

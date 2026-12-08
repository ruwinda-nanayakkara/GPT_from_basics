from dataclasses import dataclass
import math

import torch
from torch import nn 
import torch.nn.functional as F

from transformer.attention import attention

@dataclass
class GPTConfig:
    vocab_size: int = 8192
    ctx: int = 512
    n_layers: int = 8
    d_model: int = 512
    n_heads: int = 8
    dropout: float = 0.0
    fused_attention: bool = False


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.h = cfg.n_heads
        self.fused_attention = cfg.fused_attention
        self.dropout = cfg.dropout
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)

    def forward(self, x ,cache=None):
        B, T, D = x.shape
        q, k, v = self.qkv(x).split(D, dim=-1)
        q, k, v = (t.view(B, T, self.h, D // self.h).transpose(1, 2) for t in (q, k, v))
        if cache is not None:
            assert T == 1, "with a cache, feed one token at a time"
            k = torch.cat([cache[0], k], dim=2)
            v = torch.cat([cache[1], v], dim=2)
        y = F.scaled_dot_product_attention(
            q, k, v,
            is_causal=(cache is None and T > 1),       # square: causal; 1 new token: see everything
            dropout_p=self.dropout if self.training else 0.0,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(y), (k, v)


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.proj = nn.Linear(4 * cfg.d_model, cfg.d_model)

    def forward(self, x):
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model)
        self.MLP = MLP(cfg)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x, cache):
        attn, new_cache = self.attn(x=self.ln1(x), cache=cache)
        x = x + self.dropout(attn)
        x = x + self.dropout(self.MLP(self.ln2(x)))
        return x, new_cache

def sample_next(logits, temperature=1.0, top_k=None, top_p=None):
    """logits: (B, V) at the last position -> (B, 1) chosen token ids"""
    if temperature == 0:
        return logits.argmax(dim=-1, keepdim=True)                     # greedy
    logits = logits / temperature
    if top_k is not None:
        kth = torch.topk(logits, top_k, dim=-1).values[:, -1:]        # k-th largest, (B, 1)
        logits = logits.masked_fill(logits < kth, float("-inf"))
    probs = F.softmax(logits, dim=-1)
    if top_p is not None:
        sorted_p, sorted_idx = probs.sort(dim=-1, descending=True)
        before = sorted_p.cumsum(dim=-1) - sorted_p                    # mass of higher-ranked tokens
        sorted_p = sorted_p.masked_fill(before > top_p, 0.0)           # outside the nucleus
        probs = torch.zeros_like(probs).scatter(-1, sorted_idx, sorted_p)
        probs = probs / probs.sum(dim=-1, keepdim=True)
    return torch.multinomial(probs, num_samples=1)



class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token_embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_embed = nn.Embedding(cfg.ctx, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.atten_blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.token_embed.weight
        self._init_weights()

    def _init_weights(self):
        resid_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for name, p in self.named_parameters():
            if p.dim() >= 2:                                         # weight matrices, embeddings
                std = resid_std if name.endswith("proj.weight") else 0.02
                nn.init.normal_(p, mean=0.0, std=std)
            elif name.endswith("bias"):
                nn.init.zeros_(p)

    def forward(self, idx, targets=None, caches=None):
        """
        idx: (B, T); targets: (B, T) or None; caches: None or one (k, v) per layer
        returns: logits (B, T, V), loss or None, new caches
        """
        B, T = idx.shape
        start = 0 if caches is None else caches[0][0].size(2)          # tokens already cached
        assert start + T <= self.cfg.ctx, "past the context length"
        pos = torch.arange(start, start + T, device=idx.device)       # positions continue on
        x = self.drop(self.token_embed(idx) + self.pos_embed(pos))

        new_caches = []
        for i, block in enumerate(self.atten_blocks):
            x, c = block(x, None if caches is None else caches[i])
            new_caches.append(c)
        logits = self.head(self.ln_f(x))

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, new_caches

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, top_p=None, eot_id=None):
        idx = idx[:, -self.cfg.ctx:]
        logits, _, caches = self(idx)                                  # "prefill": whole prompt at once
        for _ in range(max_new_tokens):
            nxt = sample_next(logits[:, -1].float(), temperature, top_k, top_p)
            idx = torch.cat([idx, nxt], dim=1)
            if eot_id is not None and (nxt == eot_id).all():
                break
            if idx.size(1) >= self.cfg.ctx:
                break                                                  # learned positions end here
            logits, _, caches = self(nxt, caches=caches)              # "decode": one token
        return idx




        




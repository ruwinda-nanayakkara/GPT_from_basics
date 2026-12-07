import math
import torch
import torch.nn as nn
import torch.nn.functional as F

def attention(q, k, v, mask=None):
    d_k =  q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min) 
        # Fills each masked position with the lowest value possible in the datatype

    weights = torch.softmax(scores, dim=-1)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0, "d_model should be dividable by n_heads"
        self.h = n_heads
        self.d_k = d_model // n_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def _split(self, x):
        """(B, T, D) -> (B, H, T, d_k)"""
        B, T, _ = x.shape
        return x.view(B, T, self.h, self.d_k).transpose(1,2)

    def _merge(self, x):
        B, H, T, d_k = x.shape
        return x.transpose(1,2).contiguous().view(B,T,H * d_k)
    
    def forward(self,x_q, x_kv, mask=None):
        """
        x_q:  (B, T_q, D)  the sequence doing the looking, What english work should I look
                to get the next word in german, Comes from the decoder
        x_kv: (B, T_k, D)  the sequence being looked at, English words meaning and relationship
                at the moment
        Self-attention:  mha(x, x, mask)
        Cross-attention: mha(dec, enc, src_mask)
        """
        q = self._split(self.W_q(x_q))
        k = self._split(self.W_k(x_kv))
        v = self._split(self.W_v(x_kv))
        out, weights = attention(q, k, v, mask)
        return self.W_o(self._merge(out)), weights

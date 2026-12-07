import math
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from transformer.attention import MultiHeadAttention

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, t_max, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pos = torch.arange(t_max).unsqueeze(1)
        i_2 = torch.arange(0,d_model,2) # 0,2,4,...
        omega = torch.exp(-math.log(10000.0) * i_2 / d_model) # just a neat trick to caluclate the powers safely

        pe = torch.zeros(t_max, d_model)
        pe[:, 0::2] = torch.sin(pos * omega)
        pe[:, 1::2] = torch.cos(pos * omega)
        self.register_buffer("pe", pe.unsqueeze(0)) # makes this a unleanable model parameter

    def forward(self, x):
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)

    def plot_pos_end(self):
        plt.imshow(self.pe[0], aspect='auto', cmap="RdBu")
        plt.xlabel("Dimension")
        plt.ylabel("Position")
        plt.colorbar()
        plt.show()

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.net = nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.ReLU(),
                nn.Linear(d_ff, d_model),
            )

    def forward(self,x):
        return self.net(x)

class Residual(nn.Module):
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.dropout   = nn.Dropout(dropout)

    def forward(self, x, sublayer):
        return self.layer_norm(x + self.dropout(sublayer(x)))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = FeedForward(d_model, d_ff)
        self.residual_1 = Residual(d_model)
        self.residual_2 = Residual(d_model)

    def forward(self, x, src_mask):
        do_self_attn = self.residual_1(x, lambda x: self.self_attn(x, x, src_mask)[0])
        do_feed_forward = self.residual_2(do_self_attn, self.feed_forward)
        return do_feed_forward


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, dropout= 0.1):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.cross_attn = MultiHeadAttention(d_model, n_heads)
        self.feed_forward = FeedForward(d_model, d_ff)

        self.residual_1 = Residual(d_model)
        self.residual_2 = Residual(d_model) 
        self.residual_3 = Residual(d_model)


    def forward(self, x_q, x_kv, src_mask, tgt_mask):
        do_self_attn = self.residual_1(x_q, lambda x_q: self.self_attn(x_q, x_q, tgt_mask)[0])
        do_cross_attn = self.residual_2(do_self_attn, lambda do_self_attn: self.cross_attn(do_self_attn, x_kv, src_mask)[0])
        do_feed_forward = self.residual_3(do_cross_attn, self.feed_forward)
        return do_feed_forward

def make_pad_mask(ids, pad_id=0):
    return (ids != pad_id)[:, None, None, :]

def make_causal_mask(T, device=None):
    return torch.tril(torch.ones(T, T, dtype=torch.bool, device=device))[None, None]


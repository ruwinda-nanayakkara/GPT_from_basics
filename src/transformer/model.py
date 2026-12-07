import math
import torch.nn as nn

from transformer.layers import EncoderLayer, DecoderLayer, PositionalEncoding, make_pad_mask, make_causal_mask

class Encoder(nn.Module):
    def __init__(self, d_model, n_layers, n_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList(
                [EncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
            )
    def forward(self, x, src_mask):
        for layer in self.layers:
            x = layer(x, src_mask)
        
        return x


class Decoder(nn.Module):
    def __init__(self, d_model, n_layers, n_heads, d_ff, dropout):
        super().__init__()
        self.layers = nn.ModuleList( 
                        [DecoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)]
                    )

    def forward(self, x, x_kv, src_mask, tgt_mask):
        for layer in self.layers:
            x = layer(x, x_kv, src_mask, tgt_mask)
        return x


class Transformer(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_heads=8, d_ff=2048, n_layers=6,
                 dropout=0.1, max_len=512, pad_id=0):
        super().__init__()
        self.d_model = d_model
        self.pad_id = pad_id

        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model, max_len, dropout)
        self.encoder = Encoder(d_model, n_layers, n_heads, d_ff, dropout)
        self.decoder = Decoder(d_model, n_layers, n_heads, d_ff, dropout)
        self.out = nn.Linear(d_model, vocab_size, bias=False)
        self.out.weight = self.embed.weight

        self._init_weights()

    def _init_weights(self):
        for p in self.parameters(): # Leave bisaes and LayerNorm alone
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        nn.init.normal_(self.embed.weight, mean=0.0, std=self.d_model ** -0.5)

    def encode(self, src, src_mask):
        x = self.pos_enc(self.embed(src) * math.sqrt(self.d_model))
        return self.encoder(x, src_mask)

    def decode(self, tgt, memory, src_mask, tgt_mask):
        x = self.pos_enc(self.embed(tgt) * math.sqrt(self.d_model))
        x = self.decoder(x, memory, src_mask, tgt_mask)
        return self.out(x)

    def forward(self, src, tgt):
        src_mask = make_pad_mask(src, self.pad_id)
        tgt_mask = make_pad_mask(tgt, self.pad_id) & make_causal_mask(tgt.size(1), tgt.device)
        memory = self.encode(src, src_mask)
        return self.decode(tgt, memory, src_mask, tgt_mask)








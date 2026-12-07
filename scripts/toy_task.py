import torch
import torch.nn.functional as F
from transformer.model import Transformer

PAD, BOS, EOS, = 0, 1, 2
V = 20

def make_batch(B=64, L=10, device="cuda"):
    seq = torch.randint(3, V, (B, L), device=device)
    src = seq
    rev = seq.flip(1)
    bos = torch.full((B, 1), BOS, device=device)
    eos = torch.full((B, 1), EOS, device=device)
    tgt = torch.cat([bos, rev, eos], dim=1)      # [<bos>, reversed..., <eos>]
    return src, tgt


model = Transformer(vocab_size=V, d_model=128, n_heads=4, n_layers=2, d_ff=512, dropout=0.1).to("cuda")
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

for epoch in range(100):
    model.train()
    src, tgt = make_batch()
    tgt_in = tgt[:,:-1].to("cuda")
    tgt_out = tgt[:,1:].to("cuda")
    logits  = model(src, tgt_in)
    loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_out.reshape(-1))

    opt.zero_grad()
    loss.backward()
    opt.step()

    print(epoch, loss.item())
    

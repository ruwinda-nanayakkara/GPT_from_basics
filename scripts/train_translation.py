import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer

from transformer.model import Transformer
from transformer.data import make_loader
from transformer.train_util import evaluate, noam_lambda, seq2seq_loss


@dataclass
class Config:
    data_dir: str = "data"
    out_dir: str = "checkpoints/base"
    # model: the paper's base configuration
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 6
    d_ff: int = 2048
    dropout: float = 0.1
    # batching
    max_tokens: int = 5000          # per micro-batch: set from Exercise 3
    accum_steps: int = 4            # max_tokens * accum_steps ≈ 25k
    # optimisation
    warmup: int = 4000
    max_steps: int = 100_000
    label_smoothing: float = 0.1
    clip: float = 1.0
    # bookkeeping
    log_every: int = 100
    eval_every: int = 1000
    save_every: int = 5000


def main():
    cfg = Config()
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    device = "cuda"
    out = Path(cfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(f"{cfg.data_dir}/tokenizer.json")
    pad_id = tok.token_to_id("<pad>")
    train_dl = make_loader(f"{cfg.data_dir}/train.npz", tok, cfg.max_tokens, shuffle=True)
    val_dl = make_loader(f"{cfg.data_dir}/validation.npz", tok, cfg.max_tokens, shuffle=False)

    model = Transformer(
        tok.get_vocab_size(), d_model=cfg.d_model, n_heads=cfg.n_heads,
        n_layers=cfg.n_layers, d_ff=cfg.d_ff, dropout=cfg.dropout, pad_id=pad_id,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, noam_lambda(cfg.d_model, cfg.warmup))
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")

    # ---- resume if a checkpoint exists ----
    step, best_val = 0, float("inf")
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=device)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        step, best_val = ck["step"], ck["best_val"]
        print(f"resumed from step {step}")

    def save(path):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "step": step,
                    "best_val": best_val, "cfg": asdict(cfg)}, path)

    log = open(out / "log.csv", "a")
    if step == 0:
        log.write("step,train_loss,lr,grad_norm,tok_per_s,val_loss,val_ppl\n")

    model.train()
    micro, tokens, t0 = 0, 0, time.time()
    while step < cfg.max_steps:
        for src, tgt in train_dl:
            tokens += (tgt[:, 1:] != pad_id).sum().item()      # counted on CPU: no GPU sync
            src = src.to(device, non_blocking=True)
            tgt = tgt.to(device, non_blocking=True)
            tgt_in, tgt_out = tgt[:, :-1], tgt[:, 1:]

            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(src, tgt_in)
                loss = seq2seq_loss(logits, tgt_out, pad_id, cfg.label_smoothing)
            (loss / cfg.accum_steps).backward()

            micro += 1
            if micro % cfg.accum_steps != 0:
                continue                                         # keep accumulating

            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1

            if step % cfg.log_every == 0:
                dt = time.time() - t0
                lr = sched.get_last_lr()[0]
                print(f"step {step:6d} | loss {loss.item():.3f} | lr {lr:.2e} "
                      f"| gnorm {grad_norm:.2f} | {tokens / dt:,.0f} tok/s")
                val_cols = ",".join([""] * 2)
                if step % cfg.eval_every == 0:
                    val_loss, val_ppl = evaluate(model, val_dl, pad_id, device)
                    print(f"           val loss {val_loss:.3f} | ppl {val_ppl:.1f}")
                    val_cols = f"{val_loss:.4f},{val_ppl:.2f}"
                    if val_loss < best_val:
                        best_val = val_loss
                        save(out / "best.pt")
                log.write(f"{step},{loss.item():.4f},{lr:.3e},{grad_norm:.3f},"
                          f"{tokens / dt:.0f},{val_cols}\n")
                log.flush()
                tokens, t0 = 0, time.time()

            if step % cfg.save_every == 0:
                save(last)
            if step >= cfg.max_steps:
                break

    save(last)
    print("done")


if __name__ == "__main__":
    main()

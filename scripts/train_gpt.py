"""Train a small GPT on TinyStories."""
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from tokenizers import Tokenizer

from transformer.gpt import GPT, GPTConfig
from transformer.gpt_data import TokenStream


@dataclass
class TrainConfig:
    data_dir: str = "data/tinystories"
    out_dir: str = "checkpoints/gpt"
    batch_size: int = 32          # sequences per micro-batch
    grad_accum: int = 2           # 32 * 2 * 512 = 32,768 tokens per optimizer step
    epochs: float = 1.0
    max_lr: float = 1e-3
    min_lr: float = 1e-4
    warmup_steps: int = 500
    weight_decay: float = 0.1
    clip: float = 1.0
    compile: bool = True
    log_every: int = 50
    eval_every: int = 500         # must be a multiple of log_every
    eval_batches: int = 50
    save_every: int = 1000
    sample_prompt: str = "Once upon a time"


def lr_at(step, cfg, max_steps):
    if step < cfg.warmup_steps:
        return cfg.max_lr * (step + 1) / cfg.warmup_steps
    progress = min(1.0, (step - cfg.warmup_steps) / max(1, max_steps - cfg.warmup_steps))
    return cfg.min_lr + 0.5 * (cfg.max_lr - cfg.min_lr) * (1 + math.cos(math.pi * progress))


def make_optimizer(model, cfg):
    params = list(model.named_parameters())
    groups = [
        {"params": [p for _, p in params if p.dim() >= 2], "weight_decay": cfg.weight_decay},
        {"params": [p for _, p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=cfg.max_lr, betas=(0.9, 0.95), fused=True)


@torch.no_grad()
def estimate_loss(model, stream, cfg):
    """Average loss over random batches: an estimate, not a full pass."""
    model.eval()
    total = 0.0
    for _ in range(cfg.eval_batches):
        x, y = stream.batch(cfg.batch_size)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            _, loss, _ = model(x, y)
        total += loss.item()
    model.train()
    return total / cfg.eval_batches


def sample(raw_model, tok, prompt, max_new=150):
    raw_model.eval()
    idx = torch.tensor([tok.encode(prompt).ids], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = raw_model.generate(idx, max_new, temperature=0.8, top_k=50,
                                 eot_id=tok.token_to_id("<|endoftext|>"))
    raw_model.train()
    return tok.decode(out[0].tolist())


def main():
    tcfg = TrainConfig()
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("high")
    out = Path(tcfg.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(f"{tcfg.data_dir}/tokenizer.json")
    mcfg = GPTConfig(vocab_size=tok.get_vocab_size())
    train = TokenStream(f"{tcfg.data_dir}/train.bin", mcfg.ctx)
    val = TokenStream(f"{tcfg.data_dir}/valid.bin", mcfg.ctx)

    tokens_per_step = tcfg.batch_size * tcfg.grad_accum * mcfg.ctx
    max_steps = int(tcfg.epochs * len(train) / tokens_per_step)
    print(f"{len(train):,} train tokens | {tokens_per_step:,} tokens/step | {max_steps:,} steps")

    raw_model = GPT(mcfg).cuda()
    print(f"parameters: {sum(p.numel() for p in raw_model.parameters()):,}")
    opt = make_optimizer(raw_model, tcfg)

    step, best_val = 0, float("inf")
    last = out / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location="cuda")
        raw_model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, best_val = ck["step"], ck["best_val"]
        print(f"resumed at step {step}")

    model = torch.compile(raw_model) if tcfg.compile else raw_model

    def save(path):
        torch.save({"model": raw_model.state_dict(), "opt": opt.state_dict(),
                    "step": step, "best_val": best_val,
                    "model_cfg": asdict(mcfg), "train_cfg": asdict(tcfg)}, path)

    log = open(out / "log.csv", "a")
    if step == 0:
        log.write("step,loss,val_loss,lr,grad_norm,tok_per_s\n")

    model.train()
    t0 = time.time()
    while step < max_steps:
        lr = lr_at(step, tcfg, max_steps)
        for g in opt.param_groups:                 # we set the LR by hand: no scheduler object
            g["lr"] = lr

        for _ in range(tcfg.grad_accum):
            x, y = train.batch(tcfg.batch_size)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                _, loss, _ = model(x, y)
            (loss / tcfg.grad_accum).backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(raw_model.parameters(), tcfg.clip)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % tcfg.log_every == 0:
            torch.cuda.synchronize()
            tps = tcfg.log_every * tokens_per_step / (time.time() - t0)
            print(f"step {step:6d}/{max_steps} | loss {loss.item():.3f} | lr {lr:.2e} "
                  f"| gnorm {grad_norm:.2f} | {tps:,.0f} tok/s")
            val_col = ""
            if step % tcfg.eval_every == 0:
                v = estimate_loss(model, val, tcfg)
                val_col = f"{v:.4f}"
                print(f"  val loss {v:.3f}\n  sample: {sample(raw_model, tok, tcfg.sample_prompt)}\n")
                if v < best_val:
                    best_val = v
                    save(out / "best.pt")
            log.write(f"{step},{loss.item():.4f},{val_col},{lr:.3e},{grad_norm:.3f},{tps:.0f}\n")
            log.flush()
            t0 = time.time()

        if step % tcfg.save_every == 0:
            save(last)

    save(last)
    print("done")


if __name__ == "__main__":
    main()

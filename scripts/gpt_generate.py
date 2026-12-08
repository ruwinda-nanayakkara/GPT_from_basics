"""Generate stories from a trained GPT checkpoint."""
import argparse
import time

import torch
from tokenizers import Tokenizer

from transformer.gpt import GPT, GPTConfig


def main():
    p = argparse.ArgumentParser()
    p.add_argument("prompt", nargs="?", default="Once upon a time")
    p.add_argument("--ckpt", default="checkpoints/gpt/best.pt")
    p.add_argument("--tokenizer", default="data/tinystories/tokenizer.json")
    p.add_argument("--max-new", type=int, default=300)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=None)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--n", type=int, default=1, help="number of samples")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()
    if args.seed is not None:
        torch.manual_seed(args.seed)

    tok = Tokenizer.from_file(args.tokenizer)
    eot = tok.token_to_id("<|endoftext|>")
    ck = torch.load(args.ckpt, map_location="cuda")
    model = GPT(GPTConfig(**ck["model_cfg"])).cuda()
    model.load_state_dict(ck["model"])
    model.eval()

    idx = torch.tensor([tok.encode(args.prompt).ids] * args.n, device="cuda")   # n copies of the prompt
    t0 = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        out = model.generate(idx, args.max_new, args.temperature,
                             args.top_k, args.top_p, eot_id=eot)
    torch.cuda.synchronize()
    dt = time.time() - t0

    for i in range(args.n):
        ids = out[i].tolist()
        if eot in ids:
            ids = ids[: ids.index(eot)]           # each sample can end at a different point
        print(f"\n=== sample {i + 1} ===\n{tok.decode(ids)}")
    new_tokens = (out.size(1) - idx.size(1)) * args.n
    print(f"\n{new_tokens} tokens in {dt:.2f} s ({new_tokens / dt:,.0f} tok/s)")


if __name__ == "__main__":
    main()

"""TinyStories V2 (GPT-4) -> byte-level BPE -> uint16 token streams in data/tinystories/."""
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

OUT = Path("data/tinystories")
VOCAB_SIZE = 8192
EOT = "<|endoftext|>"


def load_stories(split):
    path = hf_hub_download("roneneldan/TinyStories",
                           f"TinyStoriesV2-GPT4-{split}.txt", repo_type="dataset")
    text = Path(path).read_text(encoding="utf-8", errors="ignore")
    stories = []
    for s in text.split(EOT):
        s = s.strip().encode("ascii", "ignore").decode("ascii")   # drop non-ASCII junk
        if s:
            stories.append(s)
    return stories


def train_tokenizer(stories):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE,
        special_tokens=[EOT],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),   # all 256 bytes
    )
    tok.train_from_iterator(stories, trainer=trainer, length=len(stories))
    return tok


def encode(tok, stories, eot_id, batch_size=10_000):
    chunks = []
    for i in range(0, len(stories), batch_size):
        ids = []
        for enc in tok.encode_batch(stories[i: i + batch_size]):
            ids.extend(enc.ids)
            ids.append(eot_id)                     # separator after every story
        chunks.append(np.array(ids, dtype=np.uint16))
    return np.concatenate(chunks)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, valid = load_stories("train"), load_stories("valid")
    print(f"stories: train {len(train):,}, valid {len(valid):,}")

    tok = train_tokenizer(train)
    tok.save(str(OUT / "tokenizer.json"))
    eot_id = tok.token_to_id(EOT)

    for name, stories in [("train", train), ("valid", valid)]:
        arr = encode(tok, stories, eot_id)
        arr.tofile(OUT / f"{name}.bin")            # raw uint16, no header
        print(f"{name}: {len(arr):,} tokens, {len(arr) / len(stories):.0f} per story")


if __name__ == "__main__":
    main()

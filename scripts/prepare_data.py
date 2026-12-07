"""Download WMT14 en-de, train a shared BPE tokenizer, encode everything, save to data/."""
import itertools
from pathlib import Path

import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers

DATA = Path("data")
VOCAB_SIZE = 37_000
MAX_LEN = 128                    # train-set filter, tokens per side (before BOS/EOS)
TOKENIZER_SAMPLE = 1_000_000     # pairs used to learn the BPE merges
SPECIALS = ["<pad>", "<unk>", "<bos>", "<eos>"]


def iter_pairs(split, batch_size=10_000):
    """Yield (en, de) strings without loading the whole split into Python objects."""
    for batch in split.iter(batch_size=batch_size):
        for t in batch["translation"]:
            yield t["en"], t["de"]


def train_tokenizer(train_split):
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.Metaspace()
    tok.decoder = decoders.Metaspace()
    trainer = trainers.BpeTrainer(
        vocab_size=VOCAB_SIZE, special_tokens=SPECIALS, min_frequency=2
    )
    n = min(TOKENIZER_SAMPLE, len(train_split))
    sample = train_split.shuffle(seed=0).select(range(n))
    texts = (s for en, de in iter_pairs(sample) for s in (en, de))   # both languages
    tok.train_from_iterator(texts, trainer=trainer, length=2 * n)
    return tok


def encode_split(tok, split, max_len=None, batch_size=10_000):
    """Tokenize a split into flat uint16 arrays + int64 offsets, per side."""
    src_chunks, tgt_chunks, src_lens, tgt_lens = [], [], [], []
    total = 0
    for batch in split.iter(batch_size=batch_size):
        en = [t["en"] for t in batch["translation"]]
        de = [t["de"] for t in batch["translation"]]
        en_ids = [e.ids for e in tok.encode_batch(en)]
        de_ids = [e.ids for e in tok.encode_batch(de)]
        total += len(en_ids)

        keep = [
            (s, t) for s, t in zip(en_ids, de_ids)
            if len(s) > 0 and len(t) > 0
            and (max_len is None or (len(s) <= max_len and len(t) <= max_len))
        ]
        # convert each batch to numpy right away, so Python lists never pile up
        src_lens.append(np.array([len(s) for s, _ in keep], dtype=np.int64))
        tgt_lens.append(np.array([len(t) for _, t in keep], dtype=np.int64))
        src_chunks.append(np.fromiter(itertools.chain.from_iterable(s for s, _ in keep), dtype=np.uint16))
        tgt_chunks.append(np.fromiter(itertools.chain.from_iterable(t for _, t in keep), dtype=np.uint16))

    def pack(chunks, lens):
        lens = np.concatenate(lens)
        offsets = np.zeros(len(lens) + 1, dtype=np.int64)
        np.cumsum(lens, out=offsets[1:])
        return np.concatenate(chunks), offsets

    src_flat, src_off = pack(src_chunks, src_lens)
    tgt_flat, tgt_off = pack(tgt_chunks, tgt_lens)
    return src_flat, src_off, tgt_flat, tgt_off, total


def main():
    DATA.mkdir(exist_ok=True)
    ds = load_dataset("wmt/wmt14", "de-en")

    print("training tokenizer...")
    tok = train_tokenizer(ds["train"])
    tok.save(str(DATA / "tokenizer.json"))
    print("vocab size:", tok.get_vocab_size())

    for name, max_len in [("train", MAX_LEN), ("validation", None), ("test", None)]:
        print(f"encoding {name}...")
        src_flat, src_off, tgt_flat, tgt_off, total = encode_split(tok, ds[name], max_len)
        np.savez(DATA / f"{name}.npz",
                 src_flat=src_flat, src_off=src_off, tgt_flat=tgt_flat, tgt_off=tgt_off)
        kept = len(src_off) - 1
        print(f"  kept {kept:,} / {total:,} pairs ({kept / total:.1%}), "
              f"{len(src_flat) + len(tgt_flat):,} tokens")


if __name__ == "__main__":
    main()

from functools import partial

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset, Sampler


class TranslationDataset(Dataset):
    """Reads the flat arrays from prepare_data.py; adds <bos>/<eos>."""

    def __init__(self, path, bos_id, eos_id):
        d = np.load(path)
        self.src_flat, self.src_off = d["src_flat"], d["src_off"]
        self.tgt_flat, self.tgt_off = d["tgt_flat"], d["tgt_off"]
        self.bos, self.eos = bos_id, eos_id

    def __len__(self):
        return len(self.src_off) - 1

    @staticmethod
    def _slice(flat, off, i):
        return torch.from_numpy(flat[off[i]: off[i + 1]].astype(np.int64))

    def __getitem__(self, i):
        src = self._slice(self.src_flat, self.src_off, i)
        tgt = self._slice(self.tgt_flat, self.tgt_off, i)
        src = torch.cat([src, torch.tensor([self.eos])])                           # x ... <eos>
        tgt = torch.cat([torch.tensor([self.bos]), tgt, torch.tensor([self.eos])])  # <bos> y ... <eos>
        return src, tgt

    def lengths(self):
        """Batching cost per example: the longer side, including the special tokens."""
        return np.maximum(np.diff(self.src_off) + 1, np.diff(self.tgt_off) + 2)


class TokenBatchSampler(Sampler):
    """Yields lists of indices; each batch has B * T_max <= max_tokens."""

    def __init__(self, lengths, max_tokens, shuffle=True, seed=0):
        self.lengths = np.asarray(lengths)
        self.max_tokens = max_tokens
        self.shuffle = shuffle
        self.seed = seed
        self.epoch = 0

    def _make_batches(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        noise = rng.random(len(self.lengths)) if self.shuffle else 0.0
        order = np.argsort(self.lengths + noise, kind="stable")   # short -> long, random among equal lengths

        batches, cur = [], []
        for i in order:
            L = self.lengths[i]                  # sorted, so L is the max so far in this batch
            if cur and L * (len(cur) + 1) > self.max_tokens:
                batches.append(cur)
                cur = []
            cur.append(int(i))
        if cur:
            batches.append(cur)

        if self.shuffle:
            rng.shuffle(batches)                 # don't train all-short then all-long
        return batches

    def __iter__(self):
        batches = self._make_batches()
        self.epoch += 1                          # different grouping next epoch
        return iter(batches)

    def __len__(self):
        return len(self._make_batches())


def collate(batch, pad_id):
    src, tgt = zip(*batch)
    src = pad_sequence(src, batch_first=True, padding_value=pad_id)   # (B, T_src)
    tgt = pad_sequence(tgt, batch_first=True, padding_value=pad_id)   # (B, T_tgt)
    return src, tgt


def make_loader(path, tokenizer, max_tokens, shuffle, num_workers=2):
    pad_id = tokenizer.token_to_id("<pad>")
    bos_id = tokenizer.token_to_id("<bos>")
    eos_id = tokenizer.token_to_id("<eos>")
    ds = TranslationDataset(path, bos_id, eos_id)
    sampler = TokenBatchSampler(ds.lengths(), max_tokens, shuffle)
    return DataLoader(
        ds,
        batch_sampler=sampler,
        collate_fn=partial(collate, pad_id=pad_id),
        num_workers=num_workers,
        pin_memory=True,
    )

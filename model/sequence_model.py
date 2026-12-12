"""Self-supervised card-sequence embeddings: a miniature "transaction foundation model".

A causal GRU reads each card's transactions in time order and is trained, without labels, to
predict the *next* transaction (log amount, log time gap, product code). Its hidden state after a
transaction summarises the card's behaviour up to and including that transaction, and is exported
as seq_0..seq_{H-1} features for the tree model.

Leakage rules:
  * pretraining uses training-period transactions only (no validation/test data, not even unlabelled);
  * the GRU is causal, so a transaction's embedding depends only on itself and earlier transactions.

    python -m model.sequence_model        # writes artifacts/seq_embeddings.parquet
"""

import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence, pad_sequence

from model.common import ARTIFACTS, load_model_input

HIDDEN = 32
CHUNK = 128          # training subsequence length
EPOCHS = 4
BATCH = 256
SEED = 42
PRODUCTS = ["W", "C", "R", "H", "S"]
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def token_features(df: pd.DataFrame) -> np.ndarray:
    """Per-transaction input vector. Only raw, interpretable fields (no engineered aggregates)."""
    gap = df.groupby("card_id")["transaction_dt"].diff().fillna(-1).to_numpy()
    hour = df["hour_of_day"].to_numpy()
    feats = [
        np.log1p(df["amount"].to_numpy()),
        df["amt_cents"].fillna(0).to_numpy(),
        np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
        np.where(gap < 0, 0, np.log1p(np.maximum(gap, 0))), (gap < 0).astype(float),  # first txn flag
        df["has_identity"].to_numpy(),
        (df["device_type"] == "mobile").to_numpy(),
        np.log1p(df["c1"].fillna(0).clip(lower=0).to_numpy()),
        np.log1p(df["c13"].fillna(0).clip(lower=0).to_numpy()),
    ] + [(df["product_cd"] == p).to_numpy() for p in PRODUCTS]
    X = np.stack(feats, axis=1).astype("float32")
    return X


class SeqModel(nn.Module):
    def __init__(self, n_in):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(n_in, 64), nn.GELU())
        self.gru = nn.GRU(64, HIDDEN, batch_first=True)
        self.head_num = nn.Linear(HIDDEN, 2)            # next log amount, next log gap
        self.head_prod = nn.Linear(HIDDEN, len(PRODUCTS))

    def forward(self, x, lengths):
        packed = pack_padded_sequence(self.inp(x), lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        h, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        return h


def card_sequences(card_ids: np.ndarray) -> list[np.ndarray]:
    """Row indices for each card, in time order (input must already be sorted by card, time)."""
    starts = np.flatnonzero(np.r_[True, card_ids[1:] != card_ids[:-1]])
    return np.split(np.arange(len(card_ids)), starts[1:])


def main():
    t0 = time.time()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    df = load_model_input().sort_values(["card_id", "transaction_dt", "transaction_id"]).reset_index(drop=True)
    X = token_features(df)
    is_train = (df["split"] == "train").to_numpy()
    mu, sd = X[is_train].mean(0), X[is_train].std(0) + 1e-6
    Xn = torch.tensor((X - mu) / sd)

    # Targets for next-transaction prediction (standardised log amount and log gap of t+1).
    seqs = card_sequences(df["card_id"].to_numpy())
    print(f"{len(df):,} transactions, {len(seqs):,} cards, device={DEVICE}", flush=True)

    # --- pretraining chunks: training-period transactions only, cards with >= 2 transactions ---
    chunks = []
    for idx in seqs:
        idx = idx[is_train[idx]]
        for s in range(0, len(idx) - 1, CHUNK):
            c = idx[s:s + CHUNK + 1]
            if len(c) >= 2:
                chunks.append(c)
    print(f"pretraining on {len(chunks):,} chunks", flush=True)

    model = SeqModel(X.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    prod_idx = torch.tensor(np.argmax(X[:, -len(PRODUCTS):], axis=1))
    for epoch in range(EPOCHS):
        order = rng.permutation(len(chunks))
        total, n = 0.0, 0
        model.train()
        for b in range(0, len(order), BATCH):
            batch = [chunks[i] for i in order[b:b + BATCH]]
            inputs = [Xn[c[:-1]] for c in batch]
            lengths = torch.tensor([len(c) - 1 for c in batch])
            x = pad_sequence(inputs, batch_first=True).to(DEVICE)
            tgt_num = pad_sequence([Xn[c[1:]][:, [0, 4]] for c in batch], batch_first=True).to(DEVICE)
            tgt_prod = pad_sequence([prod_idx[c[1:]] for c in batch], batch_first=True).to(DEVICE)
            mask = (torch.arange(x.shape[1])[None, :] < lengths[:, None]).to(DEVICE)
            h = model(x, lengths)
            loss_num = ((model.head_num(h) - tgt_num) ** 2).mean(-1)
            loss_prod = nn.functional.cross_entropy(
                model.head_prod(h).transpose(1, 2), tgt_prod, reduction="none")
            loss = ((loss_num + loss_prod) * mask).sum() / mask.sum()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total, n = total + loss.item(), n + 1
        print(f"epoch {epoch + 1}/{EPOCHS} loss={total / n:.4f} ({time.time() - t0:.0f}s)", flush=True)

    # --- embed every transaction with the causal GRU over its card's full history ---
    model.eval()
    emb = np.zeros((len(df), HIDDEN), dtype="float32")
    by_len = sorted(seqs, key=len)
    with torch.no_grad():
        for b in range(0, len(by_len), 1024):
            batch = by_len[b:b + 1024]
            lengths = torch.tensor([len(c) for c in batch])
            x = pad_sequence([Xn[c] for c in batch], batch_first=True).to(DEVICE)
            h = model(x, lengths).cpu().numpy()
            for i, c in enumerate(batch):
                emb[c] = h[i, :len(c)]

    out = pd.DataFrame(emb, columns=[f"seq_{i}" for i in range(HIDDEN)])
    out.insert(0, "transaction_id", df["transaction_id"].to_numpy())
    ARTIFACTS.mkdir(exist_ok=True)
    out.to_parquet(ARTIFACTS / "seq_embeddings.parquet", index=False)
    torch.save(model.state_dict(), ARTIFACTS / "seq_model.pt")
    print(f"wrote {len(out):,} embeddings in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

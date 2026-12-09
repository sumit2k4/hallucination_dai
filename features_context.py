"""
Discourse-context features (S5, component C4).

Hallucinations in long-form generation are not independent across sentences:
once a model has fabricated a detail, subsequent sentences tend to elaborate on
it, and the probability of fabrication grows with distance from the prompt.
v3 therefore lets the fusion model see, for every sentence,

    rel_pos          relative position in the passage (0 = first sentence)
    sent_len         length in words
    ctx_prev_*       consistency / atomic score of the previous sentence
    ctx_next_*       ... of the next sentence
    ctx_pass_*       mean score of the *other* sentences in the passage

These are computed only from the unsupervised signals (never from labels), so
they introduce no leakage; sentences of one passage always stay in one CV fold.
"""
from __future__ import annotations
import numpy as np


def add_discourse_features(df, base_cols=("selfcheck_nli", "atomic_unsupported")):
    df = df.sort_values(["passage_id", "sent_idx"]).reset_index(drop=True).copy()
    df["sent_len"] = df["sentence"].str.split().str.len().astype(float)
    n = df.groupby("passage_id")["sent_idx"].transform("count")
    df["rel_pos"] = np.where(n > 1, df["sent_idx"] / (n - 1).clip(lower=1), 0.0)
    for col, tag in zip(base_cols, ("nli", "atomic")):
        if col not in df.columns:
            continue
        g = df.groupby("passage_id")[col]
        prev = g.shift(1); nxt = g.shift(-1)
        df[f"ctx_prev_{tag}"] = prev.fillna(df[col])
        df[f"ctx_next_{tag}"] = nxt.fillna(df[col])
        tot = g.transform("sum")
        df[f"ctx_pass_{tag}"] = np.where(n > 1, (tot - df[col]) / (n - 1).clip(lower=1), df[col])
    return df

"""
Degraded-evidence regimes for the grounding signals (S2-S4) on WikiBio-GPT3.

The default configuration retrieves from the gold Wikipedia biography of the
passage subject, an idealised setting.  This script re-computes the grounding
signals under three harder evidence conditions and re-fits the fusion:

  pool       retrieval over ONE index that pools the chunks of all 238
             biographies (noisy: the retriever must find the right person
             among thousands of distractor chunks)
  half       own biography with a seeded random 50% of its text removed
             (incomplete evidence)
  pool_half  both degradations together
  pool_nodc  'pool' without claim decontextualisation (C1), to measure how
             much subject resolution matters when evidence is open-corpus

    python evidence_noise.py            # all regimes (checkpointed per passage)
    python evidence_noise.py --eval     # only re-fit / report from caches

Writes outputs/evidence_noise.csv.
"""
from __future__ import annotations
import os, sys, argparse
import numpy as np
import pandas as pd
import faiss
from sentence_transformers import SentenceTransformer

import config
from checkpoint import resumable_by_passage
from context import retrieval_query, decontextualize
from data_loader import load_sentence_table
from signals_retrieval import (NLIScorer, _chunk, soft_aggregate, NEUTRAL_ROW,
                               compute_retrieval_signals)
from signals_atomic import decompose_rule_based, entity_stats, compute_atomic_signals
from features_context import add_discourse_features
from fusion import repeated_oof
from metrics import sentence_level

SIG = os.path.join(config.CACHE_DIR, "signals_wikibio.parquet")
BASE_COLS = ["passage_id", "sent_idx", "sentence", "annotation", "label", "major", "subject"]
RET_COLS = list(NEUTRAL_ROW)
ATOM_COLS = ["atomic_unsupported", "atomic_max_unsup", "atomic_n", "kg_entity_mismatch", "n_entities"]


def halve_text(text, pid, frac=0.5):
    """Remove a seeded random fraction of the 20-word blocks of a biography."""
    toks = text.split()
    step = max(1, config.CHUNK_WORDS // 2)
    blocks = [toks[i:i + step] for i in range(0, len(toks), step)]
    if not blocks:
        return text
    rng = np.random.default_rng(1000 + int(pid))
    keep = rng.random(len(blocks)) >= frac
    if not keep.any():
        keep[rng.integers(len(blocks))] = True
    return " ".join(" ".join(b) for b, k in zip(blocks, keep) if k)


class PooledIndex:
    """One dense index over the chunks of every biography."""
    def __init__(self, encoder, evidence):
        self.chunks, self.owner = [], []
        for pid, ev in evidence.items():
            for c in _chunk(ev.get("wiki", "") or ""):
                if c.strip():
                    self.chunks.append(c); self.owner.append(int(pid))
        self.owner = np.asarray(self.owner)
        emb = encoder.encode(self.chunks, batch_size=128, convert_to_numpy=True,
                             normalize_embeddings=True, show_progress_bar=False)
        self.index = faiss.IndexFlatIP(emb.shape[1]); self.index.add(emb.astype(np.float32))
        self.encoder = encoder
        print(f"[pool] {len(self.chunks)} chunks from {len(evidence)} biographies")

    def search(self, queries, k):
        q = self.encoder.encode(queries, convert_to_numpy=True, normalize_embeddings=True).astype(np.float32)
        return self.index.search(q, k)


def pooled_signals(df, evidence, stage):
    """S2, S3 and S4 computed against the pooled index (checkpointed per passage)."""
    def make_models():
        enc = SentenceTransformer(config.RETRIEVER_MODEL, device=str(config.DEVICE))
        return {"encoder": enc, "nli": NLIScorer(), "pool": PooledIndex(enc, evidence)}

    def compute_passage(pid, g, m):
        sents = g["sentence"].tolist(); subject = g["subject"].iloc[0]
        pool, k = m["pool"], config.RETRIEVAL_TOPK
        S, I = pool.search([retrieval_query(s, subject) for s in sents], k)
        rows, own, a_mean, a_max, a_n, kg, n_ent = [], [], [], [], [], [], []
        for si, sent in enumerate(sents):
            hyp = decontextualize(sent, subject)
            ev = [pool.chunks[j] for j in I[si]]
            e, n, c = m["nli"].score(ev, [hyp] * len(ev))
            rows.append(soft_aggregate(S[si], e, n, c))
            own.append(float((pool.owner[I[si]] == pid).mean()))
            km, ne = entity_stats(hyp, " ".join(ev)); kg.append(km); n_ent.append(ne)
            atoms = [decontextualize(a, subject) for a in decompose_rule_based(hyp)]
            a_n.append(len(atoms))
            Sa, Ia = pool.search([retrieval_query(a, subject) for a in atoms], k)
            unsup = []
            for ai, atom in enumerate(atoms):
                eva = [pool.chunks[j] for j in Ia[ai]]
                ea, na, ca = m["nli"].score(eva, [atom] * len(eva))
                unsup.append(0.5 * (1.0 - float(ea.max())) + 0.5 * float(ca.max()))
            a_mean.append(float(np.mean(unsup))); a_max.append(float(np.max(unsup)))
        for col in RET_COLS:
            g[col] = [r[col] for r in rows]
        g["ret_own_frac"] = own
        g["atomic_unsupported"] = a_mean; g["atomic_max_unsup"] = a_max; g["atomic_n"] = a_n
        g["kg_entity_mismatch"] = kg; g["n_entities"] = n_ent
        return g

    return resumable_by_passage(df, stage, make_models, compute_passage)


def compute_regime(base, evidence, regime):
    old = (config.CHECKPOINT_PREFIX, config.DECONTEXTUALIZE, config.RETRIEVAL_CORPUS)
    config.RETRIEVAL_CORPUS = "wiki"
    config.DECONTEXTUALIZE = not regime.endswith("_nodc")
    config.CHECKPOINT_PREFIX = f"noise_{regime}_"
    try:
        ev = evidence
        if "half" in regime:
            ev = {pid: dict(e, wiki=halve_text(e.get("wiki", "") or "", pid)) for pid, e in evidence.items()}
        if regime.startswith("pool"):
            return pooled_signals(base, ev, "grounding")
        r = compute_retrieval_signals(base, ev)
        a = compute_atomic_signals(base, ev)
        return r.merge(a[["passage_id", "sent_idx"] + ATOM_COLS], on=["passage_id", "sent_idx"])
    finally:
        config.CHECKPOINT_PREFIX, config.DECONTEXTUALIZE, config.RETRIEVAL_CORPUS = old


def evaluate(df, regime_df, label):
    new_cols = [c for c in RET_COLS + ATOM_COLS if c in regime_df.columns]
    d = df.drop(columns=[c for c in new_cols if c in df.columns])
    d = d.merge(regime_df[["passage_id", "sent_idx"] + new_cols + (["ret_own_frac"] if "ret_own_frac" in regime_df else [])],
                on=["passage_id", "sent_idx"])
    d = add_discourse_features(d)
    S = repeated_oof(d, config.FEATURE_COLUMNS, config.FUSION_MODEL)
    per = [sentence_level(d["label"], s) for s in S]
    row = {"Evidence regime": label,
           "Retrieval-NLI AUC-PR": sentence_level(d["label"], d["retrieval_contradiction"])["AUC-PR (NonFact)"],
           "Atomic-Fact AUC-PR": sentence_level(d["label"], d["atomic_unsupported"])["AUC-PR (NonFact)"],
           "Hybrid AUC-PR": np.mean([p["AUC-PR (NonFact)"] for p in per]),
           "Hybrid AUC-PR sd": np.std([p["AUC-PR (NonFact)"] for p in per]),
           "Hybrid AUROC": np.mean([p["AUROC"] for p in per]),
           "Hybrid AUROC sd": np.std([p["AUROC"] for p in per]),
           "Own-biography chunk share": d["ret_own_frac"].mean() if "ret_own_frac" in d else np.nan}
    print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()})
    return row


REGIMES = [("pool", "Pooled index over all 238 biographies (noisy)"),
           ("half", "Own biography, 50% of text removed (incomplete)"),
           ("pool_half", "Pooled index, 50% of every biography removed (noisy + incomplete)"),
           ("pool_nodc", "Pooled index without claim decontextualisation (C1 off)")]


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser(); ap.add_argument("--eval", action="store_true"); args = ap.parse_args()
    df = pd.read_parquet(SIG)
    _, evidence = load_sentence_table()
    base = df[BASE_COLS].copy()
    rows = []
    d0 = df.copy()
    S = repeated_oof(d0, config.FEATURE_COLUMNS, config.FUSION_MODEL)
    per = [sentence_level(d0["label"], s) for s in S]
    rows.append({"Evidence regime": "Gold biography of the subject (default)",
                 "Retrieval-NLI AUC-PR": sentence_level(d0["label"], d0["retrieval_contradiction"])["AUC-PR (NonFact)"],
                 "Atomic-Fact AUC-PR": sentence_level(d0["label"], d0["atomic_unsupported"])["AUC-PR (NonFact)"],
                 "Hybrid AUC-PR": np.mean([p["AUC-PR (NonFact)"] for p in per]),
                 "Hybrid AUC-PR sd": np.std([p["AUC-PR (NonFact)"] for p in per]),
                 "Hybrid AUROC": np.mean([p["AUROC"] for p in per]),
                 "Hybrid AUROC sd": np.std([p["AUROC"] for p in per]),
                 "Own-biography chunk share": 1.0})
    for regime, label in REGIMES:
        r = compute_regime(base, evidence, regime)
        r.to_parquet(os.path.join(config.CACHE_DIR, f"noise_{regime}.parquet"))
        rows.append(evaluate(df, r, label))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(os.path.join(config.OUT_DIR, "evidence_noise.csv"), index=False)
    print(out.to_string(index=False)); print("EVIDENCE NOISE DONE")


if __name__ == "__main__":
    main()

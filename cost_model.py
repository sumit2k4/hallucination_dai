"""
Measured per-stage latency on a fixed subset of WikiBio-GPT3 passages, and
token statistics needed for a complete cost model (response generation,
resampling, evidence indexing, verification).

    python cost_model.py            # times every encoder stage on 30 passages

Writes outputs/cost_measurements.json.  The accuracy-cost table of the paper
is assembled from these measurements by cost_accuracy.py (CPU only).
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

import config
from data_loader import load_sentence_table
from context import add_subjects, retrieval_query, decontextualize
from signals_consistency import BatchedSelfCheckNLI
from signals_retrieval import NLIScorer, _build_corpus, EvidenceIndex
from signals_atomic import decompose_rule_based, entity_stats

N_PASSAGES = 30


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    df, ev = load_sentence_table(); df = add_subjects(df, ev)
    pids = sorted(df["passage_id"].unique())
    rng = np.random.default_rng(0); sub = sorted(rng.choice(pids, N_PASSAGES, replace=False).tolist())

    # ---- token statistics over the whole benchmark (GPT-2 BPE via the RoBERTa tokenizer)
    tok = AutoTokenizer.from_pretrained("roberta-large")
    ntok = lambda t: len(tok.encode(t, add_special_tokens=False))
    resp_tok = [ntok(ev[p]["gpt3_text"]) for p in pids]
    samp_tok = [ntok(s) for p in pids for s in ev[p]["samples"]]
    wiki_tok = [ntok(ev[p]["wiki"]) for p in pids]
    n_sent = df.groupby("passage_id").size()
    stats = {"passages": len(pids), "sentences": int(len(df)), "sentences_per_passage": float(n_sent.mean()),
             "response_tokens_mean": float(np.mean(resp_tok)), "resample_tokens_mean": float(np.mean(samp_tok)),
             "wiki_tokens_mean": float(np.mean(wiki_tok)),
             "wiki_chunks_mean": float(np.mean([len(_build_corpus(ev[p])) for p in pids]))}

    enc = SentenceTransformer(config.RETRIEVER_MODEL, device=str(config.DEVICE))
    nli3 = NLIScorer(); nli2 = BatchedSelfCheckNLI()
    # warm-up
    nli3.score(["a b c"] * 4, ["a b"] * 4); nli2.matrix(["a b c"], ["a b c d"] * 4); enc.encode(["warm up"])

    t = {"index_build": 0.0, "retrieval_nli": 0.0, "atomic_entity": 0.0, "consistency_nli_20": 0.0}
    n_s = 0; n_pairs = 0
    for pid in sub:
        g = df[df["passage_id"] == pid]; sents = g["sentence"].tolist(); subject = g["subject"].iloc[0]
        n_s += len(sents)
        sync(); t0 = time.perf_counter()
        corpus = _build_corpus(ev[pid]); idx = EvidenceIndex(enc, corpus)
        sync(); t["index_build"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        S, I = idx.search([retrieval_query(s, subject) for s in sents], config.RETRIEVAL_TOPK)
        for si, s in enumerate(sents):
            evc = [corpus[j] for j in I[si]]
            nli3.score(evc, [decontextualize(s, subject)] * len(evc))
        sync(); t["retrieval_nli"] += time.perf_counter() - t0

        t0 = time.perf_counter()
        blob = " ".join(corpus)
        for s in sents:
            sd = decontextualize(s, subject); entity_stats(sd, blob)
            atoms = [decontextualize(a, subject) for a in decompose_rule_based(sd)]
            Sa, Ia = idx.search([retrieval_query(a, subject) for a in atoms], config.RETRIEVAL_TOPK)
            for ai, a in enumerate(atoms):
                eva = [corpus[j] for j in Ia[ai]]
                nli3.score(eva, [a] * len(eva))
        sync(); t["atomic_entity"] += time.perf_counter() - t0

        samples = ev[pid]["samples"][:20]
        t0 = time.perf_counter()
        nli2.matrix(sents, samples)
        sync(); t["consistency_nli_20"] += time.perf_counter() - t0
        n_pairs += len(sents) * len(samples)

    stats.update({"timed_passages": N_PASSAGES, "timed_sentences": n_s,
                  "sec_per_passage_index_build": t["index_build"] / N_PASSAGES,
                  "sec_per_sentence_retrieval_nli": t["retrieval_nli"] / n_s,
                  "sec_per_sentence_atomic_entity": t["atomic_entity"] / n_s,
                  "sec_per_pair_consistency_nli": t["consistency_nli_20"] / n_pairs,
                  "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"})
    json.dump(stats, open(os.path.join(config.OUT_DIR, "cost_measurements.json"), "w"), indent=2)
    print(json.dumps(stats, indent=2)); print("COST MEASUREMENTS DONE")


if __name__ == "__main__":
    main()

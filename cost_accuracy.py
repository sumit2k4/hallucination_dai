"""
Accuracy-cost trade-off across resampling budgets and detector configurations.

    python cost_accuracy.py

Combines the measured per-stage latency (outputs/cost_measurements.json, written by
cost_model.py) with detection accuracy for each configuration.  Cost is reported per
passage (mean number of sentences of the benchmark) and split into

  * resample generation   K generated passages, in generated tokens (model-independent)
                          and in seconds for a reference open generator on the same GPU
  * evidence indexing     chunking and dense indexing of the evidence document
  * verification          NLI / judge passes that score the sentences

Pruned-fusion configurations are evaluated with the same repeated grouped
cross-validation as the full model.  Writes outputs/cost_accuracy.csv.
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import pandas as pd

import config
from features_context import add_discourse_features
from fusion import repeated_oof
from metrics import sentence_level

SIG = os.path.join(config.CACHE_DIR, "signals_wikibio.parquet")


def with_k(df, k):
    """Recompute every K-dependent feature from the first k resamples."""
    d = df.copy()
    M = [np.asarray(m)[:k] for m in d["nli_matrix"]]
    d["selfcheck_nli"] = [float(np.mean(m)) for m in M]
    d["nli_std"] = [float(np.std(m)) for m in M]; d["nli_max"] = [float(np.max(m)) for m in M]
    d["nli_min"] = [float(np.min(m)) for m in M]; d["nli_frac"] = [float((m > 0.5).mean()) for m in M]
    p = np.clip(d["nli_frac"].to_numpy(), 1e-6, 1 - 1e-6)
    d["nli_entropy"] = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    return add_discourse_features(d)


def fused(d, feats):
    S = repeated_oof(d, [f for f in feats if f in d.columns], config.FUSION_MODEL)
    per = [sentence_level(d["label"], s) for s in S]
    return (float(np.mean([p["AUC-PR (NonFact)"] for p in per])), float(np.std([p["AUC-PR (NonFact)"] for p in per])),
            float(np.mean([p["AUROC"] for p in per])))


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    c = json.load(open(os.path.join(config.OUT_DIR, "cost_measurements.json")))
    df = pd.read_parquet(SIG)
    n = c["sentences_per_passage"]; T = c["resample_tokens_mean"]
    gen_tps = c.get("generation_tokens_per_sec")                      # reference open generator, optional
    judge_s = c.get("sec_per_prompt_judge")                           # Qwen2.5-3B judge, optional
    mc_s = c.get("sec_per_pair_minicheck")
    idx = c["sec_per_passage_index_build"]; s2 = c["sec_per_sentence_retrieval_nli"] * n
    s34 = c["sec_per_sentence_atomic_entity"] * n; pair = c["sec_per_pair_consistency_nli"]

    G = config.GROUPS
    no_resample = G["S2 Retrieval-NLI"] + G["S3 Atomic-fact"] + G["S4 Entity"] + ["rel_pos", "sent_len", "ctx_prev_atomic", "ctx_next_atomic", "ctx_pass_atomic"]
    s1s2 = G["S1 Consistency"] + G["S2 Retrieval-NLI"]
    rows = []

    def add(name, K, aucpr, sd, auroc, verify, index, judge_calls=0, note=""):
        gen_tok = K * T
        rows.append({"Configuration": name, "K": K, "AUC-PR (NonFact)": aucpr, "AUC-PR sd": sd, "AUROC": auroc,
                     "Generated tokens per passage": gen_tok,
                     "Resample generation (s)": (gen_tok / gen_tps) if gen_tps else np.nan,
                     "Evidence indexing (s)": index, "Verification (s)": verify,
                     "Judge LLM calls per passage": judge_calls,
                     "Total (s)": ((gen_tok / gen_tps) if gen_tps else 0.0) + index + verify, "Note": note})

    for k in (1, 5, 20):
        m = sentence_level(df["label"], df[f"selfcheck_nli_k{k}"])
        add("SelfCheck-NLI", k, m["AUC-PR (NonFact)"], 0.0, m["AUROC"], n * k * pair, 0.0)
    a, sd, r = fused(with_k(df, 20), no_resample)
    add("Hybrid, no resamples (S2-S5 without consistency)", 0, a, sd, r, s2 + s34, idx)
    a, sd, r = fused(with_k(df, 5), s1s2)
    add("Hybrid, pruned to S1+S2", 5, a, sd, r, n * 5 * pair + s2, idx)
    for k in (1, 5, 20):
        a, sd, r = fused(with_k(df, k), config.FEATURE_COLUMNS)
        add("Hybrid v3 (full)", k, a, sd, r, n * k * pair + s2 + s34, idx)
    sc = pd.read_parquet(os.path.join(config.OUT_DIR, "scored_sentences.parquet"))
    if judge_s:
        m = sentence_level(sc["label"], sc["selfcheck_prompt"])
        add("SelfCheck-Prompt (Qwen2.5-3B judge)", 10, m["AUC-PR (NonFact)"], 0.0, m["AUROC"], n * 10 * judge_s, 0.0, judge_calls=n * 10)
        rub = os.path.join(config.CACHE_DIR, "rubric_wikibio_selfcheck.parquet")
        if os.path.exists(rub):
            x = sc.merge(pd.read_parquet(rub), on=["passage_id", "sent_idx"])
            m = sentence_level(x["label"], x["selfcheck_prompt_rubric"])
            add("SelfCheck-Prompt, task rubric (Qwen2.5-3B judge)", 10, m["AUC-PR (NonFact)"], 0.0, m["AUROC"], n * 10 * judge_s, 0.0, judge_calls=n * 10)
        if mc_s and "hybrid_ext" in sc:
            m = sentence_level(sc["label"], sc["hybrid_ext"])
            add("Hybrid v3 extended (+ judge and MiniCheck scores)", 20, m["AUC-PR (NonFact)"], 0.0, m["AUROC"],
                n * 20 * pair + s2 + s34 + n * 11 * judge_s + n * 11 * mc_s, idx, judge_calls=n * 11)
    out = pd.DataFrame(rows).round(4)
    out.to_csv(os.path.join(config.OUT_DIR, "cost_accuracy.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    print(out.to_string(index=False)); print("COST ACCURACY DONE")


if __name__ == "__main__":
    main()

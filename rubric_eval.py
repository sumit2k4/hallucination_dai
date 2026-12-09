"""
Evaluate the task-rubric judge variants against their fixed-prompt counterparts.

    python rubric_eval.py

Reads the rubric scores written by judge_rubric.py (cache/rubric_*.parquet) and writes
outputs/judge_rubric.csv with, per dataset and variant: AUC-PR (non-factual) with a
cluster-bootstrap confidence interval, AUC-PR (factual), AUROC, passage correlations
(WikiBio) or length-stratified AUROC (HaluEval), and the paired-bootstrap difference
between the rubric and the fixed prompt.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import config
from metrics import sentence_level, passage_level
from stats import cluster_bootstrap, paired_bootstrap


def length_stratified_auroc(df, col, n_bins=5):
    bins = pd.qcut(df["sent_len"].rank(method="first"), n_bins, labels=False)
    tot, w = 0.0, 0
    for b in range(n_bins):
        m = bins == b
        if df.loc[m, "label"].nunique() < 2:
            continue
        tot += roc_auc_score(df.loc[m, "label"], df.loc[m, col]) * m.sum(); w += m.sum()
    return tot / max(w, 1)


def row(df, name, col, dataset, ref=None, wikibio=False):
    m = sentence_level(df["label"], df[col])
    _, lo, hi = cluster_bootstrap(df, col, "AUC-PR (NonFact)")
    _, alo, ahi = cluster_bootstrap(df, col, "AUROC")
    r = {"dataset": dataset, "Method": name, "AUC-PR (NonFact)": m["AUC-PR (NonFact)"], "AUC-PR lo": lo, "AUC-PR hi": hi,
         "AUC-PR (Factual)": m["AUC-PR (Factual)"], "AUROC": m["AUROC"], "AUROC lo": alo, "AUROC hi": ahi}
    if wikibio:
        r.update(passage_level(df, col))
        d, dlo, dhi, p = paired_bootstrap(df, col, "selfcheck_nli")
        r.update({"d vs SelfCheck-NLI": d, "p vs SelfCheck-NLI": p})
    else:
        r["Length-stratified AUROC"] = length_stratified_auroc(df, col)
    if ref:
        d, dlo, dhi, p = paired_bootstrap(df, col, ref)
        r.update({"d rubric - fixed": d, "d lo": dlo, "d hi": dhi, "p rubric vs fixed": p})
    return r


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    rows = []
    df = pd.read_parquet(os.path.join(config.OUT_DIR, "scored_sentences.parquet"))
    for f in ("rubric_wikibio.parquet", "rubric_wikibio_selfcheck.parquet"):
        p = os.path.join(config.CACHE_DIR, f)
        if os.path.exists(p):
            r = pd.read_parquet(p); df = df.drop(columns=[c for c in r.columns if c in df.columns and c not in ("passage_id", "sent_idx")])
            df = df.merge(r, on=["passage_id", "sent_idx"])
    rows.append(row(df, "LLM-Judge grounded, fixed prompt", "llm_judge_grounded", "WikiBio-GPT3", wikibio=True))
    if "llm_judge_rubric" in df:
        rows.append(row(df, "LLM-Judge grounded, task rubric", "llm_judge_rubric", "WikiBio-GPT3", ref="llm_judge_grounded", wikibio=True))
    rows.append(row(df, "SelfCheck-Prompt, fixed prompt", "selfcheck_prompt", "WikiBio-GPT3", wikibio=True))
    if "selfcheck_prompt_rubric" in df:
        rows.append(row(df, "SelfCheck-Prompt, task rubric", "selfcheck_prompt_rubric", "WikiBio-GPT3", ref="selfcheck_prompt", wikibio=True))
    for task in ("qa", "dialogue"):
        d = pd.read_parquet(os.path.join(config.OUT_DIR, f"{task}_scored.parquet"))
        p = os.path.join(config.CACHE_DIR, f"rubric_{task}.parquet")
        rows.append(row(d, "LLM-Judge grounded, fixed prompt", "llm_judge_grounded", f"HaluEval-{task}"))
        if os.path.exists(p):
            d = d.merge(pd.read_parquet(p), on=["passage_id", "sent_idx"])
            rows.append(row(d, "LLM-Judge grounded, task rubric", "llm_judge_rubric", f"HaluEval-{task}", ref="llm_judge_grounded"))
    out = pd.DataFrame(rows).round(4)
    out.to_csv(os.path.join(config.OUT_DIR, "judge_rubric.csv"), index=False)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    print(out.to_string(index=False)); print("RUBRIC EVAL DONE")


if __name__ == "__main__":
    main()

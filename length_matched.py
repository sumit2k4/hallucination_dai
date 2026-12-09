"""
Length-matched evaluation on HaluEval (QA and dialogue).

Quantile stratification reduces but does not remove length shortcuts, because
classes can still differ in length inside a bin.  Here the two classes are
matched EXACTLY on response length (number of words): for every length value
the same number of correct and hallucinated responses is drawn, so the length
distributions of the two classes are identical and a length-only score is at
chance by construction.  Two evaluations are reported on the matched subsets
(averaged over repeated random draws):

  * existing scores (fixed signals, zero-shot hybrid, in-domain hybrid)
    evaluated on the matched subset;
  * the in-domain hybrid RE-FITTED by grouped cross-validation on the matched
    subset only, so that the combiner cannot exploit length through any
    correlated feature at training time either.

    python length_matched.py

Writes outputs/length_matched.csv.
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

import config
from fusion import out_of_fold_hybrid

DRAWS = 100
REFIT_DRAWS = 10
METHODS = {
    "Response length only (artefact check)": "sent_len",
    "NLI vs knowledge (SelfCheck-NLI form)": "selfcheck_nli",
    "Retrieval-NLI (RAGAS-style)": "retrieval_contradiction",
    "Retrieval-NLI, soft aggregation (S2)": "ret_con_soft",
    "Atomic-Fact (FActScore-style)": "atomic_unsupported",
    "LLM-Judge grounded (Qwen2.5-3B)": "llm_judge_grounded",
    "LLM-Judge grounded, task rubric (Qwen2.5-3B)": "llm_judge_rubric",
    "MiniCheck grounded": "minicheck_grounded",
    "Hybrid v3, zero-shot (fitted on WikiBio)": "hybrid_zeroshot",
    "Hybrid v3, in-domain CV": "hybrid_score",
    "Hybrid v3 extended, in-domain CV": "hybrid_ext",
}


def matched_index(df, rng):
    idx = []
    for L, g in df.groupby("sent_len"):
        a = g.index[g["label"] == 0].to_numpy(); b = g.index[g["label"] == 1].to_numpy()
        n = min(len(a), len(b))
        if n:
            idx += list(rng.choice(a, n, replace=False)) + list(rng.choice(b, n, replace=False))
    return np.asarray(idx)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    rows = []
    for task in ("qa", "dialogue"):
        df = pd.read_parquet(os.path.join(config.OUT_DIR, f"{task}_scored.parquet")).reset_index(drop=True)
        rub = os.path.join(config.CACHE_DIR, f"rubric_{task}.parquet")
        if os.path.exists(rub):
            df = df.merge(pd.read_parquet(rub), on=["passage_id", "sent_idx"], how="left")
        rng = np.random.default_rng(0)
        acc = {m: {"auroc": [], "aucpr": []} for m, c in METHODS.items() if c in df.columns}
        sizes = []
        for _ in range(DRAWS):
            sub = df.loc[matched_index(df, rng)]
            sizes.append(len(sub))
            for m in acc:
                acc[m]["auroc"].append(roc_auc_score(sub["label"], sub[METHODS[m]]))
                acc[m]["aucpr"].append(average_precision_score(sub["label"], sub[METHODS[m]]))
        refit = {"auroc": [], "aucpr": []}
        feats = [f for f in config.TRANSFER_FEATURES if f in df.columns]
        for d in range(REFIT_DRAWS):
            sub = df.loc[matched_index(df, rng)].reset_index(drop=True)
            s, *_ = out_of_fold_hybrid(sub, feats, config.FUSION_MODEL, seed=d)
            refit["auroc"].append(roc_auc_score(s["label"], s["hybrid_score"]))
            refit["aucpr"].append(average_precision_score(s["label"], s["hybrid_score"]))
        for m, v in acc.items():
            rows.append({"task": task, "Method": m, "matched_n": int(np.mean(sizes)),
                         "AUROC": np.mean(v["auroc"]), "AUROC sd": np.std(v["auroc"]),
                         "AUC-PR": np.mean(v["aucpr"]), "AUC-PR sd": np.std(v["aucpr"])})
        rows.append({"task": task, "Method": "Hybrid v3, re-fitted on the matched subset (CV)", "matched_n": int(np.mean(sizes)),
                     "AUROC": np.mean(refit["auroc"]), "AUROC sd": np.std(refit["auroc"]),
                     "AUC-PR": np.mean(refit["aucpr"]), "AUC-PR sd": np.std(refit["aucpr"])})
        print(f"[{task}] matched subset size {np.mean(sizes):.0f} of {len(df)}; lengths kept: "
              f"{sorted(set(df.loc[matched_index(df, rng), 'sent_len'].astype(int)))[:25]}")
    out = pd.DataFrame(rows).round(4)
    out.to_csv(os.path.join(config.OUT_DIR, "length_matched.csv"), index=False)
    pd.set_option("display.width", 220)
    print(out.to_string(index=False)); print("LENGTH MATCHED DONE")


if __name__ == "__main__":
    main()

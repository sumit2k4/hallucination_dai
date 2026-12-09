"""
Re-compute the main WikiBio-GPT3 results from the released per-sentence signals
(no GPU needed).

    python evaluate.py

Reads   cache/signals_wikibio.parquet       per-sentence signals and human labels
Writes  outputs/results_table.csv      metrics, cluster-bootstrap CIs, paired tests
        outputs/hybrid_seed_stats.csv  mean / s.d. over cross-validation seeds
        outputs/scored_sentences.parquet   out-of-fold predictions (seed 0)
        outputs/folds.csv              passage -> fold assignment for every seed
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

import config
from fusion import repeated_oof
from metrics import evaluate_all, sentence_level
from stats import cluster_bootstrap, paired_bootstrap, ece, brier

SIG = os.path.join(config.CACHE_DIR, "signals_wikibio.parquet")


def fold_table(df):
    """Passage-level fold assignment used by the grouped cross-validation, per seed."""
    groups = df["passage_id"].to_numpy(); y = df["label"].to_numpy()
    rows = []
    for seed in config.SEEDS:
        gkf = GroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=seed)
        for k, (_, te) in enumerate(gkf.split(groups, y, groups)):
            rows += [{"seed": seed, "fold": k, "passage_id": int(p)} for p in np.unique(groups[te])]
    return pd.DataFrame(rows)


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    df = pd.read_parquet(SIG)
    y = df["label"].to_numpy()
    fold_table(df).to_csv(os.path.join(config.OUT_DIR, "folds.csv"), index=False)

    hybrids = {"hybrid_v2feat": (config.FEATURE_COLUMNS_V2, "logreg"),
               "hybrid_score": (config.FEATURE_COLUMNS, config.FUSION_MODEL)}
    if "llm_judge_grounded" in df.columns:
        hybrids["hybrid_ext"] = (config.FEATURE_COLUMNS_EXT, config.FUSION_MODEL)
    seed_rows = []
    for col, (feats, model) in hybrids.items():
        S = repeated_oof(df, feats, model)
        df[col] = S[0]
        per = [sentence_level(y, s) for s in S]
        seed_rows.append({"Method": col, **{f"{k} mean": float(np.mean([p[k] for p in per])) for k in per[0]},
                          **{f"{k} sd": float(np.std([p[k] for p in per])) for k in per[0]}})
    pd.DataFrame(seed_rows).to_csv(os.path.join(config.OUT_DIR, "hybrid_seed_stats.csv"), index=False)

    cols = {"SelfCheck-NGram": "selfcheck_ngram", "SelfCheck-NLI": "selfcheck_nli",
            "SelfCheck-Prompt (Qwen2.5-3B)": "selfcheck_prompt", "Retrieval-NLI": "retrieval_contradiction",
            "Retrieval-NLI, soft aggregation": "ret_con_soft", "Atomic-Fact": "atomic_unsupported",
            "LLM-Judge grounded (Qwen2.5-3B)": "llm_judge_grounded", "MiniCheck grounded": "minicheck_grounded",
            "MiniCheck consistency": "minicheck_consistency", "Hybrid, previous architecture": "hybrid_v2feat",
            "Hybrid v3": "hybrid_score", "Hybrid v3, extended": "hybrid_ext"}
    cols = {k: v for k, v in cols.items() if v in df.columns}
    res = evaluate_all(df, cols)
    extra = []
    for name, col in cols.items():
        row = {"Method": name}
        for which in ("AUC-PR (NonFact)", "AUROC"):
            _, lo, hi = cluster_bootstrap(df, col, which)
            row[f"{which} CI"] = f"[{lo * 100:.2f}, {hi * 100:.2f}]"
        if col != "selfcheck_nli":
            d, lo, hi, p = paired_bootstrap(df, col, "selfcheck_nli")
            row["dAUC-PR vs SelfCheck-NLI"] = f"{d * 100:+.2f} [{lo * 100:+.2f}, {hi * 100:+.2f}] p={p:.3f}"
        row["ECE"] = round(ece(y, df[col]), 4); row["Brier"] = round(brier(y, df[col]), 4)
        extra.append(row)
    res = res.merge(pd.DataFrame(extra), on="Method").sort_values("AUC-PR (NonFact)", ascending=False)
    res.to_csv(os.path.join(config.OUT_DIR, "results_table.csv"), index=False)
    df.to_parquet(os.path.join(config.OUT_DIR, "scored_sentences.parquet"))
    pd.set_option("display.width", 250)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()

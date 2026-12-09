"""
Cross-dataset generalisation on HaluEval (QA and knowledge-grounded dialogue).

    python run_transfer.py --task qa
    python run_transfer.py --task dialogue

Two protocols are reported:
  (i)  in-domain grouped CV on the target task (fusion re-fitted, as in the earlier detector);
  (ii) ZERO-SHOT transfer: the fusion model is fitted on WikiBio-GPT3 only and
       applied unchanged to the target task (shared feature subset).
"""
from __future__ import annotations
import os, argparse
import numpy as np
import pandas as pd

import config
from data_loader import load_transfer_table
from signals_consistency import compute_consistency_signals
from signals_retrieval import compute_retrieval_signals
from signals_atomic import compute_atomic_signals
from features_context import add_discourse_features
from fusion import repeated_oof, fit_transfer_model
from metrics import evaluate_all, sentence_level
from stats import cluster_bootstrap
from sklearn.metrics import roc_auc_score


def length_stratified_auroc(df, col, n_bins=5):
    """AUROC computed within response-length quantile bins and averaged with
    bin weights -> removes the length artefact of HaluEval responses."""
    bins = pd.qcut(df["sent_len"].rank(method="first"), n_bins, labels=False)
    tot, w = 0.0, 0
    for b in range(n_bins):
        m = bins == b
        y = df.loc[m, "label"]
        if y.nunique() < 2:
            continue
        tot += roc_auc_score(y, df.loc[m, col]) * m.sum(); w += m.sum()
    return tot / max(w, 1)


def build(task, use_cache=True, with_llm=True):
    config.CHECKPOINT_PREFIX = f"{task}_"
    config.DECONTEXTUALIZE = False           # single answers carry their own subject
    cache = os.path.join(config.CACHE_DIR, f"signals_{task}.parquet")
    if use_cache and os.path.exists(cache):
        return pd.read_parquet(cache)
    df, ev = load_transfer_table(task)
    df = compute_consistency_signals(df, ev)         # NLI(answer | knowledge)
    df = compute_retrieval_signals(df, ev)
    df = compute_atomic_signals(df, ev)
    if with_llm:
        from signals_llm import compute_llm_signals
        from signals_minicheck import compute_minicheck_signals
        df = compute_minicheck_signals(df, ev, with_consistency=False)
        df = compute_llm_signals(df, ev, with_selfcheck=False)
    df = add_discourse_features(df)
    df.to_parquet(cache)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=list(config.TRANSFER_TASKS), default="qa")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    args = ap.parse_args()
    task = args.task

    df = build(task, use_cache=not args.no_cache, with_llm=not args.skip_llm)
    y = df["label"].to_numpy()

    # (i) in-domain grouped CV
    for name, feats in [("hybrid_score", config.TRANSFER_FEATURES), ("hybrid_ext", config.TRANSFER_FEATURES_EXT)]:
        feats = [f for f in feats if f in df.columns]
        if name == "hybrid_ext" and len(feats) == len([f for f in config.TRANSFER_FEATURES if f in df.columns]):
            continue
        S = repeated_oof(df, feats, config.FUSION_MODEL)
        df[name] = S[0]
        per = [sentence_level(y, s)["AUC-PR (NonFact)"] for s in S]
        print(f"[fusion] {task} {name}: AUC-PR {np.mean(per):.4f} ± {np.std(per):.4f}")

    # (ii) zero-shot transfer of the WikiBio-fitted fusion
    wb = pd.read_parquet(os.path.join(config.CACHE_DIR, "signals_wikibio.parquet"))
    shared = [f for f in config.ZEROSHOT_FEATURES if f in wb.columns and f in df.columns]
    clf = fit_transfer_model(wb, shared, config.FUSION_MODEL)
    df["hybrid_zeroshot"] = clf.predict_proba(df[shared].to_numpy(float))[:, 1]

    df["length_only"] = df["sent_len"]
    score_columns = {
        "Response length only (artefact check)": "length_only",
        "NLI vs knowledge (SelfCheck-NLI form)":   "selfcheck_nli",
        "Retrieval-NLI (RAGAS-style)":            "retrieval_contradiction",
        "Retrieval-NLI soft (ours, S2)":          "ret_con_soft",
        "Atomic-Fact (FActScore-style)":          "atomic_unsupported",
        "LLM-Judge grounded (Qwen2.5-3B)":        "llm_judge_grounded",
        "MiniCheck grounded [Tang 2024]":         "minicheck_grounded",
        "Hybrid v3 zero-shot (grounding signals, fusion fitted on WikiBio)": "hybrid_zeroshot",
        "Hybrid v3 (in-domain CV)":               "hybrid_score",
        "Hybrid v3 extended (in-domain CV)":      "hybrid_ext",
    }
    score_columns = {k: v for k, v in score_columns.items() if v in df.columns}
    res = evaluate_all(df, score_columns, include_passage=False)
    cis = []
    for name, col in score_columns.items():
        pt, lo, hi = cluster_bootstrap(df, col, "AUC-PR (NonFact)")
        cis.append({"Method": name, "AUC-PR (NonFact) CI": f"[{lo*100:.2f}, {hi*100:.2f}]",
                    "Length-stratified AUROC": round(length_stratified_auroc(df, col), 4)})
    res = res.merge(pd.DataFrame(cis), on="Method").sort_values("AUC-PR (NonFact)", ascending=False)
    print(f"\n=========  TRANSFER RESULTS (HaluEval-{task})  =========")
    print(res.to_string(index=False))
    res.to_csv(os.path.join(config.OUT_DIR, f"{task}_results_table.csv"), index=False)
    df.to_parquet(os.path.join(config.OUT_DIR, f"{task}_scored.parquet"))


if __name__ == "__main__":
    main()

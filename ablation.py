"""
Architectural ablation study.

    python ablation.py            # needs cache/signals_wikibio.parquet from run_all.py

A. Signal-group ablation      : each group alone, cumulative S1 -> S1+..+S5, leave-one-out
B. Component ablation         : full v3 minus each methodological component
                                 C1 decontextualisation (needs the *_nodc stages),
                                 C2 soft evidence aggregation, C3 consistency moments,
                                 C4 discourse features, C5 stacked fusion (logreg / gbm),
                                 calibration off
C. Sample-efficiency (K-sweep): SelfCheck-NLI and the hybrid as a function of K
D. Retrieval regime           : wiki / samples (zero-resource) / both  (re-runs S2/S3)

Every configuration is scored with repeated grouped CV (config.SEEDS) and
reported as mean +/- sd.  Writes outputs/ablation_*.csv.
"""
from __future__ import annotations
import os, sys
try:
    sys.stdout.reconfigure(encoding='utf-8', line_buffering=True)
except Exception:
    pass
import numpy as np
import pandas as pd

import config
from data_loader import load_sentence_table
from context import add_subjects
from signals_retrieval import compute_retrieval_signals
from signals_atomic import compute_atomic_signals
from features_context import add_discourse_features
from fusion import repeated_oof
from metrics import sentence_level

SIG = os.path.join(config.CACHE_DIR, "signals_wikibio.parquet")


def score_cfg(df, feats, model=None, calibrate=None, label="", seeds=None):
    feats = [f for f in feats if f in df.columns]
    S = repeated_oof(df, feats, model, seeds, calibrate)
    per = [sentence_level(df["label"], s) for s in S]
    row = {"Configuration": label, "Features": len(feats)}
    for k in ("AUC-PR (NonFact)", "AUC-PR (Factual)", "AUROC"):
        v = [p[k] for p in per]
        row[k] = round(float(np.mean(v)), 4); row[k + " sd"] = round(float(np.std(v)), 4)
    print(f"  {label:45s} n={len(feats):2d}  AUC-PR={row['AUC-PR (NonFact)']:.4f}+/-{row['AUC-PR (NonFact) sd']:.4f}"
          f"  AUROC={row['AUROC']:.4f}")
    return row


def signal_group_ablation(df):
    print("\n[A] signal-group ablation")
    rows = []
    names = list(config.GROUPS)
    for gn in names:
        rows.append(score_cfg(df, config.GROUPS[gn], label=f"{gn} only"))
    cum = []
    for gn in names:
        cum += config.GROUPS[gn]
        rows.append(score_cfg(df, cum, label="+".join(n.split()[0] for n in names[:names.index(gn) + 1])))
    for gn in names:
        feats = sum((config.GROUPS[g] for g in names if g != gn), [])
        rows.append(score_cfg(df, feats, label=f"full - {gn}"))
    return pd.DataFrame(rows)


def component_ablation(df, df_nodc):
    print("\n[B] component ablation")
    F = config.FEATURE_COLUMNS
    rows = [score_cfg(df, F, label="Full v3 (stack, calibrated)")]
    if df_nodc is not None:
        rows.append(score_cfg(df_nodc, F, label="- C1 decontextualisation"))
    rows.append(score_cfg(df, [f for f in F if f not in config.F_RETRIEVAL_SOFT],
                          label="- C2 soft evidence aggregation"))
    rows.append(score_cfg(df, [f for f in F if f not in config.F_CONSISTENCY_MOMENTS],
                          label="- C3 consistency moments"))
    rows.append(score_cfg(df, [f for f in F if f not in config.F_DISCOURSE],
                          label="- C4 discourse context"))
    rows.append(score_cfg(df, F, model="logreg", label="- C5 stacking (logistic only)"))
    rows.append(score_cfg(df, F, model="gbm",    label="- C5 stacking (GBM only)"))
    rows.append(score_cfg(df, F, calibrate=False, label="- isotonic calibration"))
    rows.append(score_cfg(df, config.FEATURE_COLUMNS_V2, model="logreg", label="v2 architecture (6 features, logreg)"))
    if df_nodc is not None:
        rows.append(score_cfg(df_nodc, config.FEATURE_COLUMNS_V2, model="logreg",
                              label="v2 architecture, no decontextualisation"))
    if "llm_judge_grounded" in df.columns:
        rows.append(score_cfg(df, config.FEATURE_COLUMNS_EXT, label="Full v3 + LLM/MiniCheck features"))
    return pd.DataFrame(rows)


def k_sweep(df):
    print("\n[C] K-sweep")
    rows = []
    for k in config.K_SWEEP:
        col = f"selfcheck_nli_k{k}"
        if col not in df.columns:
            continue
        base = sentence_level(df["label"], df[col])
        d = df.copy(); d["selfcheck_nli"] = d[col]
        # moments/discourse features re-derived from the K-prefix matrix
        M = np.array([np.asarray(m)[:k] for m in d["nli_matrix"]], dtype=object)
        d["nli_std"] = [float(np.std(m)) for m in M]; d["nli_max"] = [float(np.max(m)) for m in M]
        d["nli_min"] = [float(np.min(m)) for m in M]; d["nli_frac"] = [float((np.asarray(m) > 0.5).mean()) for m in M]
        p = np.clip(d["nli_frac"].to_numpy(), 1e-6, 1 - 1e-6)
        d["nli_entropy"] = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
        d = add_discourse_features(d)
        r = score_cfg(d, config.FEATURE_COLUMNS, label=f"K={k}")
        rows.append({"K": k, "SelfCheck-NLI AUC-PR": round(base["AUC-PR (NonFact)"], 4),
                     "SelfCheck-NLI AUROC": round(base["AUROC"], 4),
                     "Hybrid AUC-PR": r["AUC-PR (NonFact)"], "Hybrid AUC-PR sd": r["AUC-PR (NonFact) sd"],
                     "Hybrid AUROC": r["AUROC"]})
    return pd.DataFrame(rows)


def _regrounded(df, evidence, corpus, prefix):
    """Recompute S2/S3/S4 with a different retrieval corpus (checkpointed)."""
    old_c, old_p = config.RETRIEVAL_CORPUS, config.CHECKPOINT_PREFIX
    config.RETRIEVAL_CORPUS, config.CHECKPOINT_PREFIX = corpus, prefix
    try:
        base = df[["passage_id", "sent_idx", "sentence", "annotation", "label", "major", "subject"]].copy()
        r = compute_retrieval_signals(base, evidence)
        a = compute_atomic_signals(base, evidence)
        cols_r = [c for c in r.columns if c not in base.columns]
        cols_a = [c for c in a.columns if c not in base.columns]
        out = df.drop(columns=[c for c in cols_r + cols_a if c in df.columns])
        out = out.merge(r[["passage_id", "sent_idx"] + cols_r], on=["passage_id", "sent_idx"])
        out = out.merge(a[["passage_id", "sent_idx"] + cols_a], on=["passage_id", "sent_idx"])
        return add_discourse_features(out)
    finally:
        config.RETRIEVAL_CORPUS, config.CHECKPOINT_PREFIX = old_c, old_p


def retrieval_regime(df, evidence):
    print("\n[D] retrieval regime")
    rows = []
    for corpus, prefix, label in [("wiki", "", "External Wikipedia (default)"),
                                  ("samples", "samples_", "Self-samples only (zero-resource)"),
                                  ("both", "both_", "Wikipedia + self-samples")]:
        d = df if corpus == "wiki" else _regrounded(df, evidence, corpus, prefix)
        r = score_cfg(d, config.FEATURE_COLUMNS, label=label)
        g = sentence_level(d["label"], d["retrieval_contradiction"])
        a = sentence_level(d["label"], d["atomic_unsupported"])
        rows.append({"Evidence regime": label, "Retrieval-NLI AUC-PR": round(g["AUC-PR (NonFact)"], 4),
                     "Atomic-Fact AUC-PR": round(a["AUC-PR (NonFact)"], 4),
                     "Hybrid AUC-PR": r["AUC-PR (NonFact)"], "Hybrid AUC-PR sd": r["AUC-PR (NonFact) sd"],
                     "Hybrid AUROC": r["AUROC"]})
    return pd.DataFrame(rows)


def main():
    df = pd.read_parquet(SIG)
    _, evidence = load_sentence_table()

    # no-decontextualisation variant of S2/S3 (component C1)
    config.DECONTEXTUALIZE = False
    df_nodc = _regrounded(df, evidence, "wiki", "nodc_")
    config.DECONTEXTUALIZE = True

    A = signal_group_ablation(df);  A.to_csv(os.path.join(config.OUT_DIR, "ablation_groups.csv"), index=False)
    B = component_ablation(df, df_nodc); B.to_csv(os.path.join(config.OUT_DIR, "ablation_components.csv"), index=False)
    C = k_sweep(df);                C.to_csv(os.path.join(config.OUT_DIR, "ablation_ksweep.csv"), index=False)
    D = retrieval_regime(df, evidence); D.to_csv(os.path.join(config.OUT_DIR, "ablation_regime.csv"), index=False)

    print("\nablation done")


if __name__ == "__main__":
    main()

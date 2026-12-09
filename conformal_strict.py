"""
Conformal risk control with strictly separated training / calibration / test
passages and a passage-level loss.

Protocol (repeated over seeds and fold rotations):
  1. Passages (biographies) are partitioned into disjoint TRAIN, CALIBRATION
     and TEST sets.  No passage, and therefore no sentence, is shared.
  2. The fusion model (and, optionally, its isotonic calibrator, fitted with
     passage-grouped inner folds) is fitted on TRAIN only.
  3. The fitted model scores the CALIBRATION and TEST passages.
  4. The exchangeable unit is the passage.  For passage i with m_i >= 1
     non-factual sentences and threshold tau the loss is the fraction of its
     non-factual sentences that are NOT flagged:
         L_i(tau) = (1/m_i) * #{ j : y_ij = 1 and p_ij <= tau }
     L_i is bounded in [0, 1], right-continuous and non-decreasing in tau.
  5. Conformal risk control (Angelopoulos et al., ICLR 2024, Theorem 1) picks
         tau_hat = sup{ tau : (n/(n+1)) * mean_i L_i(tau) + 1/(n+1) <= alpha }
     on the n calibration passages; exchangeability of calibration and test
     passages given the training set yields  E[L_test(tau_hat)] <= alpha.
  6. tau_hat is applied unchanged to TEST.

    python conformal_strict.py

Writes outputs/conformal_strict.csv (means over runs, all configurations) and
outputs/conformal_strict_runs.csv (every run).
"""
from __future__ import annotations
import os, sys
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.calibration import CalibratedClassifierCV

import config
from fusion import make_estimator

SIG = os.path.join(config.CACHE_DIR, "signals_wikibio.parquet")
ALPHAS = [0.05, 0.10, 0.15, 0.20]
SEEDS = [0, 1, 2, 3, 4]


def passage_table(scores, y, groups):
    """Per-passage sorted scores of the non-factual sentences (passages with m_i >= 1)."""
    out = []
    for g in np.unique(groups):
        m = (groups == g) & (y == 1)
        if m.any():
            out.append(np.sort(scores[m]))
    return out


def risk(pos_by_passage, tau):
    return float(np.mean([(p <= tau).mean() for p in pos_by_passage]))


def crc_threshold(pos_by_passage, alpha):
    n = len(pos_by_passage)
    cands = np.unique(np.concatenate(pos_by_passage))
    best = -np.inf                                   # flag everything -> zero loss
    lo, hi = 0, len(cands) - 1                       # risk is monotone in tau -> binary search
    while lo <= hi:
        mid = (lo + hi) // 2
        if (n / (n + 1)) * risk(pos_by_passage, cands[mid]) + 1.0 / (n + 1) <= alpha:
            best = cands[mid]; lo = mid + 1
        else:
            hi = mid - 1
    return float(best)


def evaluate(scores_cal, y_cal, g_cal, scores_te, y_te, g_te):
    cal = passage_table(scores_cal, y_cal, g_cal); te = passage_table(scores_te, y_te, g_te)
    rows = []
    for a in ALPHAS:
        tau = crc_threshold(cal, a)
        pred = scores_te > tau; pos = y_te == 1
        rows.append({"alpha": a, "tau": tau, "n_cal": len(cal),
                     "passage_risk": risk(te, tau),
                     "sentence_fnr": float((~pred & pos).sum() / max(pos.sum(), 1)),
                     "flagged": float(pred.mean()),
                     "precision": float((pred & pos).sum() / max(pred.sum(), 1)),
                     "specificity": float((~pred & ~pos).sum() / max((~pos).sum(), 1))})
    return rows


def fit_scores(X, y, groups, tr, others, seed, calibrate):
    est = make_estimator("stack", seed)
    if calibrate:
        inner = list(GroupKFold(n_splits=3, shuffle=True, random_state=seed).split(X[tr], y[tr], groups[tr]))
        est = CalibratedClassifierCV(est, method="isotonic", cv=inner)
    est.fit(X[tr], y[tr])
    return [est.predict_proba(X[i])[:, 1] for i in others]


def splits(groups, y, seed, n_folds, n_train, n_cal):
    """Rotating disjoint (train, calibration, test) passage partitions."""
    folds = [te for _, te in GroupKFold(n_splits=n_folds, shuffle=True, random_state=seed).split(groups, y, groups)]
    for r in range(n_folds):
        order = [(r + k) % n_folds for k in range(n_folds)]
        te = folds[order[0]]
        cal = np.concatenate([folds[i] for i in order[1:1 + n_cal]])
        tr = np.concatenate([folds[i] for i in order[1 + n_cal:1 + n_cal + n_train]])
        assert not (set(groups[tr]) & set(groups[cal])) and not (set(groups[tr]) & set(groups[te])) \
            and not (set(groups[cal]) & set(groups[te]))
        yield tr, cal, te


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    df = pd.read_parquet(SIG)
    feats = [f for f in config.FEATURE_COLUMNS if f in df.columns]
    X = df[feats].to_numpy(float); y = df["label"].to_numpy(int); groups = df["passage_id"].to_numpy()
    nli = df["selfcheck_nli"].to_numpy(float)

    all_rows = []
    for name, (n_folds, n_train, n_cal) in {"60/20/20": (5, 3, 1), "40/40/20": (5, 2, 2)}.items():
        for seed in SEEDS:
            for tr, cal, te in splits(groups, y, seed, n_folds, n_train, n_cal):
                for method, calibrate in [("Hybrid v3 (isotonic)", True), ("Hybrid v3 (raw stack)", False)]:
                    s_cal, s_te = fit_scores(X, y, groups, tr, [cal, te], seed, calibrate)
                    for r in evaluate(s_cal, y[cal], groups[cal], s_te, y[te], groups[te]):
                        all_rows.append({"split": name, "seed": seed, "method": method, **r})
                for r in evaluate(nli[cal], y[cal], groups[cal], nli[te], y[te], groups[te]):
                    all_rows.append({"split": name, "seed": seed, "method": "SelfCheck-NLI", **r})
            print(f"[crc] split {name} seed {seed} done")
    runs = pd.DataFrame(all_rows)
    runs.to_csv(os.path.join(config.OUT_DIR, "conformal_strict_runs.csv"), index=False)
    agg = runs.groupby(["split", "method", "alpha"]).agg(
        runs=("passage_risk", "size"), n_cal=("n_cal", "mean"), tau=("tau", "mean"),
        passage_risk=("passage_risk", "mean"), passage_risk_se=("passage_risk", lambda v: v.std(ddof=1) / np.sqrt(len(v))),
        passage_risk_sd=("passage_risk", "std"),
        sentence_fnr=("sentence_fnr", "mean"), flagged=("flagged", "mean"), precision=("precision", "mean"),
        specificity=("specificity", "mean")).reset_index().round(4)
    agg.to_csv(os.path.join(config.OUT_DIR, "conformal_strict.csv"), index=False)
    pd.set_option("display.width", 250)
    print(agg.to_string(index=False)); print("CONFORMAL STRICT DONE")


if __name__ == "__main__":
    main()

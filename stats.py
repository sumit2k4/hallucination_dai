"""
Statistical rigour helpers: passage-level (cluster) bootstrap confidence
intervals, paired bootstrap tests for metric differences, and calibration
quality (expected calibration error, Brier score).
"""
from __future__ import annotations
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss

import config


def _metric(y, s, which):
    if which == "AUC-PR (NonFact)": return average_precision_score(y, s)
    if which == "AUC-PR (Factual)": return average_precision_score(1 - y, -s)
    if which == "AUROC":            return roc_auc_score(y, s)
    raise ValueError(which)


def cluster_bootstrap(df, col, which="AUC-PR (NonFact)", B=None, seed=0):
    """Resample passages with replacement; return (point, lo, hi) 95% CI."""
    B = B or config.BOOTSTRAP_B
    rng = np.random.default_rng(seed)
    pids = df["passage_id"].unique()
    idx_by_pid = {p: np.flatnonzero(df["passage_id"].to_numpy() == p) for p in pids}
    y = df["label"].to_numpy(); s = df[col].to_numpy(float)
    vals = []
    for _ in range(B):
        samp = rng.choice(pids, size=len(pids), replace=True)
        idx = np.concatenate([idx_by_pid[p] for p in samp])
        if y[idx].min() == y[idx].max():
            continue
        vals.append(_metric(y[idx], s[idx], which))
    vals = np.asarray(vals)
    return _metric(y, s, which), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def paired_bootstrap(df, col_a, col_b, which="AUC-PR (NonFact)", B=None, seed=0):
    """Paired cluster bootstrap of metric(a) - metric(b).
    Returns (diff, lo, hi, p_value) where p is the two-sided bootstrap p-value."""
    B = B or config.BOOTSTRAP_B
    rng = np.random.default_rng(seed)
    pids = df["passage_id"].unique()
    idx_by_pid = {p: np.flatnonzero(df["passage_id"].to_numpy() == p) for p in pids}
    y = df["label"].to_numpy(); a = df[col_a].to_numpy(float); b = df[col_b].to_numpy(float)
    diffs = []
    for _ in range(B):
        samp = rng.choice(pids, size=len(pids), replace=True)
        idx = np.concatenate([idx_by_pid[p] for p in samp])
        if y[idx].min() == y[idx].max():
            continue
        diffs.append(_metric(y[idx], a[idx], which) - _metric(y[idx], b[idx], which))
    diffs = np.asarray(diffs)
    d = _metric(y, a, which) - _metric(y, b, which)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return d, float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5)), float(min(p, 1.0))


def ece(y, p, n_bins=10):
    """Expected calibration error with equal-width bins."""
    y = np.asarray(y); p = np.asarray(p, float)
    bins = np.linspace(0, 1, n_bins + 1)
    e = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)


def brier(y, p):
    return float(brier_score_loss(np.asarray(y), np.asarray(p, float)))


def reliability_curve(y, p, n_bins=10):
    y = np.asarray(y); p = np.asarray(p, float)
    bins = np.linspace(0, 1, n_bins + 1)
    xs, ys, ns = [], [], []
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (p > lo) & (p <= hi) if lo > 0 else (p >= lo) & (p <= hi)
        if m.any():
            xs.append(p[m].mean()); ys.append(y[m].mean()); ns.append(int(m.sum()))
    return np.array(xs), np.array(ys), np.array(ns)

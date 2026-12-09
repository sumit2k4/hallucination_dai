"""
Learned, calibrated multi-signal fusion.

  * Estimators: L2 logistic regression (v2), LightGBM, and a *stacked* soft
    vote of the two (component C5).  Every estimator is isotonically
    calibrated inside the training folds.
  * Out-of-fold scoring under GroupKFold grouped by passage (no leakage),
    repeated over several shuffling seeds so that every reported number
    carries a standard deviation across CV partitions.
  * Conformal risk control (component C6) is implemented in conformal_strict.py
    with strictly separated training / calibration / test passages.
"""
from __future__ import annotations
import numpy as np
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.base import BaseEstimator, ClassifierMixin, clone

import config


def _logreg(seed):
    return make_pipeline(StandardScaler(),
                         LogisticRegression(max_iter=5000, class_weight="balanced",
                                            C=1.0, random_state=seed))


def _gbm(seed):
    from lightgbm import LGBMClassifier
    return LGBMClassifier(n_estimators=400, learning_rate=0.03, num_leaves=15,
                          min_child_samples=20, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.8, reg_lambda=1.0,
                          random_state=seed, verbose=-1)


class SoftVoteStack(ClassifierMixin, BaseEstimator):     # mixin first -> proper classifier tags
    """Average of the calibrated probabilities of a linear and a tree model."""
    def __init__(self, seed=0):
        self.seed = seed

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.m1_ = _logreg(self.seed).fit(X, y)
        self.m2_ = _gbm(self.seed).fit(X, y)
        return self

    def predict_proba(self, X):
        p = 0.5 * (self.m1_.predict_proba(X)[:, 1] + self.m2_.predict_proba(X)[:, 1])
        return np.c_[1 - p, p]

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def make_estimator(model=None, seed=0):
    model = model or config.FUSION_MODEL
    if model == "logreg": return _logreg(seed)
    if model == "gbm":    return _gbm(seed)
    if model == "stack":  return SoftVoteStack(seed)
    raise ValueError(model)


def out_of_fold_hybrid(df, feature_cols=None, model=None, seed=None, calibrate=None):
    """Return df with a leakage-free 'hybrid_score' column + fitted artifacts."""
    feats = [f for f in (feature_cols or config.FEATURE_COLUMNS) if f in df.columns]
    seed = config.RANDOM_STATE if seed is None else seed
    calibrate = config.CALIBRATE if calibrate is None else calibrate
    X = df[feats].to_numpy(dtype=float)
    y = df["label"].to_numpy(dtype=int)
    groups = df["passage_id"].to_numpy()

    oof = np.zeros(len(df))
    gkf = GroupKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=seed)
    for tr, te in gkf.split(X, y, groups):
        est = make_estimator(model, seed)
        if calibrate:
            # inner calibration folds are ALSO grouped by passage (no leakage anywhere)
            inner = list(GroupKFold(n_splits=3, shuffle=True, random_state=seed).split(X[tr], y[tr], groups[tr]))
            if any(len(np.unique(y[tr][a])) < 2 or len(np.unique(y[tr][b])) < 2
                   for a, b in inner):                                 # tiny subsets only
                inner = 3
            clf = CalibratedClassifierCV(est, method="isotonic", cv=inner)
        else:
            clf = est
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]

    df = df.copy()
    df["hybrid_score"] = oof
    full = make_estimator(model, seed).fit(X, y)
    return df, full, feats, feature_importance(full, feats)


def repeated_oof(df, feature_cols=None, model=None, seeds=None, calibrate=None):
    """Out-of-fold scores for several CV seeds -> (n_seeds, n_rows) array."""
    seeds = seeds or config.SEEDS
    return np.vstack([out_of_fold_hybrid(df, feature_cols, model, s, calibrate)[0]["hybrid_score"]
                      for s in seeds])


def feature_importance(model, feats):
    try:
        coef = model.named_steps["logisticregression"].coef_[0]
        return dict(zip(feats, np.round(coef, 4)))
    except Exception:
        pass
    try:
        return dict(zip(feats, model.feature_importances_))
    except Exception:
        pass
    try:      # stack: report the standardised logistic weights (interpretable half)
        coef = model.m1_.named_steps["logisticregression"].coef_[0]
        return dict(zip(feats, np.round(coef, 4)))
    except Exception:
        return {}


def fit_transfer_model(df_train, feature_cols, model=None, seed=0):
    """Fit calibrated fusion on one dataset for zero-shot application to another."""
    X = df_train[feature_cols].to_numpy(dtype=float); y = df_train["label"].to_numpy(int)
    g = df_train["passage_id"].to_numpy()
    inner = list(GroupKFold(n_splits=5, shuffle=True, random_state=seed).split(X, y, g))
    clf = CalibratedClassifierCV(make_estimator(model, seed), method="isotonic", cv=inner)
    return clf.fit(X, y)

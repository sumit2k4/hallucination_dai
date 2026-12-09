"""Evaluation metrics (identical to the SelfCheckGPT protocol)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from scipy.stats import pearsonr, spearmanr


def sentence_level(y_true, score):
    y_true = np.asarray(y_true); score = np.asarray(score, float)
    return {
        "AUC-PR (NonFact)": average_precision_score(y_true, score),
        "AUC-PR (Factual)": average_precision_score(1 - y_true, -score),
        "AUROC":            roc_auc_score(y_true, score),
        "Random (NonFact)": y_true.mean(),
    }


def passage_level(df, score_col):
    g = df.groupby("passage_id")
    pred = g[score_col].mean(); human = g["label"].mean()
    return {"Pearson": pearsonr(pred, human)[0], "Spearman": spearmanr(pred, human)[0]}


def evaluate_all(df, score_columns, include_passage=True):
    rows = []
    for name, col in score_columns.items():
        row = {"Method": name}
        row.update({k: round(v, 4) for k, v in sentence_level(df["label"], df[col]).items()})
        if include_passage:
            row.update({k: round(v, 4) for k, v in passage_level(df, col).items()})
        rows.append(row)
    return pd.DataFrame(rows)

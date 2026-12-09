"""
End-to-end WikiBio-GPT3 experiment.

    python run_all.py                 # compute all signals (checkpointed per passage), then evaluate
    python run_all.py --skip-llm      # encoder-only signals (no Qwen / MiniCheck baselines)

Pipeline: data -> subject resolution -> S1 consistency (K = 20 matrix) -> S2 retrieval
(soft aggregation) -> S3/S4 atomic + entity -> LLM and MiniCheck baselines -> S5 discourse
features -> cache/signals_wikibio.parquet -> evaluate.py (repeated grouped-CV stacked
calibrated fusion, metrics, bootstrap confidence intervals, significance tests).

Conformal risk control is run separately (conformal_strict.py).
"""
from __future__ import annotations
import os, argparse
import pandas as pd

import config
from data_loader import load_sentence_table
from context import add_subjects
from signals_consistency import compute_consistency_signals
from signals_retrieval import compute_retrieval_signals
from signals_atomic import compute_atomic_signals
from features_context import add_discourse_features

SIGNAL_CACHE = os.path.join(config.CACHE_DIR, "signals_wikibio.parquet")


def _stage(df, evidence, name, fn, use_cache):
    ckpt = os.path.join(config.CACHE_DIR, f"stage_{config.CHECKPOINT_PREFIX}{name}.parquet")
    if use_cache and os.path.exists(ckpt):
        print(f"[cache] stage '{name}' <- {ckpt}")
        return pd.read_parquet(ckpt)
    df = fn(df, evidence)
    df.to_parquet(ckpt)
    print(f"[cache] stage '{name}' -> {ckpt}")
    return df


def build_signals(use_cache=True, with_llm=True):
    df, evidence = load_sentence_table()
    df = add_subjects(df, evidence)
    df = _stage(df, evidence, "consistency", compute_consistency_signals, use_cache)
    df = _stage(df, evidence, "retrieval",   compute_retrieval_signals,   use_cache)
    df = _stage(df, evidence, "atomic",      compute_atomic_signals,      use_cache)
    if with_llm:
        from signals_llm import compute_llm_signals
        from signals_minicheck import compute_minicheck_signals
        df = _stage(df, evidence, "minicheck", compute_minicheck_signals, use_cache)
        df = _stage(df, evidence, "llm",       compute_llm_signals,       use_cache)
    df = add_discourse_features(df)
    df.to_parquet(SIGNAL_CACHE)
    return df, evidence


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--skip-llm", action="store_true")
    args = ap.parse_args()
    build_signals(use_cache=not args.no_cache, with_llm=not args.skip_llm)
    import evaluate
    evaluate.main()


if __name__ == "__main__":
    main()

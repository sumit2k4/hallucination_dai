"""Per-passage resumable execution of a signal stage . The
CHECKPOINT_PREFIX lets ablation variants (no-decontextualisation, alternative
retrieval corpora, transfer tasks) keep separate caches."""
from __future__ import annotations
import os
import pandas as pd
from tqdm import tqdm
import config


def stage_dir(stage):
    return os.path.join(config.CACHE_DIR, f"pp_{config.CHECKPOINT_PREFIX}{stage}")


def resumable_by_passage(df, stage, make_models, compute_passage):
    ckdir = stage_dir(stage)
    os.makedirs(ckdir, exist_ok=True)
    models, parts = None, []
    for pid, g in tqdm(list(df.groupby("passage_id")), desc=f"{config.CHECKPOINT_PREFIX}{stage}"):
        fp = os.path.join(ckdir, f"{pid}.parquet")
        if os.path.exists(fp):
            parts.append(pd.read_parquet(fp)); continue
        if models is None:
            models = make_models()
        res = compute_passage(int(pid), g.copy(), models)
        res.to_parquet(fp)
        parts.append(res)
    out = pd.concat(parts, ignore_index=True)
    return out.sort_values(["passage_id", "sent_idx"]).reset_index(drop=True)

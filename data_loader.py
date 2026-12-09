"""
WikiBio-GPT3 (SelfCheckGPT benchmark) -> sentence-level table with human labels,
plus HaluEval transfer tasks (QA, dialogue) -> answer-level tables with clean
binary labels.  All loaders return (df, passage_evidence) with the same schema:

    df: passage_id, sent_idx, sentence, annotation, label
    passage_evidence[pid] = {"samples": [...], "wiki": str, "gpt3_text": str}
"""
from __future__ import annotations
import pandas as pd
from datasets import load_dataset
import config


def load_sentence_table():
    ds = load_dataset(config.DATASET_NAME, split=config.DATASET_SPLIT)
    rows, evidence = [], {}
    for pid, ex in enumerate(ds):
        passage_id = int(ex.get("wiki_bio_test_idx", pid))
        evidence[passage_id] = {
            "samples":   list(ex.get("gpt3_text_samples") or []),
            "wiki":      ex.get("wiki_bio_text", "") or "",
            "gpt3_text": ex["gpt3_text"],
        }
        for s_idx, (sent, ann) in enumerate(zip(ex["gpt3_sentences"], ex["annotation"])):
            rows.append({"passage_id": passage_id, "sent_idx": s_idx, "sentence": sent,
                         "annotation": ann, "label": int(ann in config.NONFACTUAL_LABELS),
                         "major": int(ann == "major_inaccurate")})
    df = pd.DataFrame(rows)
    print(f"[data] WikiBio: {df['passage_id'].nunique()} passages, {len(df)} sentences, "
          f"{df['label'].mean():.1%} non-factual")
    return df, evidence


def load_transfer_table(task):
    spec = config.TRANSFER_TASKS[task]
    ds = load_dataset(config.TRANSFER_DATASET, spec["config"], split=config.TRANSFER_SPLIT)
    if config.TRANSFER_MAX_ITEMS:
        ds = ds.select(range(min(config.TRANSFER_MAX_ITEMS, len(ds))))
    rows, evidence = [], {}
    for qid, ex in enumerate(ds):
        knowledge = ex.get(spec["knowledge"]) or ""
        evidence[qid] = {"samples": [knowledge] if knowledge else [], "wiki": knowledge,
                         "gpt3_text": knowledge, "extra": ex.get(spec["extra"]) or ""}
        for s_idx, (ans, label) in enumerate([(ex.get(spec["right"]), 0), (ex.get(spec["halluc"]), 1)]):
            if ans and ans.strip():
                rows.append({"passage_id": qid, "sent_idx": s_idx, "sentence": ans.strip(),
                             "annotation": "right" if label == 0 else "hallucinated",
                             "label": label, "major": label})
    df = pd.DataFrame(rows)
    df["subject"] = ""          # no subject resolution in single-answer tasks
    print(f"[data] HaluEval-{task}: {df['passage_id'].nunique()} items, {len(df)} rows, "
          f"{df['label'].mean():.1%} hallucinated")
    return df, evidence

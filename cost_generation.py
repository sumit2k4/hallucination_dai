"""
Reference timings for the LLM-side costs on the same GPU:

  * generation throughput of an open instruct model (Qwen2.5-3B-Instruct) producing
    biography passages of the benchmark's length, as a reference for the cost of
    drawing resamples;
  * seconds per judge prompt (fixed SelfCheck prompt) and per MiniCheck pair.

    python cost_generation.py

Updates outputs/cost_measurements.json in place.
"""
from __future__ import annotations
import os, sys, json, time
import numpy as np
import pandas as pd  # noqa: F401  (loaded before torch)
from data_loader import load_sentence_table
import torch

import config
from context import add_subjects
from signals_llm import YesNoJudge
from signals_minicheck import MiniCheck


def main():
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    path = os.path.join(config.OUT_DIR, "cost_measurements.json")
    c = json.load(open(path))
    df, ev = load_sentence_table(); df = add_subjects(df, ev)
    pids = sorted(df["passage_id"].unique())
    rng = np.random.default_rng(0); sub = sorted(rng.choice(pids, 12, replace=False).tolist())

    mc = MiniCheck()
    docs, claims = [], []
    for pid in sub:
        g = df[df["passage_id"] == pid]
        for s in g["sentence"]:
            for smp in ev[pid]["samples"][:5]:
                docs.append(smp); claims.append(s)
    mc.p_unsupported(docs[:16], claims[:16]); torch.cuda.synchronize()
    t0 = time.perf_counter(); mc.p_unsupported(docs, claims); torch.cuda.synchronize()
    c["sec_per_pair_minicheck"] = (time.perf_counter() - t0) / len(docs)
    del mc; torch.cuda.empty_cache()

    judge = YesNoJudge()
    judge.p_no(docs[:8], claims[:8]); torch.cuda.synchronize()
    t0 = time.perf_counter(); judge.p_no(docs[:240], claims[:240]); torch.cuda.synchronize()
    c["sec_per_prompt_judge"] = (time.perf_counter() - t0) / 240
    c["judge_prompt_tokens_mean"] = float(np.mean([len(judge.tok(judge._chat(d, s)).input_ids) for d, s in zip(docs[:240], claims[:240])]))

    tok, model = judge.tok, judge.model
    n_new = int(round(c["resample_tokens_mean"])); total_tok, total_s = 0, 0.0
    for i, pid in enumerate(sub[:6]):
        subject = df[df["passage_id"] == pid]["subject"].iloc[0]
        msgs = [{"role": "user", "content": f"This is a Wikipedia passage about {subject}:"}]
        enc = tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), return_tensors="pt").to(judge.device)
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=n_new, min_new_tokens=n_new, do_sample=True, temperature=1.0)
        torch.cuda.synchronize(); dt = time.perf_counter() - t0
        if i > 0:                                        # first call is warm-up
            total_tok += out.shape[1] - enc.input_ids.shape[1]; total_s += dt
    c["generation_tokens_per_sec"] = total_tok / total_s
    c["generation_reference_model"] = judge.name
    json.dump(c, open(path, "w"), indent=2)
    print(json.dumps(c, indent=2)); print("COST GENERATION DONE")


if __name__ == "__main__":
    main()

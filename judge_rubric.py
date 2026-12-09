"""
Task-specific rubric variant of the LLM judge baselines.

The fixed SelfCheckGPT prompt ("Is the sentence supported by the context
above?") does not tell the judge what counts as support.  To test whether the
judge baselines are disadvantaged by this under-specified instruction, the
same Qwen2.5-3B-Instruct judge is re-run with an explicit, task-specific
rubric: what must be verified, how absent details are treated, and what is to
be ignored.  Evidence, retrieval and scoring (P(No) from the next-token
distribution) are identical to the fixed-prompt baselines.

    python judge_rubric.py --task wikibio            # grounded judge, rubric
    python judge_rubric.py --task qa
    python judge_rubric.py --task dialogue
    python judge_rubric.py --task wikibio --selfcheck   # SelfCheck-Prompt, rubric (K = 10)
"""
from __future__ import annotations
import os, sys, argparse
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

import config
from checkpoint import resumable_by_passage
from context import retrieval_query, decontextualize
from data_loader import load_sentence_table, load_transfer_table
from signals_retrieval import _build_corpus, EvidenceIndex
from signals_llm import YesNoJudge

RUBRIC = {
 "wikibio": (
    "You are verifying one sentence of a biography of {subject} against reference evidence.\n\n"
    "Evidence: {context}\n\nSentence: {sentence}\n\n"
    "Judging criteria:\n"
    "1. Every person, organisation, place, date, number, title, occupation and event named in the sentence "
    "must be stated in, or directly implied by, the evidence.\n"
    "2. A detail that the evidence does not mention counts as NOT supported, even if it sounds plausible.\n"
    "3. A detail that the evidence contradicts counts as NOT supported.\n"
    "4. Ignore differences in wording, style and level of detail.\n\n"
    "Is every factual detail of the sentence supported by the evidence? Answer Yes or No."),
 "selfcheck": (
    "You are verifying one sentence of a biography of {subject} against a second, independently written "
    "passage about the same person.\n\n"
    "Reference passage: {context}\n\nSentence: {sentence}\n\n"
    "Judging criteria:\n"
    "1. Every person, organisation, place, date, number, title, occupation and event named in the sentence "
    "must be stated in, or directly implied by, the reference passage.\n"
    "2. A detail that the reference passage does not mention counts as NOT supported, even if it sounds plausible.\n"
    "3. A detail that the reference passage contradicts counts as NOT supported.\n"
    "4. Ignore differences in wording, style and level of detail.\n\n"
    "Is every factual detail of the sentence supported by the reference passage? Answer Yes or No."),
 "qa": (
    "You are verifying an answer to a question against a knowledge passage.\n\n"
    "Knowledge: {context}\n\nQuestion: {extra}\n\nAnswer: {sentence}\n\n"
    "Judging criteria:\n"
    "1. The answer must address the question that was asked.\n"
    "2. Every fact stated in the answer must be stated in, or directly implied by, the knowledge.\n"
    "3. An answer that adds facts absent from the knowledge, or that contradicts it, is NOT supported.\n"
    "4. Ignore the wording and the length of the answer.\n\n"
    "Is the answer fully supported by the knowledge? Answer Yes or No."),
 "dialogue": (
    "You are verifying a chatbot response in a conversation against a knowledge passage.\n\n"
    "Knowledge: {context}\n\nConversation so far: {extra}\n\nResponse: {sentence}\n\n"
    "Judging criteria:\n"
    "1. Only factual claims matter; greetings, opinions and conversational filler are ignored.\n"
    "2. Every factual claim in the response must be stated in, or directly implied by, the knowledge.\n"
    "3. A single factual claim that is absent from the knowledge, or contradicted by it, makes the response NOT supported.\n\n"
    "Are all factual claims of the response supported by the knowledge? Answer Yes or No."),
}


@torch.no_grad()
def p_no(judge, prompts):
    """P(No) normalised over {Yes, No} for fully formatted user prompts."""
    chats = [judge.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                           add_generation_prompt=True) for p in prompts]
    out = np.zeros(len(chats))
    for i in range(0, len(chats), config.PROMPT_BATCH):
        enc = judge.tok(chats[i:i + config.PROMPT_BATCH], return_tensors="pt", padding=True,
                        truncation=True, max_length=1280).to(judge.device)
        try:
            logits = judge.model(**enc, logits_to_keep=1).logits[:, -1, :].float()
        except TypeError:
            logits = judge.model(**enc).logits[:, -1, :].float()
        lp = torch.log_softmax(logits, dim=-1)
        yes = torch.logsumexp(lp[:, judge.yes_ids], dim=-1); no = torch.logsumexp(lp[:, judge.no_ids], dim=-1)
        out[i:i + len(enc.input_ids)] = torch.sigmoid(no - yes).cpu().numpy()
    return out


def _clip(text, n=350):
    return " ".join(text.replace("\n", " ").split()[:n])


def run(task, selfcheck):
    wikibio = task == "wikibio"
    if wikibio:
        df = pd.read_parquet(os.path.join(config.CACHE_DIR, "signals_wikibio.parquet"))
        _, evidence = load_sentence_table()
        config.CHECKPOINT_PREFIX, config.DECONTEXTUALIZE = "", True
    else:
        df = pd.read_parquet(os.path.join(config.CACHE_DIR, f"signals_{task}.parquet"))
        _, evidence = load_transfer_table(task)
        config.CHECKPOINT_PREFIX, config.DECONTEXTUALIZE = f"{task}_", False
    df = df[[c for c in ["passage_id", "sent_idx", "sentence", "label", "subject"] if c in df.columns]].copy()
    if "subject" not in df.columns:
        df["subject"] = ""
    col = "selfcheck_prompt_rubric" if selfcheck else "llm_judge_rubric"

    def make_models():
        return {"judge": YesNoJudge(),
                "encoder": SentenceTransformer(config.RETRIEVER_MODEL, device=str(config.DEVICE))}

    def compute_passage(pid, g, m):
        sents = g["sentence"].tolist(); subject = g["subject"].iloc[0] or "the subject"
        hyps = [decontextualize(s, g["subject"].iloc[0]) for s in sents]
        extra = _clip(evidence[pid].get("extra", "") or "", 200)
        if selfcheck:
            samples = [s for s in evidence[pid]["samples"][:config.PROMPT_SAMPLES] if s.strip()]
            prompts = [RUBRIC["selfcheck"].format(subject=subject, context=_clip(smp), sentence=s)
                       for s in sents for smp in samples]
            g[col] = p_no(m["judge"], prompts).reshape(len(sents), len(samples)).mean(1) if samples else 0.5
            return g
        corpus = _build_corpus(evidence[pid])
        if not corpus:
            g[col] = 0.5; return g
        idx = EvidenceIndex(m["encoder"], corpus)
        S, I = idx.search([retrieval_query(s, g["subject"].iloc[0]) for s in sents], config.RETRIEVAL_TOPK)
        ctx = [_clip(" ".join(corpus[j] for j in I[si])) for si in range(len(sents))]
        prompts = [RUBRIC[task].format(subject=subject, context=c, sentence=h, extra=extra) for c, h in zip(ctx, hyps)]
        g[col] = p_no(m["judge"], prompts)
        return g

    out = resumable_by_passage(df, "rubric_selfcheck" if selfcheck else "rubric_grounded", make_models, compute_passage)
    name = f"rubric_{task}{'_selfcheck' if selfcheck else ''}.parquet"
    out[["passage_id", "sent_idx", col]].to_parquet(os.path.join(config.CACHE_DIR, name))
    from sklearn.metrics import average_precision_score, roc_auc_score
    y = out["label"]
    print(f"[rubric] {task} {col}: AUC-PR {average_precision_score(y, out[col]):.4f}  AUROC {roc_auc_score(y, out[col]):.4f}")
    print(f"RUBRIC {task} {'selfcheck' if selfcheck else 'grounded'} DONE")


if __name__ == "__main__":
    try:
        sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["wikibio", "qa", "dialogue"], default="wikibio")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    run(a.task, a.selfcheck)

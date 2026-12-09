"""
MiniCheck baseline (Tang, Laban & Durrett, EMNLP 2024): a DeBERTa-v3-large
fact-checker trained on synthetic grounding data, state of the art on the
LLM-AggreFact benchmark.  Input: (document, claim) -> P(supported).

  minicheck_grounded     1 - P(supported | retrieved external evidence)
  minicheck_consistency  mean over K samples of 1 - P(supported | sample)
                         (MiniCheck used as a SelfCheck-style consistency scorer)

The checkpoint is shipped as pytorch_model.bin only; transformers>=5 refuses
.bin on torch<2.6, so we download it once and convert to safetensors.
"""
from __future__ import annotations
import os, glob
import numpy as np
import torch
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sentence_transformers import SentenceTransformer

import config
from checkpoint import resumable_by_passage
from context import retrieval_query, decontextualize
from signals_retrieval import _build_corpus, EvidenceIndex


def _ensure_safetensors(repo):
    d = snapshot_download(repo)
    st = os.path.join(d, "model.safetensors")
    if not os.path.exists(st):
        b = os.path.join(d, "pytorch_model.bin")
        sd = torch.load(b, map_location="cpu", weights_only=True)
        sd = {k: v.contiguous().clone() for k, v in sd.items() if isinstance(v, torch.Tensor)}
        save_file(sd, st, metadata={"format": "pt"})
        print(f"[minicheck] converted {b} -> safetensors")
    return d


class MiniCheck:
    def __init__(self, repo=config.MINICHECK_MODEL, device=config.DEVICE, batch=16):
        d = _ensure_safetensors(repo)
        self.tok = AutoTokenizer.from_pretrained(d)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            d, use_safetensors=True).eval().to(device)
        self.device, self.batch = device, batch
        print(f"[minicheck] {repo} ready on {device}")

    @torch.no_grad()
    def p_unsupported(self, docs, claims):
        out = np.zeros(len(docs))
        for i in range(0, len(docs), self.batch):
            enc = self.tok(docs[i:i + self.batch], claims[i:i + self.batch], return_tensors="pt",
                           padding=True, truncation=True, max_length=512).to(self.device)
            p = torch.softmax(self.model(**enc).logits, dim=-1).float().cpu().numpy()
            out[i:i + len(p)] = 1.0 - p[:, 1]        # label 1 = supported
        return out


def compute_minicheck_signals(df, passage_evidence, with_consistency=True):
    def make_models():
        return {"mc": MiniCheck(),
                "encoder": SentenceTransformer(config.RETRIEVER_MODEL, device=str(config.DEVICE))}

    def compute_passage(pid, g, m):
        sents   = g["sentence"].tolist()
        subject = g["subject"].iloc[0] if "subject" in g.columns else ""
        hyps    = [decontextualize(s, subject) for s in sents]
        corpus  = _build_corpus(passage_evidence[pid])
        if corpus:
            idx = EvidenceIndex(m["encoder"], corpus)
            S, I = idx.search([retrieval_query(s, subject) for s in sents], config.RETRIEVAL_TOPK)
            docs = [" ".join(corpus[j] for j in I[si]) for si in range(len(sents))]
            g["minicheck_grounded"] = m["mc"].p_unsupported(docs, hyps)
        else:
            g["minicheck_grounded"] = 0.5
        if with_consistency:
            samples = [s for s in passage_evidence[pid]["samples"][:config.PROMPT_SAMPLES] if s.strip()]
            if samples:
                docs = [smp for _ in sents for smp in samples]
                cl   = [s for s in sents for _ in samples]
                P = m["mc"].p_unsupported(docs, cl).reshape(len(sents), len(samples))
                g["minicheck_consistency"] = P.mean(1)
            else:
                g["minicheck_consistency"] = 0.5
        return g

    return resumable_by_passage(df, "minicheck", make_models, compute_passage)

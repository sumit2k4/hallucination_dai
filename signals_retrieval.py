"""
Retrieval-grounded verification (S2).  Compared with the earlier six-signal detector:

  * Queries and hypotheses are decontextualised (context.py, component C1).
  * Soft evidence aggregation (component C2).  v2 kept only the *max*
    entailment / contradiction over the top-k chunks, which is brittle when the
    top chunk is off-topic.  v3 additionally reports
        ret_ent_mean     mean entailment over the top-k chunks
        ret_ent_soft     similarity-softmax-weighted entailment (soft attention)
        ret_con_soft     similarity-softmax-weighted contradiction
        ret_neutral_max  max "neutral" probability (unsupported but not refuted)
        ret_sim_max / ret_sim_mean   retrieval confidence (cosine similarity),
    so the fusion model can discount NLI verdicts made on weakly relevant
    evidence.  The v2 columns (retrieval_contradiction, retrieval_entailment)
    are kept unchanged for backward comparison.
"""
from __future__ import annotations
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
import faiss
from transformers import AutoTokenizer, AutoModelForSequenceClassification

import config
from checkpoint import resumable_by_passage
from context import retrieval_query, decontextualize


class NLIScorer:
    """Premise=evidence, Hypothesis=claim. Returns (p_entail, p_neutral, p_contradict)."""
    def __init__(self, model_name=config.GROUNDING_NLI_MODEL, device=config.DEVICE, batch=16):
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).eval().to(device)
        self.device, self.batch = device, batch
        id2label = {int(k): v.lower() for k, v in self.model.config.id2label.items()}
        self.ent_idx = next((i for i, l in id2label.items() if "entail" in l), 0)
        self.con_idx = next((i for i, l in id2label.items() if "contradict" in l),
                            self.model.config.num_labels - 1)
        self.neu_idx = next((i for i, l in id2label.items() if "neutral" in l), None)

    @torch.no_grad()
    def score(self, premises, hypotheses):
        ents, neus, cons = [], [], []
        for i in range(0, len(premises), self.batch):
            inp = self.tok(premises[i:i + self.batch], hypotheses[i:i + self.batch],
                           return_tensors="pt", padding=True, truncation=True,
                           max_length=512).to(self.device)
            p = torch.softmax(self.model(**inp).logits, dim=-1).float().cpu().numpy()
            ents.append(p[:, self.ent_idx]); cons.append(p[:, self.con_idx])
            neus.append(p[:, self.neu_idx] if self.neu_idx is not None
                        else 1 - p[:, self.ent_idx] - p[:, self.con_idx])
        return np.concatenate(ents), np.concatenate(neus), np.concatenate(cons)


def _chunk(text, w=None):
    w = w or config.CHUNK_WORDS
    toks = text.split()
    if not toks:
        return []
    step = max(1, w // 2)
    return [" ".join(toks[i:i + w]) for i in range(0, len(toks), step)]


def _build_corpus(evidence):
    chunks = []
    if config.RETRIEVAL_CORPUS in ("wiki", "both"):
        chunks += _chunk(evidence.get("wiki", "") or "")
    if config.RETRIEVAL_CORPUS in ("samples", "both"):
        for s in evidence.get("samples", []):
            chunks += _chunk(s)
    return [c for c in chunks if c.strip()]


class EvidenceIndex:
    """Dense FAISS index over a per-passage evidence corpus."""
    def __init__(self, encoder, corpus):
        self.corpus = corpus
        emb = encoder.encode(corpus, convert_to_numpy=True, normalize_embeddings=True)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb.astype(np.float32))
        self.encoder = encoder

    def search(self, queries, k):
        q = self.encoder.encode(queries, convert_to_numpy=True,
                                normalize_embeddings=True).astype(np.float32)
        k = min(k, len(self.corpus))
        S, I = self.index.search(q, k)
        return S, I


def soft_aggregate(sim, ent, neu, con, temp=0.1):
    """Similarity-softmax weighted NLI probabilities over retrieved chunks."""
    w = np.exp((sim - sim.max()) / temp); w = w / w.sum()
    return {
        "retrieval_entailment":    float(1.0 - ent.max()),
        "retrieval_contradiction": float(con.max()),
        "ret_ent_mean":            float(ent.mean()),
        "ret_ent_soft":            float((w * ent).sum()),
        "ret_con_soft":            float((w * con).sum()),
        "ret_neutral_max":         float(neu.max()),
        "ret_sim_max":             float(sim.max()),
        "ret_sim_mean":            float(sim.mean()),
    }


NEUTRAL_ROW = {"retrieval_entailment": 0.5, "retrieval_contradiction": 0.5, "ret_ent_mean": 0.5,
               "ret_ent_soft": 0.5, "ret_con_soft": 0.5, "ret_neutral_max": 0.5,
               "ret_sim_max": 0.0, "ret_sim_mean": 0.0}


def compute_retrieval_signals(df, passage_evidence):
    def make_models():
        return {"encoder": SentenceTransformer(config.RETRIEVER_MODEL, device=str(config.DEVICE)),
                "nli": NLIScorer()}

    def compute_passage(pid, g, m):
        sents   = g["sentence"].tolist()
        subject = g["subject"].iloc[0] if "subject" in g.columns else ""
        corpus  = _build_corpus(passage_evidence[pid])
        rows = []
        if not corpus:
            rows = [dict(NEUTRAL_ROW) for _ in sents]
        else:
            idx = EvidenceIndex(m["encoder"], corpus)
            queries = [retrieval_query(s, subject) for s in sents]
            hyps    = [decontextualize(s, subject) for s in sents]
            S, I = idx.search(queries, config.RETRIEVAL_TOPK)
            for si in range(len(sents)):
                ev = [corpus[j] for j in I[si]]
                e, n, c = m["nli"].score(ev, [hyps[si]] * len(ev))
                rows.append(soft_aggregate(S[si], e, n, c))
        for k in NEUTRAL_ROW:
            g[k] = [r[k] for r in rows]
        return g

    return resumable_by_passage(df, "retrieval", make_models, compute_passage)

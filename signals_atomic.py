"""
Atomic-fact verification (S3) + structured entity signal (S4).  Details:

  * The sentence is decontextualised before decomposition and every atom that
    starts with a pronoun is resolved to the passage subject (component C1).
  * Besides the mean unsupportedness (v2), the *worst* atom is reported
    (atomic_max_unsup: one fabricated detail is enough to make a sentence
    non-factual) together with the number of atoms (atomic_n).
  * Entity signal additionally exposes the number of salient entities.
"""
from __future__ import annotations
import numpy as np
from sentence_transformers import SentenceTransformer

import config
from checkpoint import resumable_by_passage
from context import nlp, decontextualize, retrieval_query
from signals_retrieval import NLIScorer, _build_corpus, EvidenceIndex

_ENT_TYPES = {"PERSON", "DATE", "GPE", "ORG", "NORP", "LOC", "FAC", "EVENT", "CARDINAL", "WORK_OF_ART"}


def decompose_rule_based(sentence):
    """Split a sentence into short atomic claims (one per finite-verb clause)."""
    doc = nlp()(sentence)
    atoms = []
    for sent in doc.sents:
        root = sent.root
        verbs = [root] + [c for c in root.conjuncts if c.pos_ == "VERB"]
        for v in verbs:
            span_tokens = sorted({v} | set(v.subtree), key=lambda t: t.i)
            text = " ".join(t.text for t in span_tokens).strip()
            if len(text.split()) >= 3:
                atoms.append(text)
    if not atoms:
        atoms = [sentence]
    seen, out = set(), []
    for a in atoms:
        a = a[:300]
        if a.lower() not in seen:
            seen.add(a.lower()); out.append(a)
    return out[:6]


def entity_stats(sentence, evidence_text):
    ents = [e.text for e in nlp()(sentence).ents if e.label_ in _ENT_TYPES]
    if not ents:
        return 0.0, 0
    ev = evidence_text.lower()
    missing = sum(1 for e in ents if e.lower() not in ev)
    return missing / len(ents), len(ents)


def compute_atomic_signals(df, passage_evidence):
    def make_models():
        return {"encoder": SentenceTransformer(config.RETRIEVER_MODEL, device=str(config.DEVICE)),
                "nli": NLIScorer()}

    def compute_passage(pid, g, m):
        sents   = g["sentence"].tolist()
        subject = g["subject"].iloc[0] if "subject" in g.columns else ""
        corpus  = _build_corpus(passage_evidence[pid])
        ev_blob = " ".join(corpus)
        idx = EvidenceIndex(m["encoder"], corpus) if corpus else None

        a_mean, a_max, a_n, kg, n_ent = [], [], [], [], []
        for sent in sents:
            s_dc = decontextualize(sent, subject)
            km, ne = entity_stats(s_dc, ev_blob)
            kg.append(km); n_ent.append(ne)
            atoms = [decontextualize(a, subject) for a in decompose_rule_based(s_dc)]
            a_n.append(len(atoms))
            if idx is None or not atoms:
                a_mean.append(0.5); a_max.append(0.5); continue
            S, I = idx.search([retrieval_query(a, subject) for a in atoms], config.RETRIEVAL_TOPK)
            unsup = []
            for ai, atom in enumerate(atoms):
                ev = [corpus[j] for j in I[ai]]
                e, n, c = m["nli"].score(ev, [atom] * len(ev))
                unsup.append(0.5 * (1.0 - float(e.max())) + 0.5 * float(c.max()))
            a_mean.append(float(np.mean(unsup))); a_max.append(float(np.max(unsup)))

        g["atomic_unsupported"] = a_mean
        g["atomic_max_unsup"]   = a_max
        g["atomic_n"]           = a_n
        g["kg_entity_mismatch"] = kg
        g["n_entities"]         = n_ent
        return g

    return resumable_by_passage(df, "atomic", make_models, compute_passage)

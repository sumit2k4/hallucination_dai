"""
Claim decontextualisation (component C1).

Sentences inside a generated biography are heavily anaphoric ("He was born in
...", "His father was ..."). Verified in isolation, such a sentence loses its
subject, so both dense retrieval and NLI see an under-specified claim.  We
recover the passage subject once (first PERSON entity of the opening sentence,
falling back to the leading noun phrase) and

  * replace a sentence-initial pronoun by the subject   -> NLI hypothesis
  * prefix the subject to the retrieval query           -> retrieval

Nothing is changed for sentences that already name the subject.  This follows
the decontextualisation principle of Choi et al. (TACL 2021) and the entity
prefixing used in FActScore, implemented with rules (no LLM call).
"""
from __future__ import annotations
import re
import spacy
import config

_NLP = None
def nlp():
    global _NLP
    if _NLP is None:
        _NLP = spacy.load(config.SPACY_MODEL, disable=["lemmatizer"])
    return _NLP


_PRON_SUBJ = {"he", "she", "they", "it"}
_PRON_POSS = {"his", "her", "their", "its"}
_NAME_RE = r"^([A-Z][^()]*?)(?:\s*\(|\s+was\b|\s+is\b|,)"


def passage_subject(first_sentence: str, wiki_text: str = "") -> str:
    """Name of the entity the passage is about."""
    doc = nlp()(first_sentence)
    for e in doc.ents:
        if e.label_ == "PERSON":
            return e.text.strip()
    for e in doc.ents:                       # organisations / places also occur
        if e.label_ in {"ORG", "GPE", "FAC", "WORK_OF_ART"}:
            return e.text.strip()
    m = re.match(_NAME_RE, first_sentence)
    if m and 1 <= len(m.group(1).split()) <= 6:
        return m.group(1).strip()
    if wiki_text:
        m = re.match(_NAME_RE, wiki_text)
        if m and 1 <= len(m.group(1).split()) <= 6:
            return m.group(1).strip()
    return " ".join(first_sentence.split()[:2])


def mentions_subject(sentence: str, subject: str) -> bool:
    toks = [t for t in re.findall(r"[A-Za-z]+", subject) if len(t) > 2]
    low = sentence.lower()
    return any(t.lower() in low for t in toks)


def decontextualize(sentence: str, subject: str) -> str:
    """Resolve a sentence-initial pronoun to the passage subject."""
    if not config.DECONTEXTUALIZE or not subject:
        return sentence
    s = sentence.strip()
    m = re.match(r"^(\w+)(\b.*)$", s, flags=re.S)
    if not m:
        return s
    first, rest = m.group(1), m.group(2)
    fl = first.lower()
    if fl in _PRON_SUBJ:
        return subject + rest
    if fl in _PRON_POSS:
        return subject + "'s" + rest
    return s


def retrieval_query(sentence: str, subject: str) -> str:
    """Query used for dense retrieval: subject-prefixed decontextualised sentence."""
    s = decontextualize(sentence, subject)
    if config.DECONTEXTUALIZE and subject and not mentions_subject(s, subject):
        return f"{subject}: {s}"
    return s


def add_subjects(df, passage_evidence):
    """Attach a 'subject' column (one per passage) to the sentence table."""
    subj = {}
    for pid, g in df.groupby("passage_id"):
        first = g.sort_values("sent_idx")["sentence"].iloc[0]
        subj[pid] = passage_subject(first, passage_evidence[pid].get("wiki", "") or "")
    df = df.copy()
    df["subject"] = df["passage_id"].map(subj)
    return df

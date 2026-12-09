"""
Sampling-consistency signals (S1).  Compared with the earlier six-signal detector:

  * The full K = 20 resamples shipped with WikiBio-GPT3 are scored, and the
    per-sample contradiction matrix is kept (stored as a list column), so the
    signal is no longer a single mean but a *distribution* over samples:
        nli_mean (== SelfCheck-NLI), nli_std, nli_max, nli_min,
        nli_frac (share of samples that contradict, p > 0.5),
        nli_entropy (binary entropy of nli_frac)                 [component C3]
  * The K-sweep columns selfcheck_nli_k{K} (prefix means) are produced for free
    and feed the sample-efficiency analysis.
  * Scoring is batched over the K samples (mathematically identical to the
    vendored SelfCheckNLI, ~15x faster).

The SelfCheck-NGram baseline is unchanged (vendored implementation).
"""
from __future__ import annotations
import os
import numpy as np
import torch
from transformers import DebertaV2Tokenizer, DebertaV2ForSequenceClassification

import config
from checkpoint import resumable_by_passage
from selfcheckgpt.modeling_selfcheck import SelfCheckNgram


def _local_snapshot(name):
    """Use the cached snapshot directory when it already holds safetensors weights
    (the checkpoint is published as .bin only and is converted once locally)."""
    try:
        from huggingface_hub import snapshot_download
        d = snapshot_download(name, local_files_only=True)
        return d if os.path.exists(os.path.join(d, "model.safetensors")) else name
    except Exception:
        return name


class BatchedSelfCheckNLI:
    """Exact SelfCheck-NLI scoring, batched. P(contradiction) normalised over
    {entailment, contradiction} (neutral removed by the checkpoint)."""
    def __init__(self, model_name=config.NLI_MODEL, device=config.DEVICE, batch=16):
        model_name = _local_snapshot(model_name)
        self.tok = DebertaV2Tokenizer.from_pretrained(model_name)
        self.model = DebertaV2ForSequenceClassification.from_pretrained(
            model_name, use_safetensors=True).eval().to(device)
        self.device, self.batch = device, batch

    @torch.no_grad()
    def matrix(self, sentences, samples):
        """Return (n_sent, n_samples) matrix of P(contradiction)."""
        pairs = [(s, p) for s in sentences for p in samples]
        out = np.zeros(len(pairs))
        for i in range(0, len(pairs), self.batch):
            chunk = pairs[i:i + self.batch]
            inp = self.tok(text=[a for a, _ in chunk], text_pair=[b for _, b in chunk],
                           padding="longest", truncation=True, max_length=512,
                           return_tensors="pt", return_token_type_ids=True).to(self.device)
            probs = torch.softmax(self.model(**inp).logits, dim=-1)[:, 1]
            out[i:i + len(chunk)] = probs.float().cpu().numpy()
        return out.reshape(len(sentences), len(samples))


def _entropy(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(p * np.log2(p) + (1 - p) * np.log2(1 - p)))


def moments_from_matrix(M):
    """Per-sentence distributional statistics from a (n_sent, K) matrix."""
    cols = {
        "selfcheck_nli": M.mean(1),
        "nli_std":  M.std(1),
        "nli_max":  M.max(1),
        "nli_min":  M.min(1),
        "nli_frac": (M > 0.5).mean(1),
    }
    cols["nli_entropy"] = np.array([_entropy(f) for f in cols["nli_frac"]])
    for k in config.K_SWEEP:
        k2 = min(k, M.shape[1])
        cols[f"selfcheck_nli_k{k}"] = M[:, :k2].mean(1)
    return cols


def compute_consistency_signals(df, passage_evidence):
    def make_models():
        return {"nli": BatchedSelfCheckNLI(), "ngram": SelfCheckNgram(n=1)}

    def compute_passage(pid, g, m):
        sents   = g["sentence"].tolist()
        samples = [s for s in passage_evidence[pid]["samples"][:config.CONSISTENCY_SAMPLES]
                   if s and s.strip()]
        passage = passage_evidence[pid]["gpt3_text"]
        if not samples:
            g["selfcheck_nli"] = 0.5; g["nli_std"] = 0.0; g["nli_max"] = 0.5
            g["nli_min"] = 0.5; g["nli_frac"] = 0.5; g["nli_entropy"] = 1.0
            for k in config.K_SWEEP: g[f"selfcheck_nli_k{k}"] = 0.5
            g["nli_matrix"] = [[0.5]] * len(sents)
            g["selfcheck_ngram_raw"] = 0.0
            return g
        M = m["nli"].matrix(sents, samples)
        for k, v in moments_from_matrix(M).items():
            g[k] = v
        g["nli_matrix"] = [row.tolist() for row in M]
        ng = m["ngram"].predict(sentences=sents, passage=passage, sampled_passages=samples)
        g["selfcheck_ngram_raw"] = [float(x) for x in ng["sent_level"]["avg_neg_logprob"]]
        return g

    out = resumable_by_passage(df, "consistency", make_models, compute_passage)
    ng = out["selfcheck_ngram_raw"].to_numpy(dtype=float)
    out["selfcheck_ngram"] = (ng - ng.min()) / (np.ptp(ng) + 1e-9)
    return out.drop(columns=["selfcheck_ngram_raw"])

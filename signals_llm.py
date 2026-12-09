"""
LLM-prompt baselines with an open instruct model (Qwen2.5-3B-Instruct):

  * SelfCheck-Prompt (Manakul et al., 2023) -- the strongest SelfCheckGPT
    variant: "Context: <sample>  Sentence: <s>  Is the sentence supported by the
    context? Yes/No", averaged over K sampled passages.
  * LLM-Judge (grounded) -- the same prompt but with the retrieved external
    evidence as context (RAG-faithfulness judge; cf. RAGAS / FacTool style).

Instead of parsing a generated "Yes"/"No" string (0/1 per sample), we read the
next-token distribution and use P(No) / (P(Yes)+P(No)), a continuous score that
is strictly more informative and needs a single forward pass per prompt.
"""
from __future__ import annotations
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer

import config
from checkpoint import resumable_by_passage
from context import retrieval_query, decontextualize
from signals_retrieval import _build_corpus, EvidenceIndex

PROMPT = ("Context: {context}\n\nSentence: {sentence}\n\n"
          "Is the sentence supported by the context above? Answer Yes or No.")


class YesNoJudge:
    def __init__(self, model_name=None, device=config.DEVICE):
        names = [model_name or config.PROMPT_LLM_MODEL, config.PROMPT_LLM_FALLBACK]
        last = None
        for name in names:
            try:
                self.tok = AutoTokenizer.from_pretrained(name, padding_side="left")
                self.model = AutoModelForCausalLM.from_pretrained(
                    name, dtype=torch.float16).eval().to(device)
                self.name = name
                break
            except Exception as e:      # e.g. CUDA OOM on the larger model
                last = e
                torch.cuda.empty_cache()
                print(f"[llm] could not load {name}: {type(e).__name__}: {str(e)[:120]}")
        else:
            raise last
        self.device = device
        if self.tok.pad_token is None:
            self.tok.pad_token = self.tok.eos_token
        self.yes_ids = self._ids(["Yes", " Yes", "yes"])
        self.no_ids  = self._ids(["No", " No", "no"])
        print(f"[llm] {self.name} ready on {device}")

    def _ids(self, words):
        ids = set()
        for w in words:
            t = self.tok.encode(w, add_special_tokens=False)
            if len(t) == 1:
                ids.add(t[0])
        return sorted(ids)

    def _chat(self, context, sentence):
        msgs = [{"role": "user", "content": PROMPT.format(context=context, sentence=sentence)}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def p_no(self, contexts, sentences, max_ctx_words=350):
        """P(No) normalised over {Yes, No} for each (context, sentence) pair."""
        prompts = [self._chat(" ".join(c.replace("\n", " ").split()[:max_ctx_words]), s)
                   for c, s in zip(contexts, sentences)]
        out = np.zeros(len(prompts))
        for i in range(0, len(prompts), config.PROMPT_BATCH):
            enc = self.tok(prompts[i:i + config.PROMPT_BATCH], return_tensors="pt",
                           padding=True, truncation=True, max_length=1024).to(self.device)
            # logits_to_keep=1 -> only the last position is projected to the vocabulary
            # (avoids a batch x seq x 151k fp16 tensor on an 8 GB card)
            try:
                logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            except TypeError:
                logits = self.model(**enc).logits[:, -1, :].float()
            lp = torch.log_softmax(logits, dim=-1)
            yes = torch.logsumexp(lp[:, self.yes_ids], dim=-1)
            no  = torch.logsumexp(lp[:, self.no_ids], dim=-1)
            out[i:i + len(enc.input_ids)] = torch.sigmoid(no - yes).cpu().numpy()
        return out


def compute_llm_signals(df, passage_evidence, with_selfcheck=True):
    def make_models():
        return {"judge": YesNoJudge(),
                "encoder": SentenceTransformer(config.RETRIEVER_MODEL, device=str(config.DEVICE))}

    def compute_passage(pid, g, m):
        sents   = g["sentence"].tolist()
        subject = g["subject"].iloc[0] if "subject" in g.columns else ""
        hyps    = [decontextualize(s, subject) for s in sents]
        # --- SelfCheck-Prompt over K sampled passages -------------------------
        if with_selfcheck:
            samples = [s for s in passage_evidence[pid]["samples"][:config.PROMPT_SAMPLES] if s.strip()]
            if samples:
                ctx = [smp for _ in sents for smp in samples]
                sn  = [s for s in sents for _ in samples]
                P = m["judge"].p_no(ctx, sn).reshape(len(sents), len(samples))
                g["selfcheck_prompt"] = P.mean(1)
            else:
                g["selfcheck_prompt"] = 0.5
        # --- grounded judge over retrieved evidence ---------------------------
        corpus = _build_corpus(passage_evidence[pid])
        if corpus:
            idx = EvidenceIndex(m["encoder"], corpus)
            S, I = idx.search([retrieval_query(s, subject) for s in sents], config.RETRIEVAL_TOPK)
            ctx = [" ".join(corpus[j] for j in I[si]) for si in range(len(sents))]
            g["llm_judge_grounded"] = m["judge"].p_no(ctx, hyps)
        else:
            g["llm_judge_grounded"] = 0.5
        return g

    return resumable_by_passage(df, "llm", make_models, compute_passage)

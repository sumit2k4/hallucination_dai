"""
Global configuration for the hybrid hallucination-detection pipeline
(context-aware, retrieval-grounded, stacked calibrated fusion + conformal
risk control).  Everything that controls models, paths and experimental
settings lives here so experiments are reproducible and easy to sweep.
"""
from __future__ import annotations
import os

# --- Windows DLL load-order workaround (numpy 2.x + pyarrow + torch cu121) ---
import pyarrow      # noqa: F401  (must precede torch)
import pandas       # noqa: F401
import sklearn      # noqa: F401
import torch

# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
ROOT      = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(ROOT, "cache")
OUT_DIR   = os.path.join(ROOT, "outputs")
os.makedirs(CACHE_DIR, exist_ok=True)
os.makedirs(OUT_DIR,   exist_ok=True)
# HF cache shared with v2 (models already downloaded there)
os.environ.setdefault("HF_HOME", os.path.join(os.path.dirname(ROOT), "hf_cache"))

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --------------------------------------------------------------------------- #
# Datasets
# --------------------------------------------------------------------------- #
DATASET_NAME  = "potsawee/wiki_bio_gpt3_hallucination"
DATASET_SPLIT = "evaluation"
NONFACTUAL_LABELS = {"minor_inaccurate", "major_inaccurate"}

# Transfer benchmarks (HaluEval)
TRANSFER_DATASET = "pminervini/HaluEval"
TRANSFER_TASKS = {
    "qa":       dict(config="qa",       right="right_answer",   halluc="hallucinated_answer",
                     knowledge="knowledge", extra="question"),
    "dialogue": dict(config="dialogue", right="right_response", halluc="hallucinated_response",
                     knowledge="knowledge", extra="dialogue_history"),
}
TRANSFER_SPLIT = "data"
TRANSFER_MAX_ITEMS = 1000          # items per task (-> 2*N rows); None = all 10k

# --------------------------------------------------------------------------- #
# Models
# --------------------------------------------------------------------------- #
NLI_MODEL           = "potsawee/deberta-v3-large-mnli"      # SelfCheck-NLI (2-class)
GROUNDING_NLI_MODEL = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"  # 3-class
RETRIEVER_MODEL     = "sentence-transformers/all-mpnet-base-v2"
SPACY_MODEL         = "en_core_web_sm"

# Open instruct LLM for SelfCheck-Prompt (strongest SelfCheckGPT variant) and the
# grounded LLM-judge baseline.  3B fits an 8 GB GPU in fp16 with short prompts.
PROMPT_LLM_MODEL    = "Qwen/Qwen2.5-3B-Instruct"
PROMPT_LLM_FALLBACK = "Qwen/Qwen2.5-1.5B-Instruct"
PROMPT_SAMPLES      = 10          # K used by SelfCheck-Prompt (cost control)
PROMPT_BATCH        = 8

# MiniCheck (Tang et al., 2024) -- recent SOTA grounded fact-checker.
MINICHECK_MODEL     = "lytang/MiniCheck-DeBERTa-v3-Large"

# --------------------------------------------------------------------------- #
# v3 methodological switches (each is an architectural-ablation axis)
# --------------------------------------------------------------------------- #
DECONTEXTUALIZE   = True     # subject injection / pronoun resolution before grounding
RETRIEVAL_CORPUS  = "wiki"   # "wiki" | "samples" | "both"
RETRIEVAL_TOPK    = 5
CHUNK_WORDS       = 40
CONSISTENCY_SAMPLES = 20     # full K shipped with the benchmark (per-sample matrix stored)
K_SWEEP           = [1, 2, 3, 5, 10, 15, 20]

# --------------------------------------------------------------------------- #
# Fusion / evaluation
# --------------------------------------------------------------------------- #
CV_FOLDS     = 5
RANDOM_STATE = 42
SEEDS        = [0, 1, 2, 3, 4]          # repeated grouped CV
FUSION_MODEL = "stack"                  # "logreg" | "gbm" | "stack"
CALIBRATE    = True
BOOTSTRAP_B  = 1000
CONFORMAL_ALPHAS = [0.05, 0.10, 0.15, 0.20]

CHECKPOINT_PREFIX = ""

# ---- feature groups --------------------------------------------------------- #
F_CONSISTENCY_V2 = ["selfcheck_nli", "selfcheck_ngram"]
F_CONSISTENCY_MOMENTS = ["nli_std", "nli_max", "nli_min", "nli_frac", "nli_entropy"]
F_RETRIEVAL_V2   = ["retrieval_contradiction", "retrieval_entailment"]
F_RETRIEVAL_SOFT = ["ret_ent_mean", "ret_ent_soft", "ret_con_soft", "ret_sim_max",
                    "ret_sim_mean", "ret_neutral_max"]
F_ATOMIC         = ["atomic_unsupported", "atomic_max_unsup", "atomic_n"]
F_ENTITY         = ["kg_entity_mismatch", "n_entities"]
F_DISCOURSE      = ["rel_pos", "sent_len", "ctx_prev_nli", "ctx_next_nli", "ctx_pass_nli",
                    "ctx_prev_atomic", "ctx_next_atomic", "ctx_pass_atomic"]
F_LLM            = ["selfcheck_prompt", "llm_judge_grounded"]
F_MINICHECK      = ["minicheck_grounded", "minicheck_consistency"]

GROUPS = {
    "S1 Consistency":      F_CONSISTENCY_V2 + F_CONSISTENCY_MOMENTS,
    "S2 Retrieval-NLI":    F_RETRIEVAL_V2 + F_RETRIEVAL_SOFT,
    "S3 Atomic-fact":      F_ATOMIC,
    "S4 Entity":           F_ENTITY,
    "S5 Discourse":        F_DISCOURSE,
}
FEATURE_COLUMNS = sum(GROUPS.values(), [])                 # main v3 hybrid (encoder-only)
FEATURE_COLUMNS_EXT = FEATURE_COLUMNS + F_LLM + F_MINICHECK  # extended hybrid
FEATURE_COLUMNS_V2  = F_CONSISTENCY_V2 + F_RETRIEVAL_V2 + ["atomic_unsupported", "kg_entity_mismatch"]

# Transfer tasks have one answer per row: no resamples, no discourse context.
# Length- and count-type features (sent_len, n_entities, atomic_n) and raw retrieval
# similarities are deliberately EXCLUDED: in HaluEval-QA correct answers are short
# spans (2.2 words on average) and hallucinated answers full sentences (10.7 words),
# so length alone reaches 96% AUC-PR -- a dataset artefact, not detection.
F_GROUNDING_NLI = ["retrieval_contradiction", "retrieval_entailment", "ret_ent_mean", "ret_ent_soft",
                   "ret_con_soft", "ret_neutral_max", "atomic_unsupported", "atomic_max_unsup",
                   "kg_entity_mismatch"]
TRANSFER_FEATURES     = ["selfcheck_nli"] + F_GROUNDING_NLI          # in-domain CV on the target task
TRANSFER_FEATURES_EXT = TRANSFER_FEATURES + ["llm_judge_grounded", "minicheck_grounded"]
ZEROSHOT_FEATURES     = F_GROUNDING_NLI                              # fitted on WikiBio, applied unchanged

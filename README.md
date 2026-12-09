# Context-aware retrieval-grounded fusion with conformal risk control for sentence-level hallucination detection

Code, fold assignments, per-sentence scores and result tables for the paper

> A. F. J. Alshammari and S. Gupta, "Context-Aware Retrieval-Grounded Fusion with Conformal Risk Control
> for Sentence-Level Hallucination Detection in Large Language Models", *Discover Artificial Intelligence*.

The detector resolves the subject of anaphoric claims, computes 28 signals per sentence
(sampling consistency, retrieval-grounded entailment, atomic-fact verification, entity
consistency, discourse context), fuses them with a stacked, isotonically calibrated combiner
trained under passage-grouped cross-validation, and selects a decision threshold by conformal
risk control with passages as the exchangeable unit.

## Contents

| Path | What it is |
|---|---|
| `config.py` | all models, paths, fixed hyperparameters and feature groups |
| `data_loader.py` | WikiBio-GPT3 and HaluEval (QA, dialogue) loaders |
| `context.py` | subject resolution and claim decontextualisation (C1) |
| `signals_consistency.py` | S1: SelfCheck-NLI contradiction matrix and its distribution statistics (C3) |
| `signals_retrieval.py` | S2: retrieval-grounded NLI with soft evidence aggregation (C2) |
| `signals_atomic.py` | S3 atomic-fact verification and S4 entity consistency |
| `features_context.py` | S5: discourse-context features (C4) |
| `signals_llm.py`, `signals_minicheck.py`, `judge_rubric.py`, `rubric_eval.py` | baselines: SelfCheck-Prompt, grounded LLM judge (fixed prompt and task rubric), MiniCheck |
| `fusion.py` | stacked calibrated fusion (C5), repeated grouped cross-validation |
| `conformal_strict.py` | conformal risk control (C6) with disjoint training / calibration / test passages |
| `metrics.py`, `stats.py` | AUC-PR, AUROC, passage correlations, cluster bootstrap, paired tests, ECE, Brier |
| `run_all.py` | computes every signal on WikiBio-GPT3 (GPU), then calls `evaluate.py` |
| `evaluate.py` | re-computes the main results from the released signals (CPU only) |
| `ablation.py` | signal-group, component, sample-budget and evidence-regime ablations |
| `evidence_noise.py` | degraded-evidence regimes (pooled index with distractors, 50% of evidence removed) |
| `run_transfer.py`, `length_matched.py` | HaluEval zero-shot / in-domain evaluation, length-stratified and length-matched |
| `cost_model.py`, `cost_generation.py`, `cost_accuracy.py` | measured per-stage latency, generation throughput and the accuracy-cost table |
| `selfcheckgpt/` | third-party SelfCheckGPT implementation (see `THIRD_PARTY.md`) |
| `cache/signals_*.parquet` | released per-sentence signals and human labels (WikiBio-GPT3, HaluEval-QA, HaluEval-Dialogue) |
| `cache/rubric_*.parquet` | per-sentence scores of the task-rubric judge |
| `outputs/folds.csv` | passage-to-fold assignment for every cross-validation seed |
| `outputs/*_scored.parquet`, `outputs/scored_sentences.parquet` | out-of-fold predictions |
| `outputs/*.csv`, `outputs/*.json` | result tables reported in the paper |

## Reproducing the results without a GPU

All tables can be re-computed from the released per-sentence signals:

```bash
pip install -r requirements.txt
python evaluate.py            # main comparison, confidence intervals, significance tests, folds
python conformal_strict.py    # conformal risk control, strict train / calibration / test split
python run_transfer.py --task qa
python run_transfer.py --task dialogue
python length_matched.py      # length-matched HaluEval subsets
```

## Re-computing the signals (GPU)

```bash
python -m spacy download en_core_web_sm
python run_all.py             # all signals on WikiBio-GPT3; checkpointed per passage
python ablation.py            # ablations (re-grounds S2-S4 for the evidence regimes)
python evidence_noise.py      # degraded-evidence regimes
python judge_rubric.py --task wikibio   # rubric judge; also --task qa / dialogue, --selfcheck
python rubric_eval.py         # scores the rubric judge
python cost_model.py          # stage latency
python cost_generation.py     # generation and judge throughput
python cost_accuracy.py       # accuracy-cost table
```

A single 8 GB GPU is sufficient. All stochastic steps use fixed seeds (`config.py`).
No hyperparameter is tuned on evaluation data; the settings in `config.py` and `fusion.py`
are fixed for every fold, seed, ablation and dataset.

## Data

* WikiBio-GPT3: <https://huggingface.co/datasets/potsawee/wiki_bio_gpt3_hallucination>
* HaluEval: <https://huggingface.co/datasets/pminervini/HaluEval>

Both are downloaded automatically by `data_loader.py`. The released signal files contain benchmark
sentences and labels, which remain under the licences of the original datasets.

## Licence

MIT (see `LICENSE`). The `selfcheckgpt/` directory is third-party code under its own MIT licence.

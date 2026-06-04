# PokerLLAMA

*The One-Person Frontier Lab — CS 153 Final Project*

Fine-tuning **Llama-3.1-8B** to play game-theory-optimal (GTO) heads-up no-limit
Texas Hold'em by distilling a **CFR equilibrium solver** into a language model —
and a careful study of *why a model that dominates an offline accuracy benchmark
can still lose in live play.*

> **Track:** Research.

---

## Overview

PokerLLAMA asks a focused question: **can a small open LLM learn a Nash-equilibrium
poker policy by supervised distillation from a solver, and does that competence
transfer from a static benchmark to live play?**

The pipeline has three layers, all in this repo:

1. **A GTO data engine** — a Rust CFR postflop solver (`solver/`, an AGPL fork of
   [b-inary/postflop-solver](https://github.com/b-inary/postflop-solver)) plus a
   live client for the GTO Wizard Researcher API. Together they generate
   solver-true (state → action) supervision.
2. **A fine-tuned policy model** — Llama-3.1-8B trained with LoRA on the resulting
   corpus, served for both offline scoring and live decision-making.
3. **An evaluation harness** — offline top-1 action accuracy vs solver-gold, and a
   live heads-up self-play simulator measuring big-blinds-per-100-hands (bb/100).

**Headline finding (honest version):** the fine-tuned model crushes the offline
benchmark — **90.6% action-type accuracy vs 27.7%** for base Llama-3.1-8B and 67%
for GPT-4.1 — yet in live self-play it *loses* to the very baselines it beats
offline. We trace this to a structural cause (greedy decoding collapses a
mixed-strategy target to its mean action), and show that two intuitive fixes make
it *worse*. The negative result is the interesting result.

---

## Problem & Motivation

Superhuman poker AIs (Libratus, DeepStack, ReBeL) exist, but they are bespoke
search systems that re-solve subgames at play time — heavy, narrow, and far from
the general-purpose LLMs that now dominate everything else. A natural frontier
question is whether a single general model can simply *absorb* equilibrium play
the way it absorbs other skills: by supervised fine-tuning.

The bottleneck is **supervision**. Human poker logs are noisy and exploitable;
true equilibrium labels require a solver. This project builds the missing data
engine — a CFR solver that emits solver-true actions for hundreds of thousands of
spots — and then asks whether distilling those labels yields a model that *plays*
GTO, not just one that *predicts* GTO actions on a test set. The gap between those
two things turns out to be the heart of the project.

---

## Approach

```
                      ┌──────────────────────────────────────────┐
   CFR postflop       │  solver/  (Rust, AGPL fork)               │
   solver  ──────────▶│  + solver_wrapper/ (Python)               │──┐
                      │  + GTO Wizard Researcher API client       │  │  solver-true
                      └──────────────────────────────────────────┘  │  (state, action)
                                                                     ▼
                      ┌──────────────────────────────────────────┐  pairs + audited
   data assembly      │  prepare_training_data / merge / CoT      │  CoT rationales
   & audit  ─────────▶│  distillation + hand-class audit         │──┐
                      └──────────────────────────────────────────┘  │
                                                                     ▼
                      ┌──────────────────────────────────────────┐  LoRA SFT
   fine-tuning        │  Llama-3.1-8B + LoRA  →  PokerLlama       │  (1 epoch, bf16)
            ─────────▶│  scripts/train_*.sbatch, AutoTrain config │──┐
                      └──────────────────────────────────────────┘  │
                                                                     ▼
        ┌──────────────────────────┐         ┌──────────────────────────────────┐
        │ Track A: offline accuracy│         │ Track B: live self-play bb/100     │
        │ eval/  (vs solver-gold)  │         │ llm_vs_llm.py + gtowizard_live_play│
        └──────────────────────────┘         └──────────────────────────────────┘
```

**Major components**

- **CFR solver + wrapper** (`solver/`): Discounted-CFR postflop solver in Rust;
  `LiveSolver` runs it as a long-lived subprocess for on-demand GTO queries.
- **Data engine** (`researcher-api-client/`): async client that plays/collects
  labelled decisions against GTO Wizard, plus scripts to merge, de-leak (split by
  `hand_id`), normalize prompt distribution, and distill chain-of-thought
  rationales with a teacher model — including a **hand-class audit** that rejects
  21.7% of solver CoT traces whose stated hand class contradicts the actual board.
- **Fine-tuning** (`scripts/`, `configs/`): LoRA / QDoRA SFT on Llama-3.1-8B, run
  on a SLURM H100 cluster or HF AutoTrain.
- **Preflop GTO tool** (`gto_lookup/`): a fast, dependency-free equilibrium-range
  lookup used both as a baseline policy and as an inference-time ablation.
- **Evaluation** (`eval/`): offline top-1 action scorer with Wilson CIs and paired
  McNemar tests; live self-play harness (`llm_vs_llm.py`) using the `rlcard`
  simulator with an EV-adjustment (card-luck) control variate.
- **Research website** (`website/`): an Astro write-up of the full PokerLlama-4
  study (HoldemMix-606k corpus, HoldemEval-31k split, five diagnostics).

---

## Features

- End-to-end **solver → dataset → fine-tune → evaluate** pipeline, reproducible
  piece by piece.
- A long-lived **Rust CFR solver subprocess** (`LiveSolver`) queryable from Python
  with automatic bet-size snapping and range/equity statistics.
- **Live play vs GTO Wizard** with robust hand-state recovery, AIVAT-based scoring
  reconciled against the server's authoritative stats endpoint.
- **LLM-vs-LLM self-play** sandbox (any HF or Anthropic/OpenAI model) with a
  variance-reduced EV-adjusted winrate.
- A **fast preflop GTO range tool** with 5 covered HU 200BB spots.
- **Offline benchmark** with rigorous statistics (Wilson 95% CIs, McNemar paired
  significance) that **re-runs offline in seconds with zero dependencies.**
- **Honest failure analysis** of the offline-vs-online generalization gap.

---

## Repository Structure

```
PokerLLAMA/
├── gtowizard_live_play_local_model.py   # primary live-play entry (local HF model vs GTO Wizard)
├── gtowizard_live_play_api_model.py     # live play with an API model + optional GTO lookup
├── gtowizard_live_play_v2_json_pipeline.py  # strict JSON-in/JSON-out research harness
├── llm_vs_llm.py                        # LLM-vs-LLM heads-up self-play (rlcard)
├── livesolver_bench.py                  # play vs GTO Wizard using solver-true postflop strategy
├── analyze_gto_opponent.py              # opponent-tendency analysis
├── smoke_finetune.py                    # tiny end-to-end fine-tune smoke run
│
├── solver/            # Rust CFR postflop solver (AGPL fork) + Python wrapper + data-gen scripts
├── researcher-api-client/   # GTO Wizard client, data collection, training-data prep, AutoTrain
├── gto_lookup/        # preflop GTO range lookup tool (+ 148 KB ranges data)
├── eval/              # offline accuracy harness + RESULTS.md + results/ (prediction dumps = evidence)
├── scripts/           # training & evaluation SLURM jobs + analysis/plotting
├── configs/           # conda envs + AutoTrain LoRA configs
├── website/           # Astro research write-up (full PokerLlama-4 study)
├── tests/             # smoke_test.py (dependency-free)
├── examples/          # tiny illustrative input/output
├── data/              # what's shipped vs what lives on the HF Hub (see data/README.md)
└── docs/              # experiment log, training pipeline, research directions, video script, checklist
```

Why entry scripts live at the repo root: they resolve `researcher-api-client/src`
relative to their own location, so keeping them adjacent preserves the exact
working import paths from development.

---

## Setup

```bash
# 1. Clone
git clone <your-fork-url> PokerLLAMA && cd PokerLLAMA

# 2. Python env (Python 3.11). Either pip:
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
#    …or the frozen conda env used in development:
#    conda env create -f configs/environment.yml && conda activate pokerLLM

# 3. (Optional) build the Rust solver — only needed for live solver queries
cd solver && cargo build --release --example live_solver && cd ..

# 4. (Optional) make the preflop tool importable as a package
pip install -e .
```

The **offline quickstart below needs none of step 2–4** — it is pure standard
library. GPU + `requirements.txt` are only needed for model inference, training,
and live play.

---

## Quickstart / Demo

**A. Reproduce the benchmark offline (no GPU, no deps, ~5 seconds):**

```bash
python tests/smoke_test.py             # end-to-end sanity check, exits 0 on success
python eval/gto_dataset_eval_analyze.py   # re-scores all shipped prediction dumps
```

Expected (abridged) output:

```
  ours            type_acc=90.6%  dir_acc=90.6%  parse=100.0%
  base            type_acc=27.7%  ...
  openai_gpt-4.1  type_acc=71.2%  ...
  McNemar  ours vs base   χ²=1885.5  p≈0  ***
```

**B. The preflop GTO tool (no model):**

```bash
python -c "from gto_lookup.preflop import PreflopGto; \
print(PreflopGto().lookup_spot('AhKh','SB_FIRST_ACTION').to_tool_json())"
```

**C. LLM-vs-LLM self-play (needs deps + an API key):**

```bash
export ANTHROPIC_API_KEY=...
python llm_vs_llm.py --num-hands 20 --model0 claude-sonnet-4-6 --model1 claude-haiku-4-5-20251001
```

**D. Live play vs GTO Wizard with the fine-tuned model (needs GPU + API key):**

```bash
export RESEARCHER_API_KEY=...
python gtowizard_live_play_local_model.py --model jevonmao/llama31-8b-gtow-lora --max-hands 200
```

---

## Evaluation & Evidence

This repo ships **re-scorable evidence**, not just claims: `eval/results/*.jsonl`
contains the per-decision predictions vs solver-gold for every model, and
`eval/gto_dataset_eval_analyze.py` recomputes every number (run it yourself).

### Track A — Offline action accuracy (3,201-decision held-out split, greedy)

| Model | Parse % | **Action-type acc** | Bet-amt err |
|-------|--------:|--------------------:|------------:|
| **PokerLLAMA (ours, LoRA)** | 100.0% | **90.6%** | 0.0% |
| GPT-4.1 (API) | 100.0% | 71.2% | 11.1% |
| DeepSeek-V4-Pro (+reasoning) | 99.6% | 62.9% | 11.1% |
| PokerBench-8B (prior open SFT) | 91.3% | 29.0% | 471% |
| base Llama-3.1-8B | 78.0% | 27.7% | 196% |

Paired **McNemar** tests put `ours` significantly above every baseline
(`χ² > 450`, `p < 10⁻⁹⁹`). Full breakdown by street and the leakage caveat
(ours scores 90.0% on the strictly-clean subset) are in
[`eval/RESULTS.md`](eval/RESULTS.md).

### Track B — Live self-play (the negative result)

The full PokerLlama-4 study (606k-example corpus, 31k-decision eval split,
documented on the [`website/`](website/) and in
[`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md)) finds that **the same model
that wins Track A loses Track B**: ≈ −21 bb/100 vs PokerBench-8B and ≈ −40 bb/100
vs base Llama-3.1-8B in heads-up self-play, while still correctly exploiting
rule-based opponents.

**Diagnosis (five diagnostics → one cause):** greedy decoding of a model trained
on a *mixed-strategy* target reproduces the distribution's **expected action**,
which is ≈ Nash against a balanced opponent but exploitable against any deviating
one. Two natural remedies — chain-of-thought inference and routing preflop through
an explicit equilibrium chart — *both worsen* live results, ruling out reasoning
quality and preflop play as the bottleneck and isolating the
mean-of-mixed-strategy collapse as the load-bearing failure.

### Limitations

- **Offline accuracy ≠ playing strength** is the project's central caveat (above).
- The self-play simulator (`rlcard`) discretizes bets to 5 actions, narrower than
  the solver's continuous sizing — a confound we flag, not eliminate.
- Track A's `ours` row uses an older test split with partial (42.6%) hand overlap
  with v1 training data; the clean-subset number (90.0%) is reported alongside.
- The GTO-Wizard CoT slice is left unaudited (no per-spot ground-truth hand class).
- Large artifacts (datasets, solver DB, weights) are not committed; see
  [`data/README.md`](data/README.md) for regeneration / Hub pointers.

---

## AI Usage Disclosure

AI tools were used throughout this project, and this final repository was
**assembled with Claude Code (Anthropic)**. Specifically:

- **Claude Code** helped organize and refactor the codebase, merge two source
  repositories into this clean submission, write/standardize documentation
  (including this README, the architecture notes, the video script, and the
  submission checklist), author the dependency-free smoke test, and fix import
  paths after moving files.
- During development, AI assistants helped debug the live-play recovery logic,
  the prompt formatter, and the evaluation harness, and helped draft analysis
  prose in `docs/` and `website/`.
- A teacher LLM (DeepSeek-V4-Pro via Azure) was used as part of the *method*
  itself, to generate chain-of-thought rationales for distillation
  (`eval/generate_reasoning_traces.py`).

What AI did **not** do: it did not invent results, metrics, or citations. All
numbers in this repo come from real runs whose prediction dumps are committed in
`eval/results/` and re-scorable with the included analyzer. Where evidence is
partial or a claim is uncertain, it is marked as such rather than smoothed over.

---

## Sources, Credits, and Acknowledgments

- **CFR postflop solver:** `solver/` is a fork of
  [b-inary/postflop-solver](https://github.com/b-inary/postflop-solver)
  (Wataru Inariba), **AGPL-3.0**. This combined work is therefore licensed
  **AGPL-3.0** — see [`LICENSE`](LICENSE). Original solver docs are preserved at
  `solver/README.md` and `solver/CHANGES.md`.
- **Base model:** `meta-llama/Meta-Llama-3.1-8B-Instruct` (Meta, Llama 3.1
  Community License).
- **Baselines / comparisons:** `YiPz/llama3-8b-pokerbench-sft` (PokerBench),
  GPT-4.1 (OpenAI / Azure), DeepSeek-V4-Pro (Azure).
- **Solver labels / live opponent:** GTO Wizard Researcher API
  (`researcher-api-client/API.md`).
- **Simulator:** [rlcard](https://github.com/datamllab/rlcard); equity via
  [treys](https://github.com/ihendley/treys).
- **Libraries:** PyTorch, Transformers, PEFT, TRL, Datasets, httpx, tenacity,
  pydantic, Astro.
- **Prior work that motivated the design:** DCFR (2019), DeepStack (2017),
  Libratus (2018), ReBeL (2020), SpinGPT (2025). See
  [`docs/RESEARCH_DIRECTIONS.md`](docs/RESEARCH_DIRECTIONS.md) for full citations.

> Some `docs/` files reference internal cluster paths and a course-specific
> infrastructure; they are retained as honest development artifacts. Any item I
> am not fully certain about is marked `TODO` rather than fabricated.

---

## Future Work

- **Close the offline/online gap directly:** train against a strategy-matching
  objective (sample from, rather than collapse, the mixed strategy), or add a
  light RL / best-response fine-tune on top of the SFT policy.
- **Continuous bet sizing** in the self-play simulator to remove the 5-action
  discretization confound.
- **Audit the GTO-Wizard CoT slice** once per-spot ground-truth hand classes are
  available.
- **Search at inference** (a small DeepStack/ReBeL-style re-solve) to test whether
  a tiny amount of test-time computation recovers live strength.
- **Package the preflop+postflop GTO tools** as a clean, installable agent toolkit.

---

## More

- Development guide & cluster notes: [`docs/DEV_GUIDE.md`](docs/DEV_GUIDE.md)
- Full experiment log: [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md)
- Training pipeline: [`docs/TRAINING_PIPELINE.md`](docs/TRAINING_PIPELINE.md)
- Demo video script: [`docs/video_script.md`](docs/video_script.md)
- Submission checklist: [`docs/submission_checklist.md`](docs/submission_checklist.md)

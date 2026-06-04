# Experiment Design — LLM Poker Model Comparison

Comparison of three 8B-parameter language models on heads-up no-limit hold'em
(HUNL 200BB), measuring how well each plays GTO-aligned poker.

## 1. Research question

**Does supervised fine-tuning on real GTO Wizard solver decisions produce a
Llama-3.1-8B model that plays GTO-aligned HUNL poker better than (a) the
un-tuned base model and (b) an existing poker-specialized SFT (PokerBench)?**

All three models are the same parameter class (8B), so the comparison isolates
the effect of *training data*, not model scale.

## 2. Models under comparison

| ID | HF repo | What it is |
|----|---------|------------|
| **`ours` (v2)** | `jevonmao/llama31-8b-gtow-lora-v2` | Llama-3.1-8B-Instruct + LoRA SFT, on 17.8k corrected GTO Wizard decisions (v2 dataset, all streets). Evaluated on **old test set only** — not comparable to v4+ runs. |
| **`v4-postflop`** | `jevonmao/llama31-8b-gtow-lora-v4-postflop` | Llama-3.1-8B-Instruct + QLoRA SFT on 60.7k GTO Wizard decisions (v4 dataset, **postflop only**). Current primary model. |
| **`v4-hybrid`** | same weights as v4-postflop | v4-postflop for postflop streets; preflop decisions routed via model-emitted tool call → GTO range chart lookup. |
| **`base`** | `meta-llama/Meta-Llama-3.1-8B-Instruct` | Un-tuned instruct model. Zero-shot control. |
| **`pokerbench`** | `YiPz/llama3-8b-pokerbench-sft` | Llama-3-8B SFT on PokerBench dataset (different corpus). Control for "does our data source matter?" |
| **`gpt-4.1`** | Azure AI Foundry (`gpt-4.1`) | Frontier general model, zero-shot. Best non-specialist baseline. |
| **`DeepSeek-V4-Pro`** | Azure AI Foundry (`DeepSeek-V4-Pro`) | Frontier reasoning model, zero-shot with reasoning-emit prompt. |
| **`gpt-5.4-pro`** | Azure AI Foundry (`gpt-5.4-pro`) | Latest frontier model via Responses API, reasoning effort=medium. *(A2 eval in progress.)* |

**Confound to note:** `pokerbench` is built on Llama-**3**-8B, ours on Llama-**3.1**-8B.
Minor confound relative to the data-source difference.

## 3. Test set

Primary: **`researcher-api-client/src/data/training_v3/test.jsonl`**
— 3,201 GTO Wizard decisions across 889 hands, the held-out 10% of the v3
collection (split by `hand_id`).

### ⚠️ Partial train/test leakage for `ours` (measured, immaterial)

An earlier version of this section claimed the set was "leak-free for all
models." **That was wrong.** `gtow_examples_v3.jsonl` is a **superset** of the
v1 collection — all 4,951 v1 hands are contained in v3's 8,884. The `ours`
model trained on `training_v2/train` (the corrected v1 data), so:

- **379 of the 889 v3-test hands (42.6%) were in the `ours` model's training
  data.** `base`, `pokerbench`, `gpt-4.1`, `DeepSeek-V4-Pro` have zero overlap.

Measured impact (see `COMPLETED_RUNS.md` → leakage analysis): splitting each
model's results into leaked vs clean subsets, `ours` scores 91.5% leaked /
**90.0% clean** (+1.5 pp) — and the *zero-leakage* models show the same ~+1 pp
gap (gpt-4.1 +0.9, DeepSeek +1.4), i.e. the leaked subset is simply slightly
easier for everyone. The leakage is **not** inflating `ours` via memorization;
its clean-subset accuracy (90.0%) still dominates every baseline.

**For a strictly clean number, report `ours` on the 1,852-decision clean
subset (90.0%).** A future v3-trained model must be split-aware: build its
splits over v3 and never train on `training_v3/test.jsonl`.

~~Street balance of the test set: preflop 717 / flop 1109 / turn 740 / river 635.~~

**⚠️ Corrected (2026-05-29):** The test set was regenerated via `prepare_training_data.py` at some
point during the project. **Current canonical street balance: preflop 1157 / flop 952 / turn 655 / river 437.**
Any results computed before this regeneration are on an incompatible test set and are not directly
comparable to results computed after it. See §4 results table for which runs use which set.

## 4. Two evaluation tracks

Label-matching accuracy and actual EV are different things. Run both.

### Track A — Offline action accuracy (static, deterministic)

`eval/gto_dataset_eval_local_models.py` (local) or `eval/gto_dataset_eval_api_models.py` (API)
feeds every test prompt to each model and compares the generated `<action>` against the gold GTO
Wizard label. Greedy decoding (temperature 0) → fully reproducible.

Necessary but **not sufficient** — token-matching is not the same as winning. Mixed-strategy spots
have several correct actions; the dataset records only one, so exact-match *under*-counts true quality.

#### A1 — Full test set results (3,201 rows, all streets)

> ⚠️ Results marked **[old set]** used the pre-regeneration test (preflop 717/flop 1109/turn 740/river 635)
> and are **not comparable** to results marked **[new set]** (preflop 1157/flop 952/turn 655/river 437).

| Model | Test set | Type Acc | Dir Acc | Parse |
|-------|----------|:--------:|:-------:|------:|
| ours (v2, all-streets) | **[old set]** | 90.6% | 90.6% | 100% |
| ~~gpt-4.1 OpenAI API~~ | ~~[old set]~~ | ~~71.2%~~ | ~~71.2%~~ | ~~100%~~ |
| v4-hybrid (LoRA + preflop chart) | **[new set]** | **75.1%** | **75.1%** | 98.1% |
| gpt-4.1 Azure *(corrected)* | **[new set]** | 67.0% | 67.0% | 98.9% |
| DeepSeek-V4-Pro (+reasoning) | **[new set]** | 62.9% | 68.7% | 99.6% |
| v4 LoRA (postflop-only, no chart) | **[new set]** | 56.1% | 57.8% | 100% |
| pokerbench | **[old set]** | 29.0% | 29.6% | 91.3% |
| base Llama 3.1 8B | **[old set]** | 27.7% | 32.3% | 78.0% |

**Street breakdown (new test set):**

| Model | preflop (1157) | flop (952) | turn (655) | river (437) |
|-------|--------------:|-----------:|-----------:|------------:|
| v4-hybrid | 72.0% *(tool→chart)* | **81.9%** | 75.9% | 67.0% |
| gpt-4.1 | ~67% | ~69% | ~65% | ~68% |
| v4 LoRA bare | ~5% | ~76% | ~76% | ~76% |

#### A2 — Postflop-only results (~2,000–2,044 rows, flop/turn/river, new test set)

| Model | n | Type Acc | Dir Acc | Parse |
|-------|--:|:--------:|:-------:|------:|
| v4 LoRA (postflop-only) | 2,000 | **76.4%** | **76.4%** | 100% |
| gpt-4.1 Azure | 2,044 | 68.8% | 68.8% | 98.8% |
| base Llama 3.1 8B | 2,000 | 53.0% | 56.1% | 100% |
| pokerbench | 2,000 | 47.4% | 47.7% | 100% |
| gpt-5.4-pro Azure | — | *(in progress)* | — | — |

Full per-model result files: `eval/results/summary.json`.
Detailed breakdown with confusion matrices: `eval/RESULTS.md`.

### Track B — Live play vs GTO Wizard (dynamic, online)

`gtowizard_live_play_local_model.py` has each model play live HUNL 200BB hands against GTO Wizard AI
through the researcher API.

- Measures actual EV against a strong opponent — the ground-truth metric.
- High variance; needs many hands and the AIVAT variance-reduced estimator.
- Commands:
  - `python gtowizard_live_play_local_model.py --model jevonmao/llama31-8b-gtow-lora-v2`
  - `python gtowizard_live_play_base_model.py`  (base model wrapper)
  - `python gtowizard_live_play_local_model.py --model YiPz/llama3-8b-pokerbench-sft`

Track A is the primary deliverable for the paper's main table; Track B is the
validation that accuracy translates to EV.

## 5. Metrics

### Track A (per model, plus per-street and per-position breakdowns)

| Metric | Definition | Role |
|--------|-----------|------|
| **Action-type accuracy** | exact match on fold / call / check / bet / raise | primary |
| **Direction accuracy** | aggressive (bet/raise) vs passive (check/call) vs fold | coarse, robust to sizing noise |
| **Parse rate** | % of outputs containing a valid `<action>` tag | `base` expected to score low |
| **Bet-sizing error** | median relative error on amount, % within ±10% / ±25% — only on rows where gold *and* prediction are bet/raise | sizing quality |
| **Confusion matrix** | gold action type × predicted action type | error structure |

### Track B (from the GTO Wizard `/results` API)

| Metric | Notes |
|--------|-------|
| **bb/100** | raw win rate — very high variance |
| **AIVAT bb/100** | variance-reduced estimator — **the headline number** |
| **action_correction bb/100** | EV lost to illegal / clamped actions |
| aggression frequency, fold rate | descriptive |

## 6. Controls & fairness

- **Identical prompts** for all three models — `format_prompt()` output, same
  system prompt, same example order. Only the weights vary.
- **Identical decoding** — greedy / temperature 0 in Track A.
- **PokerBench prompt-format caveat:** PokerBench was fine-tuned with its own
  prompt format; we feed it *our* format. This is deliberate — it answers the
  realistic question "given our task framing, which model plays best." To
  separate a *format-mismatch penalty* from genuine strategy quality, run the
  optional ablation in §9.

## 7. Statistical rigor

**Track A.** With n = 3,201, a 95% confidence interval on an accuracy near 50%
is ≈ ±1.7% (Wilson interval). Report CIs on every accuracy number. For
**paired** model-vs-model comparison on the same examples, use **McNemar's
test** (not an unpaired two-proportion test) — every model answers the same
3,201 items. With the full v3 file (n ≈ 31,931) CIs shrink to ≈ ±0.5%.

**Track B.** HU NLHE bb/100 has enormous variance; AIVAT cuts it roughly
10–20×. Plan **≥ 1,000 hands per model, ideally 3,000+**, and report
AIVAT bb/100 with a standard error. A difference is only credible if it
exceeds ~2 standard errors.

## 8. Hypotheses

- **H1** — `ours` ≫ `base` on action-type accuracy and parse rate. The base
  model never saw the `<action>` format and tends to emit prose, so its parse
  rate should be low and accuracy near chance.
- **H2** — `ours` ≥ `pokerbench` on this test set. Our model trained on the
  exact decision source (GTO Wizard); PokerBench trained on a different corpus
  and format. The interesting result either way:
  - `ours` wins → GTO-Wizard-specific data helps.
  - `pokerbench` wins → its larger/broader dataset generalizes better despite
    the format mismatch.
- **H3** — `ours` > `base` on AIVAT bb/100 in live play (Track B), confirming
  that label accuracy translates to EV.

## 9. Optional ablations / extensions

- **PokerBench native format** — re-run `pokerbench` with its own prompt
  template; the gap to its our-format score is the format-mismatch penalty.
- **Data scaling** — compare our v2 model (17.8k examples) against a future v3
  model (31.9k) to measure the value of more data.
- **Street split** — preflop vs postflop accuracy; postflop is where solver
  data should help most.
- **Temperature sweep** — Track A at temperature 0 vs 0.3 vs 0.7.

## 10. Threats to validity

1. **Label noise.** GTO Wizard's "correct" action is one sample from a
   possibly-mixed equilibrium strategy. Exact-match penalizes an EV-equivalent
   alternative action. Direction accuracy and Track B (live EV) are more
   robust — lead with those, treat exact-match as a lower bound.
2. **Base-model confound.** `pokerbench` is Llama-3, ours is Llama-3.1 (§2).
3. **Single training run.** One fine-tune per model — no seed variance on the
   SFT itself. Track A decoding is deterministic, so the only run-to-run
   variance is in Track B's hand sampling.
4. **Prompt-format mismatch** for PokerBench (§6) — addressed by the §9
   ablation.
5. **Partial train/test leakage for `ours`** (§3). v3 is a superset of v1, so
   42.6% of the test hands were in the `ours` model's training data. Measured
   to be immaterial (clean-subset accuracy 90.0% vs 90.6% overall; zero-leakage
   models show the same subset-difficulty gap) — but the strictly clean number
   to cite is **90.0%**, and a future v3-trained model must be split-aware.

## 11. Run plan

```bash
conda activate hunl-sft        # NOT pokerLLM — its transformers/torch pairing is broken
cd cs153-project

# ---- Track A: offline accuracy (~75 min total, all 3 models) ----
python eval/gto_dataset_eval_local_models.py                       # → eval/results/
python eval/gto_dataset_eval_analyze.py                      # breakdowns + confusion matrices
python eval/gto_dataset_eval_analyze.py --show-errors ours   # inspect our model's mistakes

# Optional higher-power run on the full v3 file (n ≈ 31.9k):
python eval/gto_dataset_eval_local_models.py \
    --test-file researcher-api-client/src/data/gtow_examples_v3.jsonl

# ---- Track B: live play vs GTO Wizard (run each for ≥1000 hands) ----
export RESEARCHER_API_KEY=...
python gtowizard_live_play_local_model.py --model jevonmao/llama31-8b-gtow-lora-v2
python gtowizard_live_play_base_model.py
python gtowizard_live_play_local_model.py --model YiPz/llama3-8b-pokerbench-sft
# Pull aggregates from the /results API (see CLAUDE.md → Stats API).
```

## 12. Deliverable

~~A single comparison table — three model rows, Track A metric columns + Track B
AIVAT bb/100 — with 95% CIs and McNemar significance markers.~~

**Updated (2026-05-29):** The scope has expanded significantly. Current deliverable structure:

1. **A1 full-set table** — all models on new test set (v4-hybrid, gpt-4.1, DeepSeek, v4 bare).
   `ours` (v2) on old test set noted as non-comparable; needs re-run for parity.
2. **A2 postflop table** — postflop-only comparison isolating the v4 model's core competency.
3. **Street-level breakdown** — showing preflop recovery from hybrid routing.
4. **Training pipeline narrative** — v2 (all-streets) → v4 (postflop QLoRA) → hybrid → CoT distillation (v5 planned).
5. **Track B** — live EV validation (pending; see `COMPLETED_RUNS.md`).

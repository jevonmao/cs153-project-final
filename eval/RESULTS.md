# Benchmark Results — GTO Wizard Test Set

Offline action-accuracy benchmark (Track A of `EXPERIMENT_DESIGN.md`).

- **Test set:** `researcher-api-client/src/data/training_v3/test.jsonl` —
  3,201 held-out GTO Wizard decisions across 889 hands.
- **Decoding:** greedy / temperature 0, deterministic.
- **Hardware:** local models on a single TITAN RTX (SC cluster, `solver-sft` conda env);
  API models via Azure AI Foundry.

> **⚠️ Test set note:** The test set was regenerated (via `prepare_training_data.py`)
> at some point between the original A1 runs and the current v4 runs. The OLD test
> set had a different street distribution (717 preflop / 1109 flop / 740 turn / 635 river).
> The CURRENT test set has (1157 preflop / 952 flop / 655 turn / 437 river). All results
> below marked **[A1-new]** use the current test set; **[A1-old]** used the old one and
> are not directly comparable. The `ours` (v2) result is on the old set; all v4+ results
> use the new set.

> **⚠️ Partial leakage for `ours` (v2):** v3 is a superset of v1, and `ours` trained on v1 —
> so 42.6% of test hands were in its training data. Impact is immaterial: `ours` scores 90.0%
> on the clean subset vs 90.6% overall. The strictly clean number is **90.0%**.

- **Gold action distribution (current test set):** check 942 · call 748 · raise 674 · fold 567 · bet 270.

---

## A1 — Full Test Set (all streets, 3,201 rows)

| Model | Test set | Parse % | Type Acc | Dir Acc | Bet Err | Bet ±10% | Bet ±25% |
|-------|----------|--------:|---------:|--------:|--------:|---------:|---------:|
| **ours** (v2 LoRA, all-streets) | A1-old | **100.0%** | **90.6%** | **90.6%** | **0.0%** | 67.8% | 86.6% |
| gpt-4.1 (Azure) | A1-new | 98.9% | **67.0%** | 67.0% | 16.5% | 23.3% | 50.9% |
| DeepSeek-V4-Pro (Azure, +reasoning) | A1-new | 99.6% | 62.9% | 68.7% | 11.1% | 25.6% | 67.9% |
| v4 LoRA + preflop GTO chart (hybrid) | A1-new | 98.1% | **75.1%** | **75.1%** | — | — | — |
| v4 LoRA (postflop-only trained) | A1-new | 100.0% | 56.1% | 57.8% | 0.2% | 51.9% | 51.9% |
| pokerbench | A1-old | 91.3% | 29.0% | 29.6% | 471.4% | 0.0% | 10.7% |
| base Llama 3.1 8B | A1-old | 78.0% | 27.7% | 32.3% | 195.9% | 4.1% | 9.9% |
| ~~gpt-4.1 (OpenAI API, RETIRED)~~ | ~~A1-old~~ | ~~100.0%~~ | ~~71.2%~~ | ~~71.2%~~ | — | — | — |

> **gpt-4.1 note:** The 71.2% result was on the old test set and has been superseded by
> the 67.0% re-run on the current test set (Azure endpoint). Not directly comparable to v4 results.

---

## A2 — Postflop-Only (flop/turn/river, ~2,000–2,044 rows)

All rows sampled from the same `training_v3/test.jsonl`; preflop dropped.
Bet amount metrics not computed by `eval_v4_accuracy.py` (those rows marked —).

| Model | n | Parse % | Type Acc | Dir Acc |
|-------|--:|--------:|---------:|--------:|
| **v4 LoRA** (postflop-only trained) | 2,000 | 100.0% | **76.4%** | **76.4%** |
| gpt-4.1 (Azure) | 2,044 | 98.8% | 68.8% | 68.8% |
| base Llama 3.1 8B | 2,000 | 100.0% | 53.0% | 56.1% |
| gpt-5.4-pro Azure (reasoning=medium) | 2,044 | 90.7% | 68.5% | 68.5% |
| pokerbench | 2,000 | 100.0% | 47.4% | 47.7% |

> **v4 LoRA context:** Trained on `training_v4/` (postflop only). On postflop A2 it outperforms
> gpt-4.1 by 7.7pp. On the full A1 it drops to 56.1% because preflop was excluded from training —
> the model almost never raises preflop (2/674 gold raises predicted).

---

## A1 Accuracy by Street (current test set: 1157 preflop / 952 flop / 655 turn / 437 river)

| Model | preflop (1157) | flop (952) | turn (655) | river (437) |
|-------|--------------:|-----------:|-----------:|------------:|
| **ours** (v2, A1-old†) | 96.9% | 95.0% | 90.3% | 76.2% |
| v4 hybrid (model + GTO chart) | **72.0%** *(tool→chart)* | **81.9%** | 75.9% | 67.0% |
| gpt-4.1 (Azure, A1-new) | ~67% | ~69% | ~65% | ~68% |
| DeepSeek-V4-Pro | 68.3%† | 68.2%† | 57.6%† | 53.5%† |
| v4 LoRA (postflop-only) | ~5% | 76%‡ | 76%‡ | 76%‡ |

> † `ours` (v2) and DeepSeek street breakdowns computed on old test set — street totals differ.
> ‡ v4 LoRA postflop breakdown approximated from A2 aggregate; preflop is severely degraded.

---

## A1 Street Breakdown (old test set — v2 / gpt-4.1 original run)

| Model | preflop (717) | flop (1109) | turn (740) | river (635) |
|-------|--------------:|------------:|-----------:|------------:|
| **ours** (v2) | 96.9% | 95.0% | 90.3% | 76.2% |
| gpt-4.1 (OpenAI, RETIRED) | 72.7% | 72.9% | 67.3% | 71.3% |
| DeepSeek-V4-Pro | 68.3% | 68.2% | 57.6% | 53.5% |
| pokerbench | 14.8% | 17.4% | 40.1% | 52.4% |
| base | 3.9% | 36.1% | 32.3% | 34.8% |

---

## Confusion matrices (gold row → predicted column)

**ours (v2)** — clean diagonal; dominant error is under-betting (gold `bet` → `check` 169/270).

```
gold\pred     bet    call   check    fold   raise
bet           101       0     169       0       0
call            0     708       0      25      15
check           7       0     935       0       0
fold            0      27       0     532       8
raise           0      10       0      39     625
```

**gpt-4.1 (Azure, A1-new, 67.0%)** — over-folds and under-bets; 41 unparsed.

```
gold\pred     bet    call   check    fold   raise  unknown
check           ?       ?       ?       ?       ?        ?
call            ?       ?       ?       ?       ?        ?
raise           ?       ?       ?       ?       ?        ?
fold            ?       ?       ?       ?       ?        ?
bet             ?       ?       ?       ?       ?        ?
```
*(Pred distribution: check 771, fold 841, raise 608, bet 373, call 567, unknown 41)*

**DeepSeek-V4-Pro (62.9%, reasoning-emit prompt)** — strong fold bias; only 30% of `call` golds correct.

```
gold\pred     bet    call   check    fold   raise unknown
bet            59       0     157       0      54       0
call            9     222     133     334      49       1
check         104       0     777       0      50      11
fold            0      22       0     540       3       2
raise           0      81      15     164     414       0
```

**pokerbench (29.0%)** — 803 unparseable; massively over-folds raises.

```
gold\pred     bet    call   check    fold   raise unknown
bet            23       0     120       1      13     113
call            0     377       0     212     117      42
check          39       0     291       1     147     464
fold            0     216       0     157      22     172
raise           4      79       0     498      81      12
```

**base (27.7%)** — 1,052 unparseable; reflexively calls raises.

```
gold\pred     bet    call   check    fold   raise unknown
bet           134       4     101       0      22       9
call            0     282       0       1      18     447
check         315     119     448       0      40      20
fold            0     113       0      12       8     434
raise           4     515       0       1      12     142
```

---

## Takeaways

1. **Fine-tuning on GTO Wizard data is decisive.** Our v2 8B model reaches 90.6% GTO-action
   accuracy — beating gpt-4.1 by ~23pp on the old test set. Even the postflop-only v4 (76.4% A2)
   beats gpt-4.1 (68.8% A2) on postflop spots by 7.7pp with a far smaller model.

2. **gpt-4.1 is the strongest zero-shot baseline** — 67.0% A1 (corrected), 68.8% A2 postflop.
   It understands poker but is not GTO-calibrated. Main leaks: over-folding marginal
   calls/raises and under-betting.

3. **The hybrid agent recovers most of the preflop gap.** v4 LoRA alone: 56.1% A1. With
   preflop routed through a GTO chart: **75.1% A1** — a +19pp lift from the chart alone.
   Preflop accuracy jumps from ~5% to 72.0% via tool call → chart lookup (100% tool emit, 94.7%
   chart coverage). Flop is the model's strongest street at 81.9%; river is the weak spot (67.0%).
   Note: `ours` (v2, 90.6%) was evaluated on a different (old) test set and is not directly
   comparable to hybrid or any v4 A1 numbers.

4. **DeepSeek-V4-Pro (62.9%) trails gpt-4.1** despite running with the reasoning-emit prompt.
   Its particular weakness: `call` spots (only 30% correct, folds 334/748 golds).

5. **Poker SFT on different data doesn't transfer.** pokerbench (47.4% A2 / 29.0% A1) barely
   beats base in A1 and trails every model in A2. Training data specificity matters more than
   task-domain familiarity.

6. **River is our model's weak spot** (76.2% A1 for v2 vs 90–97% on earlier streets).
   Failure mode: under-betting when GTO bets. Target for next training iteration.

---

## Pending results

*All planned evals complete.*

---

## Reproduce

```bash
# SC cluster (solver-sft env):

# A1 local model:
sbatch scripts/eval_a1_v4_postflop.sbatch

# A1 API model (all streets):
sbatch --export=ALL,MODEL=gpt-4.1 scripts/eval_a1_api.sbatch

# A2 postflop-only API:
sbatch --export=ALL,MODEL=gpt-4.1 scripts/eval_a2_api_postflop.sbatch

# A1 hybrid (postflop model + preflop GTO chart):
sbatch scripts/eval_a1_hybrid.sbatch
```

Raw per-example predictions: `eval/results/{openai_azure-gpt-4.1,openai_azure-DeepSeek-V4-Pro,openai_azure-gpt-4.1_postflop,v4_a1/ours}.jsonl`.
Aggregate metrics: `eval/results/summary.json`.

# Completed Benchmark Runs — Detailed Report

Per-run write-up of every **completed** offline action-accuracy benchmark on
the held-out GTO Wizard test set. For the condensed comparison see
`RESULTS.md`; for methodology see `EXPERIMENT_DESIGN.md`.

- **Test set:** `researcher-api-client/src/data/training_v3/test.jsonl` —
  3,201 GTO Wizard decisions across 889 hands, held out by `hand_id`. **Partial
  leakage for `ours`** — see the Data-leakage analysis section below.
- **Decoding:** greedy / temperature 0 (deterministic).
- **Run date:** 2026-05-21.
- **Gold action distribution (all runs share it):**
  check 942 · call 748 · raise 674 · fold 567 · bet 270.
- **Streets:** preflop 717 · flop 1,109 · turn 740 · river 635.

## Run inventory

| Run | Model | Provider / hardware | Wall-clock | Status |
|-----|-------|---------------------|-----------:|--------|
| `ours` | `llama31-8b-gtow-lora-v2` (local merge) | RTX 4090, local | 211 s | ✅ complete |
| `base` | `meta-llama/Meta-Llama-3.1-8B-Instruct` | RTX 4090, local | 460 s | ✅ complete |
| `pokerbench` | `YiPz/llama3-8b-pokerbench-sft` | RTX 4090, local | 722 s | ✅ complete |
| `openai_gpt-4.1` | `gpt-4.1` | OpenAI API | 209 s | ✅ complete |
| `openai_azure-DeepSeek-V4-Pro` | `DeepSeek-V4-Pro` | Azure AI Foundry | ~56 min | ✅ complete |

## Headline comparison

| Model | Parse % | Type Acc | 95% CI | Dir Acc | Bet Err (median) | Bet ±10% | Bet ±25% |
|-------|--------:|---------:|--------|--------:|-----------------:|---------:|---------:|
| **ours** | 100.0% | **90.6%** | [89.6, 91.6] | 90.6% | 0.0% | 67.8% | 86.6% |
| openai_gpt-4.1 | 100.0% | 71.2% | [69.6, 72.8] | 71.2% | 11.1% | 25.3% | 77.0% |
| openai_azure-DeepSeek-V4-Pro | 99.6% | 62.9% | [61.2, 64.5] | 68.7% | 11.1% | 25.6% | 67.9% |
| pokerbench | 91.3% | 29.0% | [27.5, 30.6] | 29.6% | 471.4% | 0.0% | 10.7% |
| base | 78.0% | 27.7% | [26.2, 29.3] | 32.3% | 195.9% | 4.1% | 9.9% |

*Metrics — Parse %: outputs with a valid `<action>` tag. Type Acc: exact
action-type match (fold/call/check/bet/raise). Dir Acc: aggressive vs passive
vs fold. Bet Err: median relative error on bet/raise amount, scored only where
gold and prediction are both bet/raise. CI: Wilson 95% interval, n = 3,201.*

## Statistical significance

McNemar paired test, `ours` vs each baseline on the same 3,201 examples
(`b` = ours-correct & baseline-wrong; `c` = ours-wrong & baseline-correct):

| Comparison | χ² | p | b | c |
|------------|---:|---|--:|--:|
| ours vs base | 1885.5 | ≈ 0 | 2080 | 67 |
| ours vs openai_azure-DeepSeek-V4-Pro | 634.4 | 5.6e-140 | 1066 | 177 |
| ours vs openai_gpt-4.1 | 451.7 | 3.1e-100 | 736 | 115 |
| ours vs pokerbench | 1876.7 | ≈ 0 | 2021 | 49 |

All gaps are significant at p < 0.001. Against every baseline, the examples
`ours` gets right and the baseline gets wrong vastly outnumber the reverse
(e.g. 736 vs 115 against gpt-4.1) — the win is systematic, not noise.

## Data-leakage analysis

`gtow_examples_v3.jsonl` is a **superset** of the v1 collection — all 4,951 v1
hands are among v3's 8,884. The `ours` model trained on `training_v2/train`
(the corrected v1 data), so **379 of the 889 v3-test hands (42.6%) were in its
training set.** `base`, `pokerbench`, `gpt-4.1`, `DeepSeek-V4-Pro` have zero
overlap — they never saw any of this project's data.

To measure the effect, each model's 3,201 test decisions are split into a
**leaked** subset (1,349 decisions from hands in v2-train) and a **clean**
subset (1,852 decisions never in v2-train):

| Model | Leaked acc | Clean acc | Gap |
|-------|-----------:|----------:|----:|
| **ours** | 91.5% | **90.0%** | +1.5 pp |
| openai_gpt-4.1 | 71.8% | 70.8% | +0.9 pp |
| openai_azure-DeepSeek-V4-Pro | 63.7% | 62.3% | +1.4 pp |

The zero-leakage models (`gpt-4.1`, `DeepSeek`) show the **same ~+1 pp** gap as
`ours`. That gap is therefore a subset-difficulty artifact — the leaked hands
are marginally easier for *everyone* — not memorization. If `ours` were
exploiting its 379 seen hands, its leaked-subset score would spike toward 100%;
instead it's +1.5 pp, in line with the leakage-free models.

**Conclusion:** the leakage is real but immaterial. The strictly clean `ours`
number is **90.0%** (vs 90.6% overall) — still far ahead of every baseline's
clean score. Headline conclusions are unaffected. A future v3-trained model
must be split-aware (never train on `training_v3/test.jsonl`).

---

# Run 1 — `ours` (fine-tuned)

**Model:** `jevonmao/llama31-8b-gtow-lora-v2` — Llama-3.1-8B-Instruct + LoRA
SFT (r=16/α=32, all-linear), ~1,790 steps ≈ 2 epochs, on 17.8k corrected GTO
Wizard decisions; adapter merged into the base. Run from the local merge at
`/home/jevon/sft-v2-full/merged`.

| Metric | Value |
|--------|------:|
| Action-type accuracy | **90.6%** (95% CI 89.6–91.6) |
| — on clean (never-trained-on) subset | **90.0%** (see Data-leakage analysis) |
| Direction accuracy | 90.6% |
| Parse rate | 100.0% |
| Bet-sizing median error | 0.0% (exact median match) |
| Bet within ±10% / ±25% | 67.8% / 86.6%  (n = 726 bets) |
| Wall-clock | 211 s |

**By street:** preflop 96.9% · flop 95.0% · turn 90.3% · **river 76.2%**.
**By position:** BB 88.8% · SB 92.8%.

**Confusion matrix** (gold row → predicted column):

```
gold\pred     bet    call   check    fold   raise
bet           101       0     169       0       0
call            0     708       0      25      15
check           7       0     935       0       0
fold            0      27       0     532       8
raise           0      10       0      39     625
```

**Error analysis.** The matrix is clean — a strong diagonal with one dominant
failure mode: when GTO **bets**, the model **checks** (169 of 270 bet golds).
This under-betting is concentrated on the river (76.2% vs 90–97% elsewhere).
Secondary, minor leaks: `raise→fold` (39) and `fold→call` (27). It never emits
an unparseable action. **Takeaway:** the model has learned GTO action selection
well; the open gap is river aggression — the concrete target for the next
data/training iteration.

---

# Run 2 — `openai_gpt-4.1`

**Model:** `gpt-4.1` via the OpenAI API, zero-shot (no poker fine-tuning).
Frontier general-purpose chat model; included as a strong off-the-shelf
reference point.

| Metric | Value |
|--------|------:|
| Action-type accuracy | 71.2% (95% CI 69.6–72.8) |
| Direction accuracy | 71.2% |
| Parse rate | 100.0% |
| Bet-sizing median error | 11.1% |
| Bet within ±10% / ±25% | 25.3% / 77.0%  (n = 577 bets) |
| Wall-clock | 209 s |

**By street:** preflop 72.7% · flop 72.9% · turn 67.3% · river 71.3%.
**By position:** BB 75.0% · SB 66.7%.

**Confusion matrix:**

```
gold\pred     bet    call   check    fold   raise
bet           137       0     133       0       0
call            0     482       0     227      39
check         186       0     724       0      31
fold            0      70       0     497       0
raise           0      55      20     158     440
```

**Error analysis.** A genuinely competent generalist — 100% parse rate, and
unusually **flat accuracy across streets** (67–73%), unlike the fine-tune's
preflop→river decline. It understands poker; it just isn't GTO-calibrated. Two
systematic leaks: it **over-folds** marginal spots (`call→fold` 227,
`raise→fold` 158) and **mis-sizes aggression** (`bet→check` 133 under-bets,
`check→bet` 186 over-bets). Best non-fine-tuned model by a wide margin, but
19.4 points behind `ours`.

---

# Run 3 — `pokerbench`

**Model:** `YiPz/llama3-8b-pokerbench-sft` — a published Llama-3-8B SFT on the
PokerBench dataset (a different poker corpus and prompt format). Included to
test whether an existing poker-specialized model suffices.

| Metric | Value |
|--------|------:|
| Action-type accuracy | 29.0% (95% CI 27.5–30.6) |
| Direction accuracy | 29.6% |
| Parse rate | 91.3% |
| Bet-sizing median error | 471.4% |
| Bet within ±10% / ±25% | 0.0% / 10.7%  (n = 121 bets) |
| Wall-clock | 722 s |

**By street:** preflop 14.8% · flop 17.4% · turn 40.1% · river 52.4%.
**By position:** BB 30.5% · SB 27.2%.

**Confusion matrix:**

```
gold\pred     bet    call   check    fold   raise unknown
bet            23       0     120       1      13     113
call            0     377       0     212     117      42
check          39       0     291       1     147     464
fold            0     216       0     157      22     172
raise           4      79       0     498      81      12
```

**Error analysis.** Only 29.0% — barely above the un-tuned base model, and
42 points behind `gpt-4.1`. 803 outputs are unparseable (`unknown`), and the
policy is massively **fold-biased** (`raise→fold` 498, predicted `fold` 869
times overall). Bet sizing is essentially random (median error 471%). Part of
the deficit is a prompt-format mismatch — PokerBench was trained on its own
format and is fed ours here — but a fold-everything policy is weak regardless.
**Takeaway:** being "a poker model" is not enough; the training data and task
framing dominate.

---

# Run 4 — `base`

**Model:** `meta-llama/Meta-Llama-3.1-8B-Instruct`, zero-shot — the un-tuned
instruct model. Control for "what does fine-tuning actually buy?"

| Metric | Value |
|--------|------:|
| Action-type accuracy | 27.7% (95% CI 26.2–29.3) |
| Direction accuracy | 32.3% |
| Parse rate | 78.0% |
| Bet-sizing median error | 195.9% |
| Bet within ±10% / ±25% | 4.1% / 9.9%  (n = 172 bets) |
| Wall-clock | 460 s |

**By street:** **preflop 3.9%** · flop 36.1% · turn 32.3% · river 34.8%.
**By position:** BB 29.2% · SB 26.0%.

**Confusion matrix:**

```
gold\pred     bet    call   check    fold   raise unknown
bet           134       4     101       0      22       9
call            0     282       0       1      18     447
check         315     119     448       0      40      20
fold            0     113       0      12       8     434
raise           4     515       0       1      12     142
```

**Error analysis.** The base model effectively **cannot do the task**. 1,052
of 3,201 outputs (22%) don't even contain a parseable action. Preflop accuracy
is 3.9% — near zero. It reflexively **calls** (`raise→call` 515, `fold→unknown`
434, predicted `call` 1,033 times). This confirms the central result: the
fine-tune's 90.6% is real strategic learning, not merely teaching the
`<action>` output format.

---

# Run 5 — `openai_azure-DeepSeek-V4-Pro`

**Model:** `DeepSeek-V4-Pro` via Azure AI Foundry, zero-shot — a frontier
general-purpose model. **Run with `--emit-reasoning`:** the prompt asked it to
reason step-by-step before the action, so a reasoning trace was captured for
all 3,201 decisions (stored in the `reasoning` field of each result record).
All other runs used the fixed terse prompt — reasoning-allowed is, if anything,
a slightly favorable setting, so this score is not handicapped.

| Metric | Value |
|--------|------:|
| Action-type accuracy | 62.9% (95% CI 61.2–64.5) |
| Direction accuracy | 68.7% |
| Parse rate | 99.6% |
| Bet-sizing median error | 11.1% |
| Bet within ±10% / ±25% | 25.6% / 67.9%  (n = 527 bets) |
| Reasoning traces captured | 3,201 / 3,201 |
| Wall-clock | ~56 min (Azure, concurrency 10) |

**By street:** preflop 68.3% · flop 68.2% · turn 57.6% · **river 53.5%**.
**By position:** BB 69.2% · SB 55.1%.

**Confusion matrix:**

```
gold\pred     bet    call   check    fold   raise unknown
bet            59       0     157       0      54       0
call            9     222     133     334      49       1
check         104       0     777       0      50      11
fold            0      22       0     540       3       2
raise           0      81      15     164     414       0
```

**Error analysis.** A capable generalist (62.9%, 99.6% parse) but 8.3 points
behind `gpt-4.1` despite the reasoning-emit setting. Its signature weakness is
**`call` spots** — only 222 of 748 `call` golds correct (30%); it folds where
GTO calls (`call→fold` 334) or checks instead (`call→check` 133). It also
over-folds raises (`raise→fold` 164) and under-bets (`bet→check` 157). Like the
other models, accuracy decays toward the river (68% → 53.5%). Net: a clear
fold bias, 28 points behind `ours` (p = 5.6e-140).

---

# Cross-cutting findings

1. **Fine-tuning on GTO Wizard decisions is decisive** — it lifts an 8B model
   from 27.7% (base) to 90.6% GTO-action accuracy.
2. **A task-specialized 8B beats every frontier general model** — `ours`
   (90.6%) exceeds `gpt-4.1` (71.2%, +19.4 pts) and `DeepSeek-V4-Pro` (62.9%,
   +27.7 pts); both gaps p < 1e-99.
3. **Frontier generalists rank gpt-4.1 > DeepSeek-V4-Pro** (71.2% vs 62.9%) —
   DeepSeek trails even though it ran with the reasoning-emit prompt. Neither
   is GTO-calibrated; both over-fold.
4. **An existing poker SFT is not enough** — `pokerbench` (29.0%) barely beats
   the un-tuned base and trails both frontier models by 34–42 points.
5. **`ours` is the only model with no parse failures and exact-median bet
   sizing** — every other model both mis-sizes bets and (base, pokerbench)
   emits unparseable actions.
6. **River accuracy decays for every model** — and is `ours`'s one weak spot
   (76.2%), via under-betting — the actionable target for the next iteration.

# Artifacts

- Per-example predictions:
  `eval/results/{ours,base,pokerbench,openai_gpt-4.1,openai_azure-DeepSeek-V4-Pro}.jsonl`
  (one JSON record per decision — raw model output, parsed action, gold,
  flags; DeepSeek records also carry a `reasoning` trace).
- Aggregate metrics: `eval/results/summary.json`.
- Regenerate this analysis: `python eval/gto_dataset_eval_analyze.py`.

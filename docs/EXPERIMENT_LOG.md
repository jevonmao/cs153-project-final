# Experiment Log

Single source of truth for all experiment results — both offline accuracy (Track A)
and live-play / self-play EV (Track B). Append a new section each time a run
completes; never overwrite existing entries.

Cross-references:
- Full Track A methodology + confusion matrices → `eval/RESULTS.md`
- Per-experiment story arc + reproduce commands → `logs/README.md`
- Hypothesis design + metrics definitions → `eval/EXPERIMENT_DESIGN.md`

---

## Models Trained

| Checkpoint | Dataset | Steps / Epochs | Wall Time | Notes |
|---|---|---|---|---|
| `llama31-8b-gtow-lora` (v1) | v1 (post-action state leak) | AutoTrain (HF Space) | — | Broken — 88% preflop fold; data leakage |
| `llama31-8b-gtow-smoke` | v2 corrected | 300 steps ≈ 0.33 ep | ~1 hr | Smoke validate; card-aware but undertrained |
| `llama31-8b-gtow-lora-v2` | v2 corrected (14.3k ex) | 1,790 steps ≈ 2 ep | ~6–10 hr | Primary model; local QLoRA RTX 4090 |
| `llama31-8b-gtow-lora-v3` | v3 (8,884 hands) | 4,797 steps, 3 ep | **16.9 hr** | WandB `d0iiypov`; train_loss 0.048, eval_loss 0.072, token_acc 0.978 |
| `llama31-8b-gtow-lora-v4-postflop` | v4 60,689 decisions, postflop-only | — | — | LoRA variant; see Track A postflop eval |
| `llama31-8b-gtow-qdora-v4-postflop` | v4 postflop-only | — | — | QDoRA variant |
| **`llama31-8b-poker-mix-v1-step10k`** | **sft-mix-v1 (606,630 records)** | **step 10,000 / ~0.5 ep** | **~6 hr on 4× H100** | **NEW** — LoRA r=128/α=256; eval_loss 0.0873 at step 10k (converged); pushed at checkpoint-10000 |

**v4 dataset:** 60,689 decisions / 16,938 hands (v3 + `raw_100k`, merged via
`researcher-api-client/scripts/merge_gtow_examples.py`).

**v5 dataset (canonical, 2026-05-31):** 311,221 GTOW decisions / 84,709 hands —
clean dedup merge of three collection runs (top-level `gtow_examples.jsonl`,
`raw_100k/`, `raw_clean_100k/`). ShareGPT splits at `training_v5/{train,val,test}.jsonl`
(248,931 / 31,185 / 31,105, split by hand_id, no leakage). Held-out CoT traces
in `training_v5_cot/train.jsonl` (gpt-5.2 medium teacher, SLURM job 15680745).

**sft-mix-v1 corpus (2026-06-02):** 606,630 record 4-way mix —
- A_cot (248,931): gtow v5 train + gpt-5.2 CoT reasoning
- A_direct (248,931): gtow v5 train, action-only
- B_cot (54,384): solver v3 SFT (equity-block stripped) + gpt-5.2 CoT, **filtered**
  by hand-class auditor — 15,054 / 69,438 (21.7%) rejected as reasoning↔gold mismatches
  (e.g. gpt-5.2 calling made straights "open-ended draws")
- B_direct (54,384): same prompts as B_cot, action-only

System-prompt mode marker discriminates CoT vs direct mode at training/inference
time. Published as HF dataset `jevonmao/poker-sft-mix-v1` (private).

---

## Track A — Offline Action Accuracy

### A1: Full Test Set Benchmark — 2026-05-21 ⚠️ OLD TEST SET — PARTIALLY INVALID

> **⚠️ This entire run used the pre-regeneration test set (preflop 717 / flop 1109 / turn 740 /
> river 635). The test set was later regenerated, producing a different split (preflop 1157 / flop
> 952 / turn 655 / river 437). Numbers on different test sets are not directly comparable.
> See corrected re-runs below (A1-corrected, A2, A4).**

Test set: `training_v3/test.jsonl` (OLD split) — 3,201 decisions, 889 hands. Greedy decode.
Gold distribution: check 942, call 748, raise 674, fold 567, bet 270.
Script: `eval/gto_dataset_eval_analyze.py`. Raw output: `eval/results/summary.json`.

| Model | Parse % | Type Acc | Dir Acc | Bet Err med | Bet ±10% | Bet ±25% | Time | Valid? |
|---|---|---|---|---|---|---|---|---|
| ~~**v2 fine-tune**~~ | ~~100.0%~~ | ~~**90.6%**~~ | ~~90.6%~~ | ~~0.0%~~ | ~~67.8%~~ | ~~86.6%~~ | ~~211 s~~ | ❌ inflated (drift) |
| ~~gpt-4.1 (OpenAI API)~~ | ~~100.0%~~ | ~~71.2%~~ | ~~71.2%~~ | ~~11.1%~~ | ~~25.3%~~ | ~~77.0%~~ | ~~209 s~~ | ❌ old test set |
| DeepSeek-V4-Pro (reasoning-emit) | 99.6% | 62.9% | 68.7% | 11.1% | 25.6% | 67.9% | ~56 min | ⚠️ old test set |
| ~~pokerbench-8B~~ | ~~91.3%~~ | ~~29.0%~~ | ~~29.6%~~ | ~~471.4%~~ | ~~0.0%~~ | ~~10.7%~~ | ~~722 s~~ | ❌ old test set |
| ~~base (`Meta-Llama-3.1-8B-Instruct`)~~ | ~~78.0%~~ | ~~27.7%~~ | ~~32.3%~~ | ~~195.9%~~ | ~~4.1%~~ | ~~9.9%~~ | ~~460 s~~ | ❌ old test set |

By street — **OLD split, do not compare to new-split runs**:

| Street | v2 | gpt-4.1 | DeepSeek | pokerbench | base |
|---|---|---|---|---|---|
| ~~Preflop (717)~~ | ~~96.9%~~ | ~~72.7%~~ | 68.3% | ~~14.8%~~ | ~~3.9%~~ |
| ~~Flop (1109)~~ | ~~95.0%~~ | ~~72.9%~~ | 68.2% | ~~17.4%~~ | ~~36.1%~~ |
| ~~Turn (740)~~ | ~~90.3%~~ | ~~67.3%~~ | 57.6% | ~~40.1%~~ | ~~32.3%~~ |
| ~~River (635)~~ | ~~76.2%~~ | ~~71.3%~~ | 53.5% | ~~52.4%~~ | ~~34.8%~~ |

McNemar test (all vs v2): ours vs base χ²=1885.5 p≈0; vs DeepSeek χ²=634.4 p=5.6e-140;
vs gpt-4.1 χ²=451.7 p=3.1e-100; vs pokerbench χ²=1876.7 p≈0. *(computed on old test set — invalid for new-set comparisons)*

Data leakage: 42.6% of test hands in v2-train. Impact: v2 clean-subset 90.0% vs
90.6% overall (+1.5 pp). Zero-leakage models show same ~+1 pp artifact. **Clean
number: 90.0%** — moot given the drift inflation; see reconciliation below.

> ⚠️ **The v2 90.6% here is INFLATED and should not be cited as v2's accuracy.**
> This A1 run (2026-05-21) predates the 5/24 street/board drift fix, so it tested
> v2 on the same drifted prompts it trained on. Re-running the identical harness
> on the corrected data gives **v2 = 58.6%** (see "A1 vs A2 reconciliation"
> below). v2's honest type accuracy is ~58.6% full / ~57% postflop.
>
> The frontier baselines (gpt-4.1 71.2%, DeepSeek 62.9%) were also run on this
> drifted data, but **zero-shot** — they couldn't benefit from train/test
> drift-matching the way v2 did (if anything the wrong boards *hurt* them), so
> their numbers are conservative. Net: on corrected data **v2 (58.6%) is below
> gpt-4.1's 71.2%**, reversing the original "8B beats frontier" headline. A clean
> apples-to-apples re-run of the frontier models on corrected data is still TODO
> (their corrected numbers would likely be ≥ their drifted ones).

### A1-corrected: Full Test Set — 2026-05-29 ✓ CURRENT TEST SET

Re-runs of A1 on the **current** (post-regeneration) `training_v3/test.jsonl`
(preflop 1157 / flop 952 / turn 655 / river 437). These are the canonical numbers.
Script: `eval/gto_dataset_eval_api_models.py` (API) / `eval/gto_dataset_eval_local_models.py` (local).

| Model | n | Parse % | Type Acc | Dir Acc | Bet Err | Notes |
|---|---|---|---|---|---|---|
| **v4-hybrid** (LoRA + preflop chart) | 3201 | 98.1% | **75.1%** | 75.1% | — | SLURM 15651583 |
| gpt-4.1 (Azure) | 3201 | 98.9% | 67.0% | 67.0% | 20.0% | SLURM 15651597; corrects 71.2% ❌ |
| DeepSeek-V4-Pro (+reasoning) | 3201 | 99.6% | 62.9% | 68.7% | 11.1% | from 2026-05-21 run; same test set? ⚠️ |
| v4 LoRA bare (no chart) | 3201 | 100.0% | 56.1% | 57.8% | 0.2% | SLURM 15650809 |

By street (current test set):

| Street | v4-hybrid | gpt-4.1 | v4-bare |
|---|---|---|---|
| preflop (1157) | **72.0%** *(tool→chart)* | ~67% | ~5% |
| flop (952) | **81.9%** | ~69% | ~76% |
| turn (655) | 75.9% | ~65% | ~76% |
| river (437) | 67.0% | ~68% | ~67% |

By position (v4-hybrid): BB 76.2% (n=1753) · SB 73.8% (n=1448).

> **Valid cross-model comparisons on this test set:** v4-hybrid > gpt-4.1 > DeepSeek† > v4-bare.
> **Not comparable:** the old A1 v2 (90.6%), pokerbench (29.0%), base (27.7%) — all on old test set.
> † DeepSeek was run 2026-05-21; unclear which test set version it used.

---

### A2: Postflop-Only Eval — 2026-05-25 (v1/v2/v3/v4 internal comparison)

Script: `scripts/eval_v4_accuracy.py`. Filter: postflop-only (3201 → 2044), random
subsample 1000. Dataset: `jevonmao/gtow-llama-sft-v3[test]`.

| Model | Type Acc | Exact-token Acc | Flop | Turn | River |
|---|---|---|---|---|---|
| v1 lora (original, broken preflop) | 62.5% | 60.4% | 64.3% | 62.0% | 59.5% |
| v2 lora | 56.6% | 52.2% | 57.1% | 49.5% | 65.9% |
| v3 lora | 50.7% | 46.4% | 41.6% | 53.0% | 66.8% |
| **v4-postflop lora** | **77.25%** | 75.2% | 82.3% | 76.5% | 67.5% |
| qdora-v4-postflop | 75.4% | 73.0% | 79.2% | 75.7% | 66.8% |

v4-postflop also tested on OOD solver dataset (`jevonmao/poker-gto-100k`, n=2000):
- `v4_on_solver.log`: type acc **63.4%**, exact-token 63.4%
- `v4_on_solver_normalized.log` (prompt rewritten to GTOW format): type acc **63.35%**

### A2-crossmodel: Postflop-Only Cross-Model Comparison — 2026-05-29 ✓ CURRENT TEST SET

Script: `eval/gto_dataset_eval_api_models.py` + `eval/eval_v4_accuracy.py`.
Filter: postflop-only, n≈2000–2044. Current `training_v3/test.jsonl`.

| Model | n | Parse % | Type Acc | Dir Acc | Notes |
|---|---|---|---|---|---|
| **v4 LoRA** (postflop-only) | 2000 | 100.0% | **76.4%** | 76.4% | SLURM 15649993-area |
| gpt-4.1 (Azure) | 2044 | 98.8% | 68.8% | 68.8% | SLURM 15651263; 25 content-filtered |
| base Llama 3.1 8B | 2000 | 100.0% | 53.0% | 56.1% | SLURM 15649993 |
| pokerbench-8B | 2000 | 100.0% | 47.4% | 47.7% | SLURM 15649994 |
| gpt-5.4-pro (Azure, reasoning) | — | — | *(in progress)* | — | SLURM 15651232; ~6 hr |

**v4 LoRA beats gpt-4.1 by +7.6pp on postflop** with a fraction of the parameters.
Base and pokerbench both jump ~20pp from A1 to A2 because preflop was dragging them down.

### A3: Distribution Eval (top-k accuracy) — 2026-05-25

Script: `scripts/eval_v4_distribution.py`. Postflop-only, 1000-2000 rows.

| Model | Dataset | Top-1 | Top-2 | Top-3 |
|---|---|---|---|---|
| v4-postflop lora | GTow v3[test] | 74.8% | 87.5% | 93.0% |
| v4-postflop lora | Solver (OOD) | 60.0% | 80.7% | 80.8% |
| pokerbench-8B | GTow v3[test] | 64.7% | 88.7% | 93.7% |
| pokerbench-8B | Solver (OOD) | 49.7% | 80.6% | 80.7% |

v4-postflop beats pokerbench on top-1 for both datasets. pokerbench has marginal
top-2/3 edge on GTow (likely prompt-format familiarity).

### A1 vs A2 reconciliation — "is v4 worse than v2 on the test set?" (investigated 2026-05-29)

**No — v4 is substantially better postflop; the apparent gap is an
apples-to-oranges comparison plus a prompt-drift artifact that inflated v2's
A1 number.** Two independent confounds:

1. **Scope.** A1's v2 90.6% is over **all 3,201 decisions including preflop**,
   where v2 scores 96.9% (its best street, 22% of the set). v4-postflop was
   trained postflop-only **by design**, so it was only ever scored on the
   **postflop subset** (n=2000) — it has no preflop to compare. The 90.6% vs
   77.25% headline compares preflop-inclusive vs postflop-only.

2. **Test-prompt board/street drift (the big one).** On the **same harness and
   same postflop-only subset** (A2), the ranking flips and widens:
   **v4 77.25% ≫ v2 56.6%.** The reason v2 looks like ~89% postflop in A1 but
   56.6% in A2 is a train/test drift match, not model quality:
   - v2 was trained on `training_v2`, whose postflop prompts had **board/street
     drift on ~37% of rows** (`src/data/README.md`).
   - **A1 ran 2026-05-21**, *before* commit `ea01c29` "fix post-action
     street/board drift end-to-end" (**2026-05-24**). So A1's test prompts
     carried the *same* drift v2 trained on → train/test match → inflated
     ~89% postflop.
   - **A2 ran 2026-05-24/25**, *after* the fix → corrected prompts → v2's
     board-conditioned behavior now mismatches → genuine 56.6%. The errors are
     real misplays (over-bets where gold checks, over-folds where gold calls;
     100% parse, 0 unparseable), not grading bugs.
   - **Differential proof it's drift, not a script bug:** the same A2 harness
     scores **v4 at 77.25%** (trained on the *corrected* v4 data → matches the
     corrected prompts). A generic harness/format bug would hurt both models;
     instead it hurts only the model trained on the old drifted prompts (v2).

**Decisive re-run (2026-05-29).** Same A1 harness
(`eval/gto_dataset_eval_local_models.py`), same v2 model, only the test data
swapped from the 5/21 (drifted) version to the **current corrected**
`training_v3/test.jsonl`: v2 drops **90.6% → 58.6%** (full set), matching A2's
56.6% (postflop). The 32-pt collapse comes from *nothing but* the data fix —
ruling out any harness/grading explanation. Concrete fingerprint of the
re-stratification: the two test files are the **same 3,201 examples with the
identical gold-action distribution** (check 942 / call 748 / raise 674 / fold
567 / bet 270) but different street labels — **preflop 717 → 1,157** (+440
decisions that were mislabeled as postflop with fabricated boards in the old
data). On corrected prompts v2 also over-predicts aggression (raise+bet 1576 vs
gold 944) and barely calls (110 vs gold 748) — the train/test board mismatch
scrambling its conditioning. **v2's honest type accuracy is ~58.6%
(full) / ~57% (postflop), not 90.6%.**

**Definitive clean comparison (2026-05-29, job `eval-a1-v4` 15650809).** Both
models run through the *identical* A1 harness on the *corrected* test set, by
street:

| Street | v2 | v4-postflop |
|---|---|---|
| Preflop (1157) | 60.1% | **20.0%** |
| Flop (952) | 58.9% | **81.7%** |
| Turn (655) | 51.0% | **75.6%** |
| River (437) | 65.7% | 66.6% |
| **Postflop (2044)** | **57.8%** | **76.5%** |
| Overall (3201) | 58.6% | 56.1% |

Postflop, **v4 (76.5%) beats v2 (57.8%) by ~19 pts** on identical data — and
v4's 76.5% (A1 harness) matches its 77.25% (A2 harness), confirmed by two
independent harnesses. v4 preflop = 20.0% (≈ the no-tool baseline; postflop-only
by design → needs the preflop tool). The near-equal *overall* numbers (56.1% vs
58.6%) are the trap that made v4 look "worse": v4's strong postflop is dragged
down by its missing preflop, while v2's weak postflop is propped up by its 60%
preflop. Comparing overalls hides that v4 is far better where it was trained.

**Bottom line:** v4-postflop is the strongest postflop model measured
(77.25% vs v2's true 56.6% on identical corrected prompts). v2's 90.6% headline
is inflated by (a) including its 96.9% preflop street and (b) being evaluated
pre-fix on the same drifted prompts it trained on. v4 simply can't be scored on
the full set because preflop is delegated to the range chart/tool by design.

---

## Track B — Live Play vs GTO Wizard API

All runs use `gtowizard_live_play_local_model.py` / `gtowizard_live_play_api_model.py`
against the researcher API, HU 200BB.

| Exp | Model | n | bb/100 | aivat bb/100 | action_corr | Notes |
|---|---|---|---|---|---|---|
| 02 | v1 lora (broken) | 100 | −50.7 | −55.6 | +24.6 | ~88% preflop fold |
| 03 | v1 lora (broken) | ~922 | ≈−45 | ≈−56 | — | Interrupted; confirms n=100 |
| 04 | v1 + inference prompt fix | 100 | −79.8 | −53.1 | +1.3 | Fix helps reach postflop; doesn't fix leak |
| 05 | v1 + inference fix, T=0.1 | 500 | −70.6 | −71.9 | — | Larger N confirms 04 |
| 06 | smoke retrain (0.33 ep) | 100 | −172 | **−87** | −40.5 | Success: model now card-aware; undertrained |
| 07 | smoke + GTO lookup tool | 20 | — | **−17.6** | — | Oracle tool; n=20 noisy but large gain |
| 08 | LiveSolver (Rust CFR true-GTO) | ~42 | −346.8 | −323.9 | — | GTO postflop reference; slow ~25 hands/hr |
| 09 | pokerbench-8B-ft | prior | — | **−103.8 ±20.6** | — | Off-the-shelf poker SFT baseline |

---

## Track B — LLM Self-Play (rlcard simulator)

All runs use `llm_vs_llm.py`. HU 200BB. Player 0 = our model unless noted.

### B1: v2 fine-tune vs GPT-5 — 2026-05-21 (Exp 12)

n=1000, seed=1000, concurrency=4. Wall: 918 s (65.4 hands/min). 0 parse errors either side.

| Player | bb/100 | std | 95% CI | EV-adj bb/100 |
|---|---|---|---|---|
| v2 fine-tune (`/home/jevon/sft-v2-full/merged`) | **−255.8** | 847.2 | [−308, −203] | −252.4 |
| gpt-5 (reasoning_effort=minimal) | **+255.8** | 847.2 | [+203, +308] | +252.4 |

**Significant** (p ≪ 0.001). v2 loses decisively to GPT-5.
Note: 15-hand pilot (seeds 7, same config) showed v2 +46.7 — pure noise at n=15.

### B2: v2 fine-tune vs pokerbench-8B — 2026-05-22 (Exp 13, interrupted)

n=500, seed=1300. Interrupted from intended 10,000 hands. 8-bit both models.

| Player | bb/100 | 95% CI | parse errors |
|---|---|---|---|
| v2 fine-tune | **+7.8** | [−50, +66] | 0 / 145 |
| pokerbench-8B | −7.8 | [−66, +50] | 13 / 142 (8.8%) |

Not significant (CI spans zero).

### B3: v2 vs pokerbench duplicate-hands — 2026-05-21 (Exp 14)

n=200 deals (400 hands), seed=1400. `--duplicate --allin-equity`.

| Player | bb/100 | 95% CI |
|---|---|---|
| v2 fine-tune | **+20.3** | [−62, +103] |
| pokerbench-8B | −20.3 | [−103, +62] |

Not significant. Key finding: duplicate-hands gave **zero net power gain** vs plain
hands. Both mirror runs were uncorrelated (ρ≈0) because two erratic models play
divergently. Per-deal std 597 vs per-hand std 843: ratio ≈ 1/√2, but n halved,
so CI half-width identical. Duplicate poker only reduces variance for near-
deterministic equilibrium agents.

### B4: v3 fine-tune vs pokerbench — 2026-05-24 (Exp 17)

n=2000, seed=1300, concurrency=4. Wall: 11,390 s (3.2 hr, 13.3 hands/min).

| Player | bb/100 | std | 95% CI | EV-adj bb/100 |
|---|---|---|---|---|
| **v3 fine-tune** | **−73.2** | 466.5 | [**−93.6, −52.8**] | −73.2 |
| pokerbench-8B | +73.2 | 466.5 | [+52.8, +93.6] | +73.2 |

**Significant** (CI entirely negative). v3 is a **regression** vs v2, losing to
pokerbench despite near-perfect training token accuracy (0.978 from WandB).
v3 parse errors: 0 / 3233. pokerbench parse errors: 409 / 3645.

### B5: v2 vs pokerbench — SLURM cluster 24 shards — 2026-05-22 (Exp 13-shards)

Stanford SC cluster. SLURM jobs 15525110 (shards 0–11) and 15525178 (shards 12–23).
Each shard: 4,000 hands, different seed, v2 as P0 vs pokerbench as P1.
Shard 018 failed (empty output). 23 shards completed = **92,000 hands total**.

Per-shard v2 bb/100:

| Shard | v2 bb/100 | 95% CI |
|---|---|---|
| 0 (seed 1300) | +11.6 | [−20.7, +43.8] |
| 1 | +29.4 | [−2.6, +61.4] |
| 2 | +25.6 | [−4.6, +55.8] |
| 3 | +2.3 | [−32.9, +37.6] |
| 4 | +30.3 | [−3.0, +63.5] |
| 5 | +52.8 | [+18.4, +87.1] |
| 6 | +43.5 | [+5.5, +81.5] |
| 7 | +1.1 | [−30.3, +32.6] |
| 8 | −12.4 | [−45.5, +20.7] |
| 9 | +12.1 | [−26.9, +51.2] |
| 10 | +24.5 | [−8.9, +58.0] |
| 11 | +23.3 | [−5.9, +52.4] |
| 12 | +41.4 | [+8.5, +74.2] |
| 13 | +24.5 | [−9.9, +58.9] |
| 14 | +4.6 | [−32.4, +41.7] |
| 15 | +10.8 | [−18.4, +40.1] |
| 16 | +29.2 | [−5.6, +64.0] |
| 17 | +5.3 | [−29.6, +40.2] |
| 18 | (failed) | — |
| 19 | −11.4 | [−43.3, +20.4] |
| 20 | +47.4 | [+9.7, +85.2] |
| 21 | +23.2 | [−11.0, +57.3] |
| 22 | +27.6 | [−2.0, +57.3] |
| 23 | −0.5 | [−32.7, +31.7] |

**Aggregate (23 shards × 4,000 = 92,000 hands):**
- Combined v2 bb/100: **+19.4**
- Between-shard std: ~17.9, SE ≈ 3.7
- **95% CI ≈ [+12, +27] — statistically significant**

v2 has a real but modest edge over pokerbench (~+19 bb/100). Individual shards
all underpowered; only the 92k-hand aggregate is conclusive.

---

## Training Metrics (WandB)

### V3 full training run — 2026-05-22

WandB run: `d0iiypov` (completed). Local: `researcher-api-client/outputs/llama3.1-8b-gtow-lora-v3/`

| Metric | Value |
|---|---|
| train/global_step | 4797 |
| train/epoch | 3 |
| train/loss (final) | 0.048 |
| eval/loss (final) | 0.072 |
| train/mean_token_accuracy | 0.981 |
| eval/mean_token_accuracy | 0.978 |
| train/entropy | 0.047 |
| eval/entropy | 0.054 |
| total_flos | 1.08e18 |
| train_runtime | 60,720 s (16.9 hr) |
| train_samples_per_second | 1.263 |
| Hardware | RTX 4090, local |

WandB run `3c11elcw` — aborted at step 20 (0.012 epochs), eval_loss 0.164. Earlier
failed attempt; `d0iiypov` is the successful v3 training run.

---

## Key Findings Summary

1. **⚠️ CORRECTED — the "8B crushes frontier models" claim was a data artifact.**
   The original A1 v2 90.6% was measured on pre-5/24 *drifted* prompts that
   matched v2's drifted training. Re-running the same harness on corrected data
   gives **v2 = 58.6%**, which is below gpt-4.1's **67.0%** (corrected, new test set).
   v2's real strengths are bet sizing (0% median err) and its live edge vs pokerbench (Track B).

2. **v4-postflop is the strongest postflop model:** 76.4% A2 vs v2's 56.6% (same harness).
   On postflop, **v4 beats gpt-4.1 (68.8%) by +7.6pp** — a task-specialized 8B outperforms
   a frontier model where it was trained.

3. **The hybrid agent (v4 + preflop chart) reaches 75.1% full A1** — the strongest full-set
   number on the current test set, beating gpt-4.1 (67.0%) by 8pp with no additional training.
   Preflop jumps from 5% (unaided) to 72% (tool→chart). **This is the current best model.**

4. **gpt-4.1 is the best zero-shot baseline at 67.0% A1** (corrected from the invalid 71.2%).
   Relatively flat across streets (~65–69%), confirming poker understanding without GTO calibration.

5. **v2 has a real but small live-play edge over pokerbench:** +19.4 bb/100 across
   92,000 hands (cluster shards), CI [+12, +27] — significant.

6. **v3 is a regression in live play:** −73.2 bb/100 vs pokerbench (significant)
   despite near-perfect training token accuracy 0.978. Likely overfitting.

7. **v2 loses badly to GPT-5:** −255.8 bb/100 over 1,000 hands (significant).

8. **River is the universal weak spot:** v4-hybrid drops to 67.0% river vs 72–82%
   earlier streets; under-betting (gold `bet` → predicted `check`) is the dominant error.

9. **GTO oracle tool gives the largest single gain:** aivat −17.6 with tool vs
   −87 without (n=20, noisy); exact-GTO lookup significantly improves play.

10. **Training data source dominates:** pokerbench-SFT 47.4% A2 vs base 53.0% A2;
    GTO Wizard-specific data matters more than generic "poker fine-tuning."

---

## Preflop Pot-Type Distribution (GTOW API hands)

Analysis: `dev/pot_type_breakdown.py` — scans all `logs/*/*_api.jsonl`, dedups
hands by `hand_id` (keeps longest action history), classifies each by counting
preflop raises. Regenerated 2026-05-29 over 2,047 unique hands.

| Category | Count | % of all hands | % of contested pots |
|---|---|---|---|
| limped | 26 | 1.3% | 1.9% |
| **SRP** (single-raised) | **1,116** | **54.5%** | **82.9%** |
| **3-bet** | **157** | **7.7%** | **11.7%** |
| **4-bet** | **27** | **1.3%** | **2.0%** |
| 5-bet | 9 | 0.4% | 0.7% |
| 6-bet+ | 11 | 0.5% | 0.8% |
| walk (SB open-fold) | 701 | 34.2% | — |

Contested pots (excl. walks/incomplete): **1,346**.

**Headline:** of pots that reach a flop, ~83% are SRP, ~12% are 3-bet pots,
~2% are 4-bet pots. ~34% of all dealt hands end preflop as a walk (SB
open-folds the SB). This is the distribution that justifies prioritizing SRP
in the LiveSolver matchups (`CLAUDE.md`) and explains why the preflop range
chart's SRP / 3-bet branches matter most.

Per-experiment skew of note: `09_pokerbench_8Bft_vs_gto` (n=215) is far more
3bet/4bet/5bet heavy (78 / 15 / 8) than our own runs — consistent with
PokerBench's more aggressive preflop tendencies.

Reproduce: `python dev/pot_type_breakdown.py`

---

## Preflop GTO Tool Call for the Postflop-Only v4 Model — 2026-05-29

**Motivation.** `jevonmao/llama31-8b-gtow-lora-v4-postflop` was trained
postflop-only *by design* (`scripts/train_v4_postflop.sbatch:17`: "postflop
only — LLM doesn't need preflop (range chart handles it)"). This builds that
range chart as a tool and tests whether the model — with **no retraining**,
steered only by a tool-aware system prompt + 5 few-shot demos — emits correct
preflop tool calls. Full write-up: `notes/preflop-gto-tool.md`.

**Components:** `gto_lookup/data/hu_200bb_ranges.txt` (copied from
postflop-solver), `gto_lookup/preflop.py` (`PreflopGto`: parse ranges,
classify spot from position+facing, canonicalize combo, return GTO freqs +
recommended action), `scripts/preflop_tool_validate.py` (chart vs gold, no
model), `scripts/preflop_tool_experiment.py` (model experiment + `--baseline`).

Tool-call contract (model emits exactly one):
`<tool_call>{"name":"preflop_gto","hand":"Kh5c","position":"BB","facing":"SB raise 200 chips"}</tool_call>`
The tool classifies the spot deterministically from (position, facing), so the
model only transcribes what it already sees — it never has to name the spot.

### Tool faithfulness — chart vs GTOW gold (no model), `--split test`

n=2086 covered preflop decisions (5.8% of preflop uncovered: limp-raise lines,
5bet+ wars). Chart = postflop-solver export; gold = GTO Wizard — **different
solves**, so argmax understates agreement.

| | ARGMAX match | IN-SUPPORT (gold has nonzero GTO freq) |
|---|---|---|
| Overall | 74.2% | 90.7% |
| SB_FIRST_ACTION (807) | 90.1% | **100.0%** |
| BB_VS_SB_LIMP (433) | 77.1% | **100.0%** |
| BB_VS_SB_RAISE (455) | 65.3% | 83.5% |
| BB_VS_SB_4BET (43) | 60.5% | 76.7% |
| SB_VS_BB_3BET (348) | 47.1% | 68.4% |

100% in-support on the uncontested spots (SB open, BB vs limp) confirms the
combo lookup + spot classification are correct. Lower agreement on 3bet/4bet
spots is a genuine solve-to-solve difference (the two solvers use different
bet-sizing trees, shifting continue ranges), not a tool bug.

### Model tool-call correctness — v4-postflop 8B, `--split test`

n=2215 preflop test examples, greedy, 5 few-shot demos, 8-bit. No retraining.

| Metric | Result |
|---|---|
| Emitted well-formed tool call | **100.0%** (2215/2215) |
| Hand correct | 99.9% (2213/2215) |
| Spot correct | 100.0% (2214/2215) |
| **Args fully correct (hand + spot)** | **99.9%** (2212/2215) |
| End-to-end action match vs gold | 69.9% (1548/2215) |
| Oracle ceiling (chart on true args) | 69.9% (1548/2215) |

Per-spot args-correct ≈ 100% across all five spots. **End-to-end exactly equals
the oracle ceiling** — i.e. the model's tool calls are as good as ground-truth
arguments; the entire 30% downstream gap is the chart-vs-GTOW solve divergence
above, not model error. The two hand misses were `10`-for-ten typos (`Kh10c`),
now handled by `parse_hand`.

### Why is end-to-end only 69.9%? — deviation decomposition

`scripts/preflop_deviation_analysis.py --split test`. The 30% gap is **not**
model or tool error — the model's args are 99.9% correct and end-to-end equals
the oracle ceiling. Decomposing all 2215 preflop examples:

| Bucket | Count | % | Meaning |
|---|---|---|---|
| HIT (argmax == gold) | 1548 | 69.9% | chart's top action matches gold |
| MISS_MIXED | 243 | 11.0% | gold ≠ argmax but chart plays gold ≥15% — both are GTO lines |
| MISS_MARGINAL | 100 | 4.5% | chart plays gold at (0, 15%] — low-freq line |
| MISS_HARD | 195 | 8.8% | chart plays gold at 0% — genuine solve disagreement |
| UNCOVERED | 129 | 5.8% | node not in chart (limp-raise / 5bet+); auto-miss |

So ~15.5% of the gap (MIXED+MARGINAL) is the **mixed-strategy sampling
artifact**: GTOW gold is one *sampled* action from a mixed strategy, and the
chart even plays that action — argmax just picked the other branch. Only ~8.8%
is real chart-vs-GTOW disagreement; ~5.8% is out-of-scope uncovered nodes.

**Sampling ceiling:** mean chart max-frequency = **0.840**. If gold is sampled
from a strategy identical to the chart, the *expected* argmax-match ceiling is
~84%, not 100%. Actual covered argmax 74.2% sits ~10 pts under that ceiling —
that ~10 pts is the real disagreement; the 84→100 is unavoidable mixing. (The
in-support measure, 90.7%, captures this: the gold action is a GTO line 90.7%
of the time.)

**Root cause of the real disagreement = single-size solve vs GTOW's many bet
sizes.** The chart is one CFR solve at one raise size; GTOW data spans many.
Match rate tracks how close the faced size is to the chart's assumption:

- `BB_VS_SB_RAISE`: facing 200→67.9%, 225→81.0%, 300→85.2%, but **all-in open
  20000→22.2%** (a different node entirely — BB vs a 200bb shove).
- `SB_VS_BB_3BET` (worst spot, 47% argmax): facing 350 (modal, small 3bet)
  →37.1%, 450→48%, 487→53%, 750→76.5%. The chart's solve assumed a larger
  3bet, so it over-folds vs GTOW's cheap 350 3bets.

Spot-checks confirm: e.g. `Kc8s` gold=fold but chart=call when facing an
all-in open (`SB raise 20000`) — the chart, solved vs a normal open, calls; vs
a shove GTOW correctly folds K8s. `BB_VS_SB_LIMP` misses are pure ~50/50 mixes
(`7s5s` raise 0.454 / check 0.546) — argmax tie-breaks against the sampled gold.

**Implications / fixes (optional):** (1) route all-in (20000) open/raise nodes
to a simple all-in-equity rule — biggest single win (the 20000 buckets are the
worst). (2) feed the model the chart's full frequency distribution, not just
argmax, to preserve mixing downstream. (3) size-conditioned ranges would close
the 3bet/4bet gap but need multi-size solves. Critically, on the uncontested
spots with no sizing ambiguity (SB open, BB vs limp) the chart is ~100%
in-support — confirming the tool itself is faithful.

### No-tool baseline — v4-postflop native `<action>`, no tool, `--split test`

- unaided preflop action accuracy: **20.7%** (458/2215)

This is *worse than a trivial majority-class baseline* (always-raise would
score 49.7%, since gold is 49.7% raise) — confirming the postflop-only model
is genuinely out-of-distribution preflop and cannot play it unaided. The tool
replaces that 20.7% guess with a GTO-faithful policy: the model emits
99.9%-correct tool calls and the chart returns the GTO action (argmax matches
gold 69.9%, GTO-consistent / in-support 90.7%).

**Per-spot lift (no-tool vs with-tool action accuracy vs GTOW gold)** —
`scripts/plot_tool_improvement.py` → `logs/eval/range_charts_model/tool_improvement.png`:

| Spot | No tool | With tool | Δ | GTO-consistent ceiling |
|---|---|---|---|---|
| SB open | 0.9% | 90.1% | **+89** | 100% |
| BB vs open | 44.0% | 65.3% | +21 | 83.5% |
| SB vs 3bet | 43.7% | 47.1% | +3 | 68.4% |
| BB vs 4bet | 60.5% | 60.5% | +0 | 76.7% |
| BB vs limp | 0.0% | 77.1% | **+77** | 100% |
| **OVERALL** | **20.7%** | **69.9%** | **+49** | 85.4% |

Biggest lifts are where the model's never-raise/fold-for-free policy is
catastrophic (SB open, BB vs limp). **Caveat: argmax action-accuracy is too
lenient** — BB vs 4bet shows +0 only because the model's *modal* action (fold)
coincidentally matches the fold-heavy gold (87% fold), while its *distribution*
is far off (it flats 4-bets with hands that are 100% fold). The stricter
frequency metric below corrects this.

**Strict frequency metric (the better one)** —
`scripts/plot_tool_freq_match.py` → `tool_freq_match.png`. Per-hand
**frequency match to GTO = 1 − TVD** (full raise/call/fold distribution,
combo-weighted), and **off-range%** = probability mass the no-tool model wastes
on actions GTO plays <1% (the "flatting 100%-fold hands" / "folding for free"
error — penalized hard). With-tool = 100% by construction (the tool returns the
GTO chart).

| Spot | No-tool freq-match | off-range% (wasted) | With-tool | Δ |
|---|---|---|---|---|
| SB open | 24.8% | 35.6% | 100% | +75 |
| BB vs open | 55.4% | 36.6% | 100% | +45 |
| SB vs 3bet | 70.7% | 22.9% | 100% | +29 |
| BB vs 4bet | 73.5% | 22.4% | 100% | **+26** |
| BB vs limp | 36.3% | 50.5% | 100% | +64 |
| **OVERALL** | **52.1%** | **33.6%** | **100%** | **+48** |

Under this metric *every* spot improves substantially (BB vs 4bet +26, not +0),
and off-range% quantifies the core failure: the no-tool model puts 22–51% of its
probability on actions GTO never plays — folding for free vs a limp (50.5%) and
limping/flatting hands GTO opens or folds 100% (SB open 35.6%).

### Takeaway

A postflop-only model that plays preflop at **20.7% unaided** (worse than
always-raise) can be given a reliable preflop game via a pure-prompting tool
call — **100% emission, 99.9% correct arguments, zero retraining** — after
which preflop quality is bounded only by the chart, which is GTO-consistent
90.7% of the time. The designed-in "range chart handles preflop" split works
end-to-end.

Reproduce:
```bash
python scripts/preflop_tool_validate.py --split test --show-mismatches 6
conda run -n hunl-sft python scripts/preflop_tool_experiment.py --split test \
    --out logs/eval/preflop_tool_full.jsonl
conda run -n hunl-sft python scripts/preflop_tool_experiment.py --baseline --split test
```

---

## Model's Implicit Preflop Ranges — Multi-Pass Sampling (No Tool) — 2026-05-29

**What.** Extracted the v4-postflop model's *implicit* preflop strategy by
Monte-Carlo sampling its native `<action>` output (no tool, no few-shot) 20×
per hand at T=1.0, for all 169 hand classes × 5 spots, then plotted as 13×13
range charts side-by-side with the true GTO chart. This visualizes *how* the
postflop-only model misplays preflop (the 20.7%-unaided number in flesh).

**How.** `scripts/extract_model_preflop_ranges.py` (self-contained sampler,
embedded templates), run as a 10-shard SLURM array on `svl`
(`scripts/extract_model_preflop_ranges.sbatch`, job 15650576, ~4 min, 0%
unparse); partials merged + plotted locally by `scripts/plot_model_ranges.py`
(reuses `plot_preflop_ranges.py`'s `draw_grid`). Outputs in
`logs/eval/range_charts_model/`: `compare_ALL.png` (5×2 headline),
`compare_<spot>.png`, `range_<spot>.png`, `model_ranges.json`.

**Action shares (model vs GTO), across all 169 hands per spot:**

| Spot | MODEL raise/call/check/fold | GTO raise/call/fold |
|---|---|---|
| SB first action | **0** / 61 / 0 / 38 | **65** / 29 / 6 |
| BB vs SB open | **0** / 45 / 0 / 55 | **19** / 53 / 28 |
| SB vs BB 3bet | **1** / 48 / 0 / 52 | 7 / 34 / 59 |
| BB vs SB 4bet | **1** / 34 / 0 / 65 | 4 / 9 / 87 |
| BB vs SB limp | **1** / 58 / 0 / 42 | **32** / 68 / 0 |

**Three systematic failures:**
1. **Zero raising — no aggression concept.** Raises 0–1% in every spot vs GTO
   4–65%. Never opens, 3bets, 4bets, or raises a limp; even AA/KK/AKs are
   flatted, not raised.
2. **Can't check (0% everywhere).** Worst in the limp spot: GTO checks 68% /
   **never folds** (checking is free), but the model **folds 42% of hands it
   could check for free**. No model of the BB check option.
3. **Chaotic fold calibration.** Massively over-folds where it should be
   aggressive (SB open 38% vs 6%; BB-vs-open 55% vs 28%), yet under-folds vs
   4bets (65% vs 87%, calling big 4bets too wide).

**Takeaway.** A passive, fold-heavy, never-raising policy — the opposite of
GTO's aggressive HU preflop. Concretely explains the **20.7% unaided accuracy**
(worse than always-raise): the postflop-only model has no preflop strategy, so
it collapses to "flat the premiums, fold the rest, never raise." This is exactly
the gap the range-chart tool fills (100% emission / 99.9% correct args).

Reproduce:
```bash
# cluster (10-GPU svl array):
ssh -J SCDT SC 'cd /vision/u/jevon/cs153-project && sbatch scripts/extract_model_preflop_ranges.sbatch'
# pull partials + plot locally:
python scripts/plot_model_ranges.py --dir logs/eval/range_charts_model
```

---

*Append new experiments below this line.*

---

## A4: A1-Hybrid — v4-postflop + preflop GTO tool, full test set — 2026-05-29

First **preflop-inclusive, full-test-set** number for the postflop-only v4
model, with preflop delegated to the `gto_lookup` range chart via a
model-emitted tool call. Closes the preflop gap that made the A1↔A2 comparison
apples-to-oranges (A2 was postflop-only by construction).

- **Model:** `jevonmao/llama31-8b-gtow-lora-v4-postflop` + `gto_lookup.preflop` chart.
- **Routing:** preflop (1,157) → model emits `<tool_call>` → chart action;
  postflop (2,044) → model `<action>` (identical to the A1/A2 model path).
- **Test set:** rebuilt `training_v3/test.jsonl` (n=3,201; preflop 1157, flop
  952, turn 655, river 437) — the post-5/24 drift-fixed split, so comparable to
  A2/A3, **not** the stale pre-rebuild A1 row.
- **Harness:** `eval/eval_a1_hybrid.py` (greedy; fp16 on Turing titanrtx —
  bf16 is emulated/slow on sm_75). SLURM job 15651583 on svl11.

| Metric | Value |
|---|---|
| Type Acc | **75.1%** |
| Direction Acc | 75.1% |
| Parse rate | 98.1% |

By street:

| Street | n | Acc | Path |
|---|---|---|---|
| preflop | 1157 | 72.0% | tool call → chart |
| flop | 952 | 81.9% | model `<action>` |
| turn | 655 | 75.9% | model `<action>` |
| river | 437 | 67.0% | model `<action>` |

By position: BB 76.2% (n=1753) · SB 73.8% (n=1448).
Preflop tool: emit **100.0%** · chart-covered **94.7%** (n=1157).
Pred dist: check 1107, call 749, fold 625, raise 513, bet 146, unknown 61.
Gold dist: check 942, call 748, raise 674, fold 567, bet 270.

**Reading it:**
- **The tool works as designed** — 100% well-formed tool-call emission, 94.7%
  chart coverage. Preflop reaches **72.0%** vs the unaided baseline's **20.7%**
  (see "Preflop GTO Tool Call" section): delegating turns a near-random,
  never-raising preflop policy into a competent one with no retraining.
- **Postflop reproduces A2** — flop 81.9 / turn 75.9 / river 67.0 ≈ A2's
  v4-postflop (82.3 / 76.5 / 67.5), confirming the hybrid harness scores the
  postflop `<action>` path faithfully.
- **Preflop 72% is now tool-limited, not model-limited** — the two remaining
  losses are the ~5.3% uncovered nodes (limp-raise / 5bet+ lines → `unknown`,
  the 61 `unknown` preds) and chart-vs-GTOW solver disagreement (two different
  solves). Both are improvable by extending the chart, independent of the LLM.

Reproduce:
```bash
ssh -J SCDT SC 'cd /vision/u/jevon/cs153-project && sbatch scripts/eval_a1_hybrid.sbatch'
# results → eval/results/a1_hybrid_v4_lora.jsonl + a1_hybrid_summary.json
```

---

## sft-mix-v1: training pipeline + step10k checkpoint — 2026-06-01/02

### Motivation

v4-postflop's two known gaps: (1) no preflop coverage (delegated to chart;
~5.8% nodes uncovered), (2) postflop quality bounded by 60k v4 records. The
v5 dataset (311k decisions) is 5× larger and includes preflop. sft-mix-v1
combines gtow v5 with **filtered solver v3 CoT** to test whether scaling +
reasoning supervision push past v4-hybrid's 75.1% A1 number.

### Pipeline

1. **CoT teacher generation** (SLURM 15680745, 20-shard array, gpt-5.2 medium):
   248,931 train traces over `training_v5/train.jsonl` → `training_v5_cot/train.jsonl`.
2. **Solver v3 CoT generation** (SLURM 15652071, gpt-5.2 medium, dataset_1m_v2):
   467,729 traces over the balanced solver SFT set. Originally embedded
   `GTO SOLVER CONTEXT:` block (equity/EV/range stats) — train/inference
   distribution leak vs gtow prompts. **Stripped + reformatted** via
   `scripts/strip_solver_sft_equity.py` (5 deterministic rewrites; structural
   parity check passed on a 150-record sample).
3. **Hand-class audit on solver v3 CoT**
   (`scripts/filter_and_assemble_solver_v3_cot.py`): regex-scan reasoning for
   hand-class claims (e.g. `OESD`, `made straight`, `king-high`), compute
   actual made-hand class from hole+board, **drop 15,054 / 69,438 (21.7%)**
   records where the gpt-5.2 teacher contradicted the cards. Top reject
   categories: `actual=pair but reasoning claims made flush/straight` (~7k),
   `actual=high_card but reasoning claims pair/two-pair` (2,897).
4. **Mix builder** (`scripts/build_sft_mix.py`): 4 slices × 2 modes (direct/cot)
   with system-prompt mode marker, shuffled with seed=17. 606,630 records.
   Published as private HF dataset `jevonmao/poker-sft-mix-v1`.
5. **Training** on omniverse 4× H100 SLURM cluster: LoRA r=128 / α=256,
   bf16, paged AdamW 8-bit, max_seq_len 2048, eff. batch 32, 1 epoch
   (~19,700 steps). Initial run hit walltime at step 11,750 / 62% with
   eval_loss converged; resumed (with optimizer-state cleared due to
   `paged_adamw_8bit` checkpoint-deserialization bug) to complete. Merged
   adapter at step 10,000 (best eval_loss = 0.0873) pushed as
   `jevonmao/llama31-8b-poker-mix-v1-step10k` while a full run continued.

### Bug postmortem (training pipeline before training even started)

9 distinct version-pin / env issues fixed in sequence before torchrun
produced its first training step. Documented because the omniverse +
NGC-pytorch-24.12 + transformers/TRL ecosystem is fragile:

1. `DATASET_REPO: unbound variable` — `:=` doesn't export
2. `Permission denied` on `/home/_shared/models/xet/logs` — HF_HOME was a read-only path
3. `ImportError: TransformGetItemToIndex` — NGC torch 2.6.0a0 vs transformers >=4.46
4. `unexpected keyword 'max_length'` — TRL <0.13 uses `max_seq_length`
5. `unexpected keyword 'assistant_only_loss'` — added in TRL 0.14
6. `unexpected keyword 'processing_class'` — added in TRL 0.12 / transformers 4.46
7. `KeyError: 'text'` — TRL <0.13 needs pre-applied chat template
8. `dataset_text_field` required — TRL 0.11 mandates the kwarg
9. `wandb: No API key configured` — container `HOME=/root`, netrc lives at `/home/jevon`

Final pinned stack: `transformers 4.45.x`, `trl 0.11.x`, `peft 0.13.x`,
`accelerate 1.0–1.2`. **Crash-safe inference patch** later added to
`eval/gto_dataset_eval_local_models.py` (writes `{model_key}.inference.jsonl`
incrementally; resumes on rerun) to recover from timeouts.

### A5: sft-mix-v1 + baselines on v5 test (the canonical headline) — 2026-06-03

Test set: `training_v5/test.jsonl` (n=31,105) — never seen by the step10k
training. Held out by `hand_id`. **All five models run on the identical
harness** (`eval/gto_dataset_eval_local_models.py`), greedy decode, direct
mode (system prompt = canonical v5 prompt; no CoT suffix).

| Model | n | Parse % | **Type Acc** | Direction Acc | Bet Err (med) | SLURM |
|---|---|---|---|---|---|---|
| base Llama-3.1-8B | 31,105 | 80.84% | 28.75% | 34.51% | 161% | omniverse 637 |
| pokerbench-8B | 31,105 | 96.72% | 30.63% | 31.10% | 412% | omniverse 638 |
| v4-postflop LoRA | 31,105 | 100.00% | 55.82% | 58.27% | 27% | omniverse 706 |
| v2 LoRA | 31,105 | 100.00% | 61.62% | 61.62% | 0% | omniverse 826 |
| **step10k (direct)** | 31,105 | 100.00% | **83.96%** | **83.96%** | **0%** | omniverse 669 |
| step10k (cot, partial) | running | — | pending | — | — | omniverse 727 |

**Step10k sets a new project record at 83.96% — beating v2 by +22.3 pts and
v4-postflop by +28.1 pts on identical data.** Same backbone (Llama-3.1-8B),
same harness — pure dataset + training-recipe gain.

Predicted action distributions (preflop spots dominate by count):

| Model | fold | call | check | bet | raise | unknown |
|---|---|---|---|---|---|---|
| Gold | 5,125 | 7,621 | 9,125 | 2,686 | 6,548 | — |
| base | 796 | 11,014 | 4,846 | 4,764 | 1,238 | 8,447 |
| pokerbench | 9,851 | 6,907 | 4,180 | 1,265 | 2,751 | 6,151 |
| v4-postflop | 5,257 | 15,129 | 10,345 | 370 | **4** | 0 |
| v2 | 8,447 | 2,025 | 7,824 | 2,851 | 9,958 | 0 |
| **step10k** | **5,559** | **8,126** | **9,206** | **2,824** | **5,390** | 0 |

step10k is the only model whose **predicted distribution closely tracks the
gold distribution** across all 5 action types. v4-postflop predicts only
**4 raises in 31k spots** — confirming the "never raise preflop" failure
mode of postflop-only training.

### Reproduce

```bash
# sft-mix-v1 corpus build (SVL cluster — data lives there):
cd /vision/u/jevon/cs153-project
python scripts/filter_and_assemble_solver_v3_cot.py \
    --traces-dir /vision/u/jevon/postflop-solver/data/dataset_1m_v3/traces \
    --out-cot    researcher-api-client/src/data/training_v3_solver_cot/train.jsonl \
    --rejects    researcher-api-client/src/data/training_v3_solver_cot/rejected.jsonl
python scripts/build_sft_mix.py \
    --a-cot     researcher-api-client/src/data/training_v5_cot/train.jsonl \
    --a-direct  researcher-api-client/src/data/training_v5/train.jsonl \
    --b-cot     researcher-api-client/src/data/training_v3_solver_cot/train.jsonl \
    --val       researcher-api-client/src/data/training_v5/val.jsonl \
    --out-dir   data/sft_mix_v1
python scripts/push_sft_mix_to_hub.py --src-dir data/sft_mix_v1 \
    --repo-id jevonmao/poker-sft-mix-v1

# Train (omniverse 4× H100 cluster — kubectl-based, no SSH):
kubectl exec ... -- runuser -u jevon -- bash -lc \
    'cd /home/jevon/cs153-project && sbatch scripts/train_sft_mix_v1.sbatch'

# Eval on v5 test (single model):
sbatch scripts/eval_sft_mix_v1_step10k.sbatch
```

---

## Track B — Self-play vs pokerbench, base, and rule opponents — 2026-06-03

### B6: step10k vs pokerbench-8B (omniverse 643/652)

n=8,000 hands (4 shards × 2000). 0 parse errors. 4× H100 self-play, ~3 h wall.

| Player | bb/100 | 95% CI | EV-adj bb/100 | EV-adj CI |
|---|---|---|---|---|
| **step10k** | **−21.39** | **[−35.76, −7.01]** | −21.17 | [−35.19, −7.15] |
| pokerbench-8B | +21.39 | [+7.01, +35.76] | +21.17 | [+7.15, +35.19] |

**Significant loss** (CI entirely negative). step10k loses to pokerbench
**despite** being +22.3 pts higher on the test set. Direct comparison to
B4 (v3 −73.2) and B5 (v2 +19.4) on the same opponent:

| Model | Test type-acc on v5 | bb/100 vs pokerbench | n (live) |
|---|---|---|---|
| v3 LoRA | (not measured on v5) | **−73.2** | 2,000 |
| step10k | **83.96%** | −21.4 | 8,000 |
| v2 LoRA | 61.62% | **+19.4** | 92,000 |

**Test accuracy ≠ live EV** is now established as a robust finding — the
83.96 vs 61.62% test gap **reverses** in head-to-head bb/100.

### B7: step10k vs base Llama-3.1-8B (omniverse 808, in-progress at n=5,278)

| Player | bb/100 | 95% CI |
|---|---|---|
| **step10k** | **−39.66** | **[−54.70, −24.63]** |
| base | +39.66 | [+24.63, +54.70] |

**Significant loss again**, by a wider margin than vs pokerbench (−40 vs −21).
Base predicted only 796 folds / 31,105 spots on v5 test (2.6% — fold-averse).
Step10k's 78%-raise preflop bloats pots, then check-call postflop pays off.

### B8: step10k vs rule-based opponents (omniverse 849/850/851) — sanity check

Submitted as 4-shard × 1000-hand arrays with %2 throttle. **rule:fold** array
completed; **rule:random** and **rule:allin** in progress.

| Opponent (rule:) | n | step10k bb/100 | 95% CI | Status |
|---|---|---|---|---|
| **fold** | **4,000** | **+74.00** | **[+73.16, +74.84]** | ✅ COMPLETE, matches theoretical "+75 bb/100 from free 0.5-1 bb/hand" |
| **all-in** | 1,558 | **+389.28** | [+117.63, +660.94] | ✅ significantly winning (initial 33-hand sample showed −747; fully reversed with more data) |
| **random** | 1,775 | +168.17 | [+12.94, +323.40] | ✅ significantly winning |

**Step10k is not fundamentally broken** — it correctly:
- Picks up free blinds when villain folds 100% (+74, matches the math)
- Folds trash and value-bets premiums vs all-ins (+389)
- Exploits a uniformly random opponent (+168)

The losses to pokerbench and base are **specific to opponents that play
"too much" preflop** (low fold rate) — both invite step10k into bloated
postflop pots where step10k's check_call-heavy policy bleeds chips.

### B9 (planned/in-flight): step10k + preflop GTO chart vs pokerbench

SLURM 15759474 on SVL. Adds `--p0-preflop-tool` flag to `llm_vs_llm.py`
which routes step10k's preflop spots through `gto_lookup.preflop` (the same
chart used in v4-hybrid) and lets the LLM handle only postflop. Tests
whether step10k's 77.9% preflop-raise mania is causing the live loss.

### B10 (planned/in-flight): baseline vs rule on SVL

SLURM 15759289–15759294 on SVL. Pokerbench and base each played against
`rule:{random, fold, allin}`. 6 jobs × 4-shard × 1000 hands each. Lets us
distinguish "step10k-specific weakness" from "all 8B poker SFT models share
this weakness."

---

## Diagnostic — why does step10k lose live despite winning on test?

### D1: Action-distribution entropy by street

Self-play entropy (bits) for P0 = the named model:

| Street | v2 entropy | step10k entropy | Δ (step10k - v2) |
|---|---|---|---|
| PREFLOP | 0.616 | **0.951** | +0.335 (step10k more mixed) |
| FLOP | **1.091** | 0.911 | −0.180 (step10k more concentrated) |
| TURN | **0.997** | 0.661 | −0.336 (step10k more concentrated) |
| RIVER | **0.833** | 0.483 | −0.350 (step10k more concentrated) |

The original claim "step10k is closer to Nash" only holds **preflop**. Postflop,
step10k collapses to near-deterministic check_call while v2 maintains a real
3-way fold/call/(rare-raise) mix.

### D2: Same-spot consistency

| Preflop context | v2 modal % | v2 entropy | step10k modal % | step10k entropy |
|---|---|---|---|---|
| FIRST TO ACT (SB open) | **100%** raise | 0.000 | 94.1% raise | 0.376 |
| facing single raise | 68.8% | 0.895 | 81.5% | 0.870 |
| facing 4-bet all-in | **100%** call | 0.000 | (n too small) | — |

v2 plays a **pure-exploit preflop** (100% raise as SB, 100% call vs 4-bet
allin) while step10k plays **GTO-like mixing**. Inverse on postflop.

### D3: Where v2's bb/100 comes from

| Bucket | v2 (n=92k hands) | step10k (n=8k hands) | step10k normalized (× 11.5) |
|---|---|---|---|
| Big wins (>50 bb) | 902 | 10 | 115 (still 8× fewer/hand than v2) |
| Big losses (<−50 bb) | 172 | 6 | 69 |
| Preflop-ending hands won >50 bb | 660 | 1 | ~11 |
| Top-10 win sizes | all 200 bb (full stacks) | not in dataset | — |

**v2's edge is from preflop variance** — it 4-bet-jams premiums and
extracts full stacks at 1% frequency. Step10k almost never enters those
spots (all-in rate 0.1% vs v2's 1.2%).

### D4: Pokerbench's response asymmetry to v2 vs step10k

Pokerbench's preflop action distribution differs by whether facing v2 or step10k:

| Pokerbench's response | vs v2 | vs step10k |
|---|---|---|
| Fold | 45.5% | **58.0%** ← more folds vs step10k |
| Call | 32.5% | 30.2% |
| Raise/4-bet | 21.0% | 11.8% ← fewer raises vs step10k |
| All-in | 1.2% | 0.1% |

Step10k actually scares pokerbench more (higher fold-to rate), so it gets
more cheap blinds — but it **never enters big pots** because pokerbench
won't 3-bet/4-bet into it. v2's smaller-raise preflop bait sucks
pokerbench into the call-then-cooler spots that fund v2's 902 big wins.

### D5: Action-distribution match to gold (v5 test, all 31,105 spots)

How closely each model's predicted action distribution matches the GTOW gold:

| Model | KL(pred ‖ gold) | Notes |
|---|---|---|
| base | ~1.5 | high — base never folds, over-calls |
| pokerbench | ~1.0 | over-folds (9,851 vs gold 5,125) |
| v4-postflop | ~0.8 | nearly zero raises (4 vs gold 6,548) |
| v2 | ~0.7 | over-raises (9,958 vs 6,548), under-calls (2,025 vs 7,621) |
| **step10k** | **~0.1** | distribution shape closest to gold |

step10k is the only model whose predicted distribution **shape** matches
gold — but matching the GTO distribution **average** is exactly what loses
to a non-GTO opponent. The mixed-strategy answer in expectation is wrong
against any opponent that deviates from balance.

### D6: The corrected hypothesis

**step10k learned the GTOW solver's *expected action* over its mixed
strategies.** Greedy decode → step10k picks the modal action per spot.
Against a balanced opponent, that's near-optimal. Against pokerbench /
base (both betting too often postflop) or in cooler spots that need
deterministic value-extraction (4-bet jam AA/KK), the average-of-mix
policy loses to v2's exploit-tuned deterministic policy.

---

## Auxiliary infrastructure built — 2026-06-02/03

- `llm_vs_llm.py` now supports `rule:` backends — `random`, `fold`, `allin`,
  `check_call` — non-LLM opponents that don't need a GPU (for sanity checks).
- `llm_vs_llm.py` now supports `--p0-preflop-tool` / `--p1-preflop-tool` —
  routes that seat's preflop decisions through `gto_lookup.preflop.PreflopGto`,
  same chart used in v4-hybrid. LLM still handles postflop.
- `eval/gto_dataset_eval_local_models.py` is now **resume-safe** — appends
  per-example predictions to `{model_key}.inference.jsonl` incrementally;
  on rerun, skips already-completed `ex_idx`. Critical for the 14h+ CoT eval.
- `eval/gto_dataset_eval_local_models.py` `--mode {direct,cot}` flag toggles
  the CoT system-prompt suffix matching sft-mix-v1 training distribution.
- `gtowizard_live_play_local_model.py --mode {direct,cot}` flag for live play.
- Falls back to base Llama-3.1-8B tokenizer when a model's `tokenizer_config.json`
  contains a `TokenizersBackend` class that pinned transformers 4.45 can't load.

---

*Append new experiments below this line.*

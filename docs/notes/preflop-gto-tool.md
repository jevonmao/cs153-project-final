# Preflop GTO tool call for the postflop-only v4 model

## Motivation

`jevonmao/llama31-8b-gtow-lora-v4-postflop` was trained **postflop-only by
design**. The training sbatch (`scripts/train_v4_postflop.sbatch:17`) states
the rationale outright:

> `- postflop only : LLM doesn't need preflop (range chart handles it)`

So preflop is a deliberate gap in the model. The correct behaviour preflop is
to **delegate** to a GTO range chart rather than guess. This work builds that
chart as a tool and tests whether the model — with no retraining, steered only
by a tool-aware system prompt + few-shot demos — emits correct preflop tool
calls.

## Components

| File | Role |
|------|------|
| `gto_lookup/data/hu_200bb_ranges.txt` | HU 200BB preflop ranges, copied verbatim from `postflop-solver/data/hu_200bb_ranges.txt` |
| `gto_lookup/preflop.py` | `PreflopGto` — parses the ranges, classifies the spot from (position, facing), canonicalizes a combo, returns per-action GTO frequencies + recommended action |
| `scripts/preflop_tool_validate.py` | Pure-Python validation: chart vs SFT v4 preflop gold (no model) |
| `scripts/preflop_tool_experiment.py` | Model experiment: does the v4 8B issue correct preflop tool calls? `--baseline` for the no-tool contrast |

## Covered spots

The chart covers the five HU 200BB preflop nodes (`SB_FIRST_ACTION`,
`BB_VS_SB_RAISE`, `SB_VS_BB_3BET`, `BB_VS_SB_4BET`, `BB_VS_SB_LIMP`). Any other
node (limp-then-raise lines, 5bet+ wars — ~5.8% of preflop decisions in the v4
test set) is reported `covered=False` so the caller falls back to judgement.

Combo notation matches the ranges file exactly: higher rank first; for a pair,
higher suit first in c<d<h<s order (so s>h>d>c). `parse_hand` is tolerant —
accepts shorthand (`Kh5c`), `10` for ten (`Kh10c`), and the prompt's English
form (`King of Heart and Five of Club`).

## Tool-call contract

The model emits exactly one call and nothing else:

```
<tool_call>{"name": "preflop_gto", "hand": "Kh5c", "position": "BB",
            "facing": "SB raise 200 chips"}</tool_call>
```

`facing` is the text after "Before the flop," verbatim, or `none` when first to
act. The tool classifies the spot deterministically from (position, facing),
so the model never has to name the spot — it only transcribes what it already
sees. The tool returns the GTO frequencies + the argmax action (+ a standard
raise size when the action is a raise).

## Results

### Tool faithfulness (chart vs GTOW gold, no model) — `preflop_tool_validate.py --split test`

n=2086 covered preflop decisions (5.8% uncovered). The chart is the
postflop-solver export; the gold is GTO Wizard — **two different solves**, so
exact argmax understates agreement.

- ARGMAX match: 74.2% · IN-SUPPORT (gold action has nonzero GTO freq): 90.7%
- Near-perfect on uncontested spots: SB_FIRST_ACTION 90.1% argmax / 100%
  in-support; BB_VS_SB_LIMP 77.1% / 100%.
- Lower on 3bet/4bet spots (SB_VS_BB_3BET 47% argmax / 68% in-support) where
  the two solvers use different bet-sizing trees, shifting continue ranges.

### Model tool-call correctness — `preflop_tool_experiment.py --split test`

(filled in from `logs/eval/preflop_tool_full.log`)

- emitted well-formed tool call: __%
- args fully correct (hand + spot): __%
- end-to-end action match vs gold: __%  (≈ oracle ceiling, i.e. the model's
  tool calls are as good as ground-truth args; remaining loss is the
  chart-vs-GTOW divergence above, not model error)

### No-tool baseline — `preflop_tool_experiment.py --baseline --split test`

- unaided preflop action accuracy (native `<action>`): __%

## Reproduce

```bash
# validate the chart against SFT gold (no model, fast)
python scripts/preflop_tool_validate.py --split test --show-mismatches 6

# model tool-call experiment (RTX 4090, hunl-sft env)
conda run -n hunl-sft python scripts/preflop_tool_experiment.py \
    --split test --out logs/eval/preflop_tool_full.jsonl

# no-tool baseline
conda run -n hunl-sft python scripts/preflop_tool_experiment.py \
    --baseline --split test
```

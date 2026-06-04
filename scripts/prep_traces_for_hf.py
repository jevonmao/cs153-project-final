#!/usr/bin/env python3
"""Prepare the dataset_1m_v2 reasoning traces for a HuggingFace dataset upload.

Reads the 20 trace shards (schema: ex_idx, gold_action, reasoning, ok,
metadata{matchup,street,board,to_act,hero_hand,action_freq,bet_size_class},
scenario), drops ok=false rows, and emits two views:

  raw/traces.jsonl       — full record, pass-through (one JSON object per line)
  sharegpt/train.jsonl   — ShareGPT CoT conversations for SFT:
        system  : teacher persona
        human   : scenario + reasoning-then-action instruction
        gpt     : "<reasoning>\\n\\n<action>{gold}</action>"
     plus a flat `metadata` object for downstream filtering.

Also writes README.md (dataset card with config definitions).

Usage:
    python prep_traces_for_hf.py \
        --in-dir  /vision/u/jevon/postflop-solver/data/dataset_1m_v2/traces \
        --out-dir /vision/u/jevon/postflop-solver/data/dataset_1m_v2/hf_upload
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

# Teacher persona — verbatim from eval/generate_reasoning_traces.py so the
# ShareGPT system turn matches how the traces were produced.
_TEACHER_SYSTEM = (
    "You are a specialist in Heads Up No Limit Texas Hold'em. You are shown a "
    "game scenario and the known-optimal action for that spot, and you explain "
    "the reasoning behind that action — using the same plain language and "
    "terminology the scenario uses to describe the hand."
)

_STUDENT_INSTRUCTION = (
    "Explain your reasoning step by step, then give your final decision "
    "wrapped in <action></action> tags."
)

_README = """\
---
license: cc-by-4.0
task_categories:
  - text-generation
language:
  - en
tags:
  - poker
  - heads-up-no-limit
  - texas-holdem
  - gto
  - chain-of-thought
  - reasoning-traces
size_categories:
  - 100K<n<1M
configs:
  - config_name: raw
    data_files: raw/traces.jsonl
  - config_name: sharegpt
    data_files: sharegpt/train.jsonl
---

# Postflop-Solver Reasoning Traces (1M, v2)

Teacher-forced chain-of-thought reasoning traces for **Heads-Up No-Limit Texas
Hold'em** postflop decisions, distilled from a GTO solver (`postflop-solver`)
plus a strong LLM teacher.

Each example pairs a game scenario with the **known-optimal solver action** and
a step-by-step natural-language justification of *why* that action is correct.
The teacher is conditioned on the gold action (teacher forcing), so every trace
supports the correct move — suitable for CoT distillation into a student model.

## Configs

| Config     | File                   | Use                                            |
|------------|------------------------|------------------------------------------------|
| `raw`      | `raw/traces.jsonl`     | Full per-example record (scenario + reasoning) |
| `sharegpt` | `sharegpt/train.jsonl` | ShareGPT `conversations` ready for SFT         |

```python
from datasets import load_dataset
ds = load_dataset("jevonmao/postflop-solver-reasoning-traces-1m", "sharegpt")
```

## `raw` schema

```json
{
  "ex_idx": 40,
  "gold_action": "call",
  "reasoning": "With Seven of Spade and Eight of Spade on ...",
  "ok": true,
  "metadata": {
    "matchup": "SRP", "street": "flop", "board": "5c6c9d",
    "to_act": "SB", "hero_hand": "7s8s",
    "action_freq": 0.768, "bet_size_class": "none"
  },
  "scenario": "You are a specialist in playing Heads Up No Limit ..."
}
```

The `scenario` includes a `GTO SOLVER CONTEXT` block (equity, EV, range/nut
advantage); the teacher saw this and the `reasoning` references it. These are
**teacher** traces — at inference a student would not have solver context.

## `sharegpt` schema

```json
{
  "conversations": [
    {"from": "system", "value": "You are a specialist in Heads Up ..."},
    {"from": "human",  "value": "<scenario>\\n\\nExplain your reasoning step by step, ..."},
    {"from": "gpt",    "value": "<reasoning>\\n\\n<action>call</action>"}
  ],
  "metadata": { ... same as raw ... }
}
```

## Composition

- **Matchups:** SRP / 3BP / 4BP (single-raised, 3-bet, 4-bet pots)
- **Streets:** flop / turn / river
- Rows where the teacher failed to produce reasoning (`ok=false`) are removed.

See the source repo for the generation pipeline (`build_solver_sft_1m.py`,
`eval/generate_reasoning_traces.py`).
"""


def build_sharegpt(rec: dict) -> dict:
    scenario = rec["scenario"]
    reasoning = rec["reasoning"]
    gold = rec["gold_action"]
    human = f"{scenario}\n\n{_STUDENT_INSTRUCTION}"
    gpt = f"{reasoning}\n\n<action>{gold}</action>"
    return {
        "conversations": [
            {"from": "system", "value": _TEACHER_SYSTEM},
            {"from": "human", "value": human},
            {"from": "gpt", "value": gpt},
        ],
        "metadata": rec.get("metadata", {}),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()

    shards = sorted(args.in_dir.glob("shard_*_of_*.jsonl"))
    if not shards:
        raise SystemExit(f"no shards under {args.in_dir}")

    raw_dir = args.out_dir / "raw"
    sg_dir = args.out_dir / "sharegpt"
    raw_dir.mkdir(parents=True, exist_ok=True)
    sg_dir.mkdir(parents=True, exist_ok=True)

    n_in = n_out = n_dropped = n_bad = 0
    by_matchup: Counter = Counter()
    by_street: Counter = Counter()
    by_action: Counter = Counter()

    raw_path = raw_dir / "traces.jsonl"
    sg_path = sg_dir / "train.jsonl"

    with open(raw_path, "w") as raw_f, open(sg_path, "w") as sg_f:
        for shard in shards:
            with open(shard) as fin:
                for line in fin:
                    line = line.strip()
                    if not line:
                        continue
                    n_in += 1
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        n_bad += 1
                        continue
                    if not rec.get("ok", False):
                        n_dropped += 1
                        continue
                    if not rec.get("reasoning") or not rec.get("scenario"):
                        n_dropped += 1
                        continue
                    raw_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    sg_f.write(json.dumps(build_sharegpt(rec), ensure_ascii=False) + "\n")
                    n_out += 1
                    md = rec.get("metadata", {})
                    by_matchup[md.get("matchup", "?")] += 1
                    by_street[md.get("street", "?")] += 1
                    by_action[rec.get("gold_action", "?").split()[0]] += 1
            print(f"  done {shard.name}: cumulative out={n_out:,}", flush=True)

    (args.out_dir / "README.md").write_text(_README)

    print(f"\nin={n_in:,}  out={n_out:,}  dropped(ok=false/empty)={n_dropped:,}  "
          f"bad_json={n_bad:,}")
    print(f"by matchup: {dict(by_matchup)}")
    print(f"by street:  {dict(by_street)}")
    print(f"by action:  {dict(by_action.most_common())}")
    print(f"\nwrote:\n  {raw_path}\n  {sg_path}\n  {args.out_dir / 'README.md'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Convert local ShareGPT JSONL splits into a HF DatasetDict and push to the Hub.

Reads ``src/data/training_vN/{train,val,test}.jsonl`` (ShareGPT format
plus carried-through structured fields from ``prepare_training_data.py``)
and pushes a dataset repo with three splits, in one of three schemas:

  tabular (default) — flat columns for browsing / analysis:
        prompt      — plain string of the user turn
        response    — plain string of the assistant turn (e.g. "<action>fold</action>")
        street      — preflop|flop|turn|river
        position    — BB|SB (GTOW's seat)
        action      — raw action token (f / c / k / b<amount>)
        bet_amount  — float (chips), null when action is not a bet
        pot         — pre-action total pot (float, chips)
        board       — concatenated 2-char card codes ("2sQs6d"); empty preflop
        hole_cards  — GTOW's hole cards "Kh5c" if known at showdown, else null
      Reconstruct the chat-format `messages` list at training time from
      prompt + response + the constant system prompt (recorded in the
      dataset card).

  messages — messages-only column (use this for AutoTrain SFT configs).

  instruction-output — legacy two-column schema (instruction, output).

Usage:
    conda activate pokerLLM
    cd researcher-api-client
    hf auth login                   # one-time
    python scripts/push_hub_dataset.py --repo-id jevonmao/gtow-llama-sft-v3
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from datasets import Dataset, DatasetDict

_SCRIPT_DIR = Path(__file__).resolve().parent
_PROJECT_DIR = _SCRIPT_DIR.parent  # researcher-api-client/

_DEFAULT_DIR = _PROJECT_DIR / "src" / "data" / "training_v3"

_ROLE_MAP = {"system": "system", "human": "user", "gpt": "assistant"}

log = logging.getLogger("push_hub_dataset")


def _load_split(path: Path, fmt: str) -> Dataset:
    if not path.exists():
        sys.exit(f"missing split: {path}")
    rows: list[dict] = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            turns = rec["conversations"]
            instruction = next(t["value"] for t in turns if t["from"] == "human")
            output = next(t["value"] for t in turns if t["from"] == "gpt")

            if fmt == "messages":
                row = {"messages": [
                    {"role": _ROLE_MAP[t["from"]], "content": t["value"]}
                    for t in turns
                ]}
            elif fmt == "instruction-output":
                row = {"instruction": instruction, "output": output}
            else:  # "tabular" — flat columns for browsing / analysis.
                # The `messages` chat column is intentionally omitted; rebuild
                # it at training time from prompt + response + the constant
                # system prompt (recorded in the dataset card).
                action_full = rec.get("action") or ""
                row = {
                    "prompt": instruction,
                    "response": output,
                    "street": rec.get("street"),
                    "position": rec.get("position"),
                    "action": action_full,           # e.g. "b200", "f", "k"
                    "bet_amount": float(action_full[1:]) if action_full.startswith("b") else None,
                    "pot": rec.get("pot"),
                    "board": rec.get("board_cards") or "",
                    "hole_cards": rec.get("hole_cards"),  # only at showdown
                }
            rows.append(row)
    log.info("  %s: %d rows", path.name, len(rows))
    return Dataset.from_list(rows)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=_DEFAULT_DIR,
                   help="Directory containing {train,val,test}.jsonl.")
    p.add_argument("--repo-id", required=True,
                   help="Target dataset repo, e.g. jevonmao/gtow-llama-sft.")
    p.add_argument("--public", action="store_true",
                   help="Push as a public dataset (default: private).")
    p.add_argument("--format", choices=("instruction-output", "messages", "tabular"),
                   default="tabular",
                   help="Dataset schema. 'tabular' (default) emits prompt/"
                        "response + messages + structured columns (street, "
                        "position, action, pot, stacks, board, hole_cards) "
                        "for both training (use the `messages` column) and "
                        "analysis. 'messages' is messages-only (AutoTrain). "
                        "'instruction-output' is the legacy two-column schema.")
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    log.info("Loading splits from %s (format=%s) ...", args.data_dir, args.format)
    ds = DatasetDict({
        "train": _load_split(args.data_dir / "train.jsonl", args.format),
        "validation": _load_split(args.data_dir / "val.jsonl", args.format),
        "test": _load_split(args.data_dir / "test.jsonl", args.format),
    })

    log.info("Pushing to https://huggingface.co/datasets/%s (private=%s) ...",
             args.repo_id, not args.public)
    ds.push_to_hub(args.repo_id, private=not args.public)
    log.info("Done.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Re-parse and re-score existing eval result JSONL files in place.

Use after improving the action parser in `gto_dataset_eval_local_models.py` so saved runs
pick up the new parsing without re-running (expensive) model inference. For
each `<model>.jsonl` in the results dir, it re-derives pred_text / pred_type /
pred_amount / type_correct / dir_correct from the saved raw `generated` text,
rewrites the file, and rebuilds `summary.json`.

Usage:
    python eval/gto_dataset_eval_rescore.py [--results-dir eval/results]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gto_dataset_eval_local_models import (  # noqa: E402
    _compute_metrics,
    _direction,
    _extract_action_text,
    _parse_action,
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--results-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "results",
    )
    args = p.parse_args()

    summary_path = args.results_dir / "summary.json"
    summary: dict = {}
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)

    result_files = sorted(args.results_dir.glob("*.jsonl"))
    if not result_files:
        sys.exit(f"No .jsonl files in {args.results_dir}")

    for path in result_files:
        key = path.stem
        with open(path) as f:
            rows = [json.loads(line) for line in f if line.strip()]

        preds, golds, parsed_ok = [], [], []
        for r in rows:
            action_text = _extract_action_text(r.get("generated", "") or "")
            pred = _parse_action(action_text)
            gold = _parse_action(_extract_action_text(r.get("gold_raw", "") or ""))

            r["pred_text"]    = action_text
            r["pred_type"]    = pred.action_type
            r["pred_amount"]  = pred.amount
            r["type_correct"] = pred.action_type == gold.action_type
            r["dir_correct"]  = _direction(pred.action_type) == _direction(gold.action_type)

            preds.append(pred)
            golds.append(gold)
            parsed_ok.append(action_text is not None)

        with open(path, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

        metrics = _compute_metrics(preds, golds, parsed_ok)
        # Preserve provenance fields the metric pass doesn't produce.
        if key in summary:
            for field in ("model_id", "inference_s"):
                if field in summary[key]:
                    metrics[field] = summary[key][field]
        summary[key] = metrics
        print(f"  {key:<12}  type_acc {metrics['action_type_acc']*100:5.1f}%   "
              f"parse {metrics['parse_rate']*100:5.1f}%")

    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Rewrote {len(result_files)} file(s); summary.json updated.")


if __name__ == "__main__":
    main()

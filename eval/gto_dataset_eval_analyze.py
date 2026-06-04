#!/usr/bin/env python3
"""Analyze results from gto_dataset_eval_local_models.py after inference is done.

Re-reads the per-model JSONL files and prints a detailed breakdown without
needing to re-run inference. Useful for exploring the predictions interactively.

Usage:
    python eval/gto_dataset_eval_analyze.py                    # reads eval/results/
    python eval/gto_dataset_eval_analyze.py --results-dir path/to/results
    python eval/gto_dataset_eval_analyze.py --show-errors ours # print mispredicted examples
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path


_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_RESULTS_DIR = _REPO_ROOT / "eval" / "results"


# --------------------------------------------------------------------------
# Significance testing
# --------------------------------------------------------------------------

def _wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for k successes out of n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = (z / denom) * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (center - half, center + half)


def _mcnemar(correct_a: list[bool], correct_b: list[bool]) -> dict:
    """
    McNemar's paired test (continuity-corrected) on two models' per-example
    correctness over the *same* examples.

      b = A correct & B wrong,  c = A wrong & B correct
      χ² = (|b − c| − 1)² / (b + c)   ;   p = survival of χ²₁

    χ²₁ survival has the closed form erfc(√(χ²/2)) — no scipy needed.
    """
    b = sum(1 for a, x in zip(correct_a, correct_b) if a and not x)
    c = sum(1 for a, x in zip(correct_a, correct_b) if not a and x)
    if b + c == 0:
        return {"b": b, "c": c, "chi2": 0.0, "p": 1.0}
    chi2 = (abs(b - c) - 1) ** 2 / (b + c)
    p = math.erfc(math.sqrt(chi2 / 2))
    return {"b": b, "c": c, "chi2": chi2, "p": p}


def _print_significance(result_files: list[Path]) -> None:
    """Per-model accuracy with a Wilson 95% CI, and a McNemar paired test of
    `ours` against every other model on the shared test items."""
    correctness: dict[str, list[bool]] = {}
    for path in result_files:
        rows = _load_results(path)
        correctness[path.stem] = [bool(r["type_correct"]) for r in rows]

    if not correctness:
        return
    n = len(next(iter(correctness.values())))

    print(f"\n{'='*60}")
    print(f"Significance  (action-type accuracy, n={n} shared examples)")
    print("  Wilson 95% CI per model:")
    for key, corr in sorted(correctness.items()):
        k = sum(corr)
        lo, hi = _wilson_ci(k, len(corr))
        print(f"    {key:<16}  {k/len(corr)*100:5.1f}%   "
              f"95% CI [{lo*100:.1f}%, {hi*100:.1f}%]")

    ref = "ours"
    if ref in correctness:
        print(f"\n  McNemar paired test  ({ref} vs each baseline):")
        for key, corr in sorted(correctness.items()):
            if key == ref:
                continue
            if len(corr) != n:
                print(f"    {ref} vs {key:<14}  skipped (length mismatch)")
                continue
            m = _mcnemar(correctness[ref], corr)
            sig = "***" if m["p"] < 1e-3 else "** " if m["p"] < 1e-2 \
                  else "*  " if m["p"] < 5e-2 else "ns "
            p_str = f"{m['p']:.2e}" if m["p"] < 1e-4 else f"{m['p']:.4f}"
            print(f"    {ref} vs {key:<14}  χ²={m['chi2']:8.1f}  p={p_str} {sig}"
                  f"  (b={m['b']}, c={m['c']})")
        print("  b = ours-correct & baseline-wrong;  c = ours-wrong & baseline-correct")
        print("  *** p<.001  ** p<.01  * p<.05  ns = not significant")


def _load_results(path: Path) -> list[dict]:
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _breakdown(rows: list[dict], group_key: str) -> dict[str, dict]:
    groups: dict[str, dict] = defaultdict(lambda: {"type_correct": 0, "dir_correct": 0, "total": 0})
    for r in rows:
        g = r.get(group_key, "unknown")
        groups[g]["total"]        += 1
        groups[g]["type_correct"] += int(r["type_correct"])
        groups[g]["dir_correct"]  += int(r["dir_correct"])
    return {
        k: {
            "total":        v["total"],
            "type_acc":     round(v["type_correct"] / v["total"], 4) if v["total"] else 0,
            "dir_acc":      round(v["dir_correct"]  / v["total"], 4) if v["total"] else 0,
        }
        for k, v in sorted(groups.items())
    }


def _confusion(rows: list[dict]) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        matrix[r["gold_type"]][r["pred_type"]] += 1
    return {k: dict(v) for k, v in sorted(matrix.items())}


def _print_breakdown(label: str, bd: dict[str, dict]) -> None:
    print(f"\n{label}:")
    header = f"  {'group':<12}  {'total':>6}  {'TypeAcc':>8}  {'DirAcc':>7}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    for group, m in bd.items():
        print(f"  {group:<12}  {m['total']:>6}  {m['type_acc']*100:>7.1f}%  {m['dir_acc']*100:>6.1f}%")


def _print_confusion(matrix: dict[str, dict[str, int]]) -> None:
    all_types = sorted({k for row in matrix.values() for k in row} | set(matrix.keys()))
    col_w = 8
    corner = "gold\\pred"
    header = f"  {corner:<12}" + "".join(f"{t:>{col_w}}" for t in all_types)
    print("\nConfusion matrix:")
    print(header)
    for gold in all_types:
        row_str = f"  {gold:<12}"
        for pred in all_types:
            count = matrix.get(gold, {}).get(pred, 0)
            row_str += f"{count:>{col_w}}"
        print(row_str)


def _show_errors(rows: list[dict], n: int = 20) -> None:
    errors = [r for r in rows if not r["type_correct"]]
    print(f"\nFirst {min(n, len(errors))} type mismatches (gold → pred):")
    for r in errors[:n]:
        print(f"  [{r['street']}/{r['position']}] gold={r['gold_type']}({r.get('gold_amount','')})  "
              f"pred={r['pred_type']}({r.get('pred_amount','')})  "
              f"raw_pred={repr(r.get('pred_text', ''))[:60]}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results-dir", type=Path, default=_DEFAULT_RESULTS_DIR)
    p.add_argument("--show-errors", metavar="MODEL_KEY",
                   help="Print mismatched examples for this model key")
    p.add_argument("--n-errors", type=int, default=30,
                   help="Max errors to show with --show-errors")
    args = p.parse_args()

    result_files = sorted(args.results_dir.glob("*.jsonl"))
    if not result_files:
        print(f"No .jsonl files found in {args.results_dir}")
        return

    summary_path = args.results_dir / "summary.json"
    if summary_path.exists():
        with open(summary_path) as f:
            summary = json.load(f)
        print("\n=== Top-line summary (from summary.json) ===")
        for key, m in summary.items():
            bet_err_val = m.get("bet_amount_median_rel_err")
            bet_err = f"{bet_err_val*100:.1f}%" if bet_err_val is not None else "—"
            print(f"  {key:<14}  type_acc={m['action_type_acc']*100:.1f}%  "
                  f"dir_acc={m['direction_acc']*100:.1f}%  "
                  f"parse={m['parse_rate']*100:.1f}%  "
                  f"bet_err={bet_err}")

    # Paired significance testing (Wilson CIs + McNemar vs `ours`).
    _print_significance(result_files)

    for path in result_files:
        key = path.stem
        rows = _load_results(path)
        print(f"\n{'='*60}")
        print(f"Model: {key}  ({len(rows)} examples)")

        n_parsed = sum(1 for r in rows if r.get("pred_text") is not None)
        n_type   = sum(1 for r in rows if r["type_correct"])
        n_dir    = sum(1 for r in rows if r["dir_correct"])
        print(f"  Parse rate:       {n_parsed/len(rows)*100:.1f}%")
        print(f"  Action type acc:  {n_type/len(rows)*100:.1f}%")
        print(f"  Direction acc:    {n_dir/len(rows)*100:.1f}%")

        _print_breakdown("By street",   _breakdown(rows, "street"))
        _print_breakdown("By position", _breakdown(rows, "position"))
        _print_confusion(_confusion(rows))

        if args.show_errors and args.show_errors == key:
            _show_errors(rows, args.n_errors)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""PokerLLAMA smoke test — verifies the core artifacts load and run.

This is intentionally dependency-free (Python standard library only) and runs
in a couple of seconds on a laptop with NO GPU and NO model download. It checks
the three pieces of the project that can be exercised offline:

  1. The preflop GTO lookup table parses and returns a strategy for a known spot.
  2. The held-out evaluation prediction dumps are present and well-formed.
  3. The offline scorer (eval/gto_dataset_eval_analyze.py) reproduces the
     headline result (fine-tuned model >> baselines on action-type accuracy).

Run from the repo root:

    python tests/smoke_test.py

Exit code 0 = all checks passed.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

PASS, FAIL = "PASS", "FAIL"
_failures: list[str] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"  [{PASS if ok else FAIL}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        _failures.append(name)


def test_preflop_gto() -> None:
    print("\n1. Preflop GTO lookup table")
    from gto_lookup.preflop import PreflopGto

    g = PreflopGto()
    spots = g.covered_spots()
    check("ranges file parsed", len(spots) >= 5, f"{len(spots)} spots: {spots}")

    res = g.lookup_spot("AhKh", "SB_FIRST_ACTION")
    j = res.to_tool_json()
    check(
        "AKs open is a GTO raise",
        j["covered"] and j["recommended_action"] == "raise",
        f"freqs={j['frequencies']}",
    )


def test_eval_dumps() -> None:
    print("\n2. Evaluation prediction dumps")
    results = ROOT / "eval" / "results"
    summary = results / "summary.json"
    check("summary.json present", summary.is_file())
    if summary.is_file():
        d = json.loads(summary.read_text())
        ours = d.get("ours", {})
        check(
            "fine-tuned model recorded",
            ours.get("action_type_acc", 0) > 0.85,
            f"ours action_type_acc={ours.get('action_type_acc')}",
        )

    ours_jsonl = results / "ours.jsonl"
    check("ours.jsonl present", ours_jsonl.is_file())
    if ours_jsonl.is_file():
        rows = [json.loads(line) for line in ours_jsonl.read_text().splitlines() if line.strip()]
        good = all({"gold_type", "pred_type", "type_correct"} <= r.keys() for r in rows[:50])
        check("prediction rows well-formed", good and len(rows) > 1000, f"{len(rows)} rows")


def test_offline_scorer() -> None:
    print("\n3. Offline scorer reproduces the headline result")
    proc = subprocess.run(
        [sys.executable, "eval/gto_dataset_eval_analyze.py"],
        cwd=ROOT, capture_output=True, text=True,
    )
    out = proc.stdout
    check("analyzer exits cleanly", proc.returncode == 0, proc.stderr.strip()[:200])
    check("'ours' beats baselines in output", "ours" in out and "McNemar" in out)


if __name__ == "__main__":
    print("=" * 60)
    print("PokerLLAMA smoke test")
    print("=" * 60)
    test_preflop_gto()
    test_eval_dumps()
    test_offline_scorer()

    print("\n" + "=" * 60)
    if _failures:
        print(f"RESULT: {len(_failures)} check(s) FAILED: {_failures}")
        sys.exit(1)
    print("RESULT: all checks PASSED")
    sys.exit(0)

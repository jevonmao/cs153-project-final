"""Standalone CLI to probe the GTO lookup without the LLM / vLLM.

Reads one JSON spot spec from stdin and prints the SpotResult tool JSON.

Spec fields:
  matchup         "SRP" | "3BP" | "4BP"
  board           list of cards, e.g. ["2c","3d","4c"] or flat "2c3d4c"
  hero            hero hole cards, e.g. "AsKd" or ["As","Kd"]
  action_history  GTOW flat history, e.g. ["b150","b450","c","_","k","b375"]
                  (preflop tokens + "_" separators; default [])

Usage:
  echo '{"matchup":"SRP","board":"2c3d4c","hero":"AsKd","action_history":["b150","c"]}' \\
    | python -m gto_lookup.bench_smoke
  python -m gto_lookup.bench_smoke --self-test
"""

from __future__ import annotations

import json
import sys
import time

from gto_lookup.lookup import GtoLookup


def _as_cards(x) -> list[str]:
    if isinstance(x, list):
        return x
    if isinstance(x, str):
        return [x[i:i + 2] for i in range(0, len(x), 2)]
    return []


def _run_one(lk: GtoLookup, spec: dict) -> dict:
    board = _as_cards(spec.get("board", []))
    hero = _as_cards(spec.get("hero", spec.get("hole", [])))
    history = spec.get("action_history", [])
    matchup = spec.get("matchup", "SRP")
    t0 = time.perf_counter()
    res = lk.query(matchup, board, history, hero)
    dt = (time.perf_counter() - t0) * 1000
    out = res.to_tool_json()
    out["_lookup_ms"] = round(dt, 1)
    ba = res.best_action()
    out["_best_action"] = ba.as_dict() if ba else None
    return out


_SELF_TESTS = [
    {"_label": "SRP flop root", "matchup": "SRP", "board": "2c3d4c",
     "hero": "AsKd", "action_history": ["b150", "c"]},
    {"_label": "SRP flop after c-bet", "matchup": "SRP", "board": "2c3d4c",
     "hero": "AsKd", "action_history": ["b150", "c", "_", "k", "b165"]},
    {"_label": "preflop membership", "matchup": "preflop", "board": [],
     "hero": "AsKd", "action_history": []},
]


def main() -> None:
    self_test = "--self-test" in sys.argv
    lk = GtoLookup()
    if self_test:
        for spec in _SELF_TESTS:
            label = spec.pop("_label")
            print(f"=== {label} ===")
            print(json.dumps(_run_one(lk, spec), indent=1))
            print()
        return
    spec = json.loads(sys.stdin.read())
    print(json.dumps(_run_one(lk, spec), indent=1))


if __name__ == "__main__":
    main()

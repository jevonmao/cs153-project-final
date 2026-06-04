"""Filesystem index over the solve database.

Maps `(matchup, canonical_board_key) -> .jsonl.zst path`. Built once by
scanning the three matchup dirs; pickled so subsequent runs warm-start in
~1 s instead of re-walking ~7 k files.
"""

from __future__ import annotations

import pickle
import time
from pathlib import Path

_MATCHUPS = ("SRP", "3BP", "4BP")
_INDEX_PKL = Path(__file__).resolve().parent / ".index.pkl"


def _scan(root: Path) -> dict[tuple[str, str], str]:
    """Walk root/{SRP,3BP,4BP}; return {(matchup, board_key): abspath}."""
    index: dict[tuple[str, str], str] = {}
    for matchup in _MATCHUPS:
        mdir = root / matchup
        if not mdir.is_dir():
            continue
        for f in mdir.iterdir():
            name = f.name
            if not name.endswith(".jsonl.zst"):
                continue
            # `0050_2c3d4c.jsonl.zst` -> board_key `2c3d4c`
            stem = name[: -len(".jsonl.zst")]
            _, _, board = stem.partition("_")
            if board:
                index[(matchup, board)] = str(f)
    return index


def load_index(root: str | Path, *, rebuild: bool = False) -> dict[tuple[str, str], str]:
    """Return the (matchup, board_key) -> path index, building + caching if needed.

    The pickle is invalidated if `root` differs from the cached root.
    """
    root = Path(root)
    if not rebuild and _INDEX_PKL.exists():
        try:
            with _INDEX_PKL.open("rb") as fh:
                cached = pickle.load(fh)
            if cached.get("root") == str(root):
                return cached["index"]
        except Exception:
            pass  # fall through to rebuild

    t0 = time.perf_counter()
    index = _scan(root)
    with _INDEX_PKL.open("wb") as fh:
        pickle.dump({"root": str(root), "index": index}, fh)
    dt = time.perf_counter() - t0
    by_matchup: dict[str, int] = {}
    for (m, _b) in index:
        by_matchup[m] = by_matchup.get(m, 0) + 1
    print(f"[gto_lookup.index] scanned {len(index)} files in {dt:.1f}s {by_matchup}")
    return index


if __name__ == "__main__":
    import os
    import sys

    root = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("SOLVES_COMBO_ROOT", "solves_combo")
    idx = load_index(root, rebuild=True)
    print(f"index entries: {len(idx)}")

#!/usr/bin/env python3
"""Rewrite an *already-collected* ``gtow_examples.jsonl`` so ``total_pot`` and
``stacks`` reflect the PRE-action snapshot at the moment GTOW had to decide.

This is the legacy-data corrector. The root-cause fix lives in
``src/spot_state.py`` and is now ALSO applied inside ``collect_data.py`` at
generation time, so freshly-collected data needs no post-processing. Use this
script only to repair data collected before that fix.

WHY
---
``collect_data.py`` historically recorded ``state_after``/post-action
``total_pot`` and ``stacks`` for every GTOW decision. That snapshot encodes
the action GTOW was about to take, leaking the label — the model memorizes
``(pot, stack) -> action`` and ignores hole cards. See the project memory
note ``finetune-post-action-state-leakage``.

Naming convention (see ``src/data/README.md``): a raw collection is
``gtow_examples_vN_uncorrected.jsonl``; this script writes the corrected
``gtow_examples_vN.jsonl`` that ``prepare_training_data.py`` consumes.

USAGE
-----
    cd researcher-api-client
    python scripts/fix_post_action_drift.py \\
        --input src/data/gtow_examples_v3_uncorrected.jsonl \\
        --output src/data/gtow_examples_v3.jsonl

then point ``prepare_training_data.py --input`` at the corrected file.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Reuse the single source of truth for the PRE-action rollback.
_SRC = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(_SRC))

from spot_state import to_pre_action_state  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=Path("src/data/gtow_examples_v3_uncorrected.jsonl"))
    ap.add_argument("--output", type=Path, default=Path("src/data/gtow_examples_v3.jsonl"))
    args = ap.parse_args()

    if not args.input.exists():
        sys.exit(f"missing input: {args.input}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    n_in = n_out = n_err = 0
    n_changed_pot = n_changed_stack = 0

    with open(args.input) as f_in, open(args.output, "w") as f_out:
        for line in f_in:
            line = line.strip()
            if not line:
                continue
            n_in += 1
            try:
                rec = json.loads(line)
                fixed = to_pre_action_state(rec)
            except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
                n_err += 1
                if n_err <= 5:
                    print(f"[warn] record {n_in}: {exc}", file=sys.stderr)
                continue
            if fixed["total_pot"] != rec.get("total_pot"):
                n_changed_pot += 1
            if fixed["stacks"][fixed["gtow_position"]] != rec["stacks"][rec["gtow_position"]]:
                n_changed_stack += 1
            f_out.write(json.dumps(fixed) + "\n")
            n_out += 1

    print(f"in={n_in:,}  out={n_out:,}  errors={n_err:,}")
    print(f"changed_pot={n_changed_pot:,}  changed_stack={n_changed_stack:,}")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()

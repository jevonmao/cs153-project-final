#!/usr/bin/env python3
"""Build the SFT mix v1 corpus (streaming, memory-efficient).

Slices:
    A_cot    — gtow v5 CoT train             (training_v5_cot/train.jsonl)
    A_direct — gtow v5 action-only train     (training_v5/train.jsonl)
    B_cot    — solver v3 partial CoT (filtered + assembled)
    B_direct — same prompts as B_cot, gpt turn stripped to <action>X</action>

System-prompt mode markers:
    direct: <canonical system prompt> (unchanged)
    cot:    <canonical> + " Reason explicitly … <action>..</action>."

Memory plan: stream each source line by line and write normalized records
to a single intermediate file, recording each record's byte offset.
Shuffle the offsets in memory (~16 B / record) with a seeded RNG, then
emit the final train.jsonl by seeking. Peak resident memory ≈ 10 MB for
600 k records, no matter how large the underlying text is.

Run on the SVL cluster (where source files live):

    cd /vision/u/jevon/cs153-project
    python scripts/build_sft_mix.py \\
        --a-cot     researcher-api-client/src/data/training_v5_cot/train.jsonl \\
        --a-direct  researcher-api-client/src/data/training_v5/train.jsonl \\
        --b-cot     researcher-api-client/src/data/training_v3_solver_cot/train.jsonl \\
        --val       researcher-api-client/src/data/training_v5/val.jsonl \\
        --out-dir   /vision/u/jevon/cs153-project/data/sft_mix_v1
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

_COT_SUFFIX = (
    "\n\nReason explicitly about the spot before answering; produce your "
    "final move inside <action>...</action>."
)

_ACTION_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.IGNORECASE | re.DOTALL)


def _normalize(rec: dict, mode: str, source: str) -> dict | None:
    """Apply mode marker to system turn; for mode=direct strip the gpt turn
    down to just `<action>X</action>` if it contained reasoning. Returns
    a normalized ShareGPT record or None if malformed.
    """
    convs = rec.get("conversations")
    if not convs or len(convs) < 3:
        return None
    by_role = {c["from"]: i for i, c in enumerate(convs)}
    if not {"system", "human", "gpt"}.issubset(by_role):
        return None
    sys_i, gpt_i = by_role["system"], by_role["gpt"]

    if mode == "cot":
        sys_text = convs[sys_i]["value"]
        if _COT_SUFFIX.strip() not in sys_text:
            convs[sys_i] = {**convs[sys_i], "value": sys_text + _COT_SUFFIX}

    if mode == "direct":
        gpt_text = convs[gpt_i]["value"]
        m = _ACTION_RE.search(gpt_text)
        if not m:
            return None
        convs[gpt_i] = {**convs[gpt_i], "value": f"<action>{m.group(1).strip()}</action>"}

    return {
        **rec,
        "conversations": convs,
        "_mode": mode,
        "_source": source,
    }


def _stream_normalize_to(path_in: Path, mode: str, source: str,
                         out_fh, offsets: list[tuple[int, int]],
                         counters: Counter, drops: Counter) -> None:
    """Read path_in line by line; for each record, normalize and write to
    out_fh; record (start_offset, byte_length) into offsets.
    """
    with open(path_in) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                drops[f"json:{source}"] += 1
                continue
            n = _normalize(rec, mode, source)
            if n is None:
                drops[f"malformed:{source}"] += 1
                continue
            payload = json.dumps(n) + "\n"
            offset = out_fh.tell()
            data = payload.encode("utf-8")
            out_fh.write(data)
            offsets.append((offset, len(data)))
            counters[source] += 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a-cot",    required=True, type=Path)
    ap.add_argument("--a-direct", required=True, type=Path)
    ap.add_argument("--b-cot",    required=True, type=Path)
    ap.add_argument("--val",      required=True, type=Path)
    ap.add_argument("--out-dir",  required=True, type=Path)
    ap.add_argument("--seed", type=int, default=17)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Single intermediate file (binary mode for accurate byte offsets).
    tmp_path = args.out_dir / ".mix_intermediate.jsonl"
    offsets: list[tuple[int, int]] = []
    counters: Counter = Counter()
    drops: Counter = Counter()

    print(f"writing intermediate to {tmp_path}", file=sys.stderr)
    with open(tmp_path, "wb") as f_out:
        print("  streaming A_cot...", file=sys.stderr)
        _stream_normalize_to(args.a_cot, "cot", "A_cot", f_out, offsets, counters, drops)
        print(f"    {counters['A_cot']} records written", file=sys.stderr)

        print("  streaming A_direct...", file=sys.stderr)
        _stream_normalize_to(args.a_direct, "direct", "A_direct", f_out, offsets, counters, drops)
        print(f"    {counters['A_direct']} records written", file=sys.stderr)

        print("  streaming B_cot...", file=sys.stderr)
        _stream_normalize_to(args.b_cot, "cot", "B_cot", f_out, offsets, counters, drops)
        print(f"    {counters['B_cot']} records written", file=sys.stderr)

        # B_direct: stream B_cot source again, but normalize to direct.
        print("  streaming B_direct (B_cot prompts, action-only)...", file=sys.stderr)
        _stream_normalize_to(args.b_cot, "direct", "B_direct", f_out, offsets, counters, drops)
        print(f"    {counters['B_direct']} records written", file=sys.stderr)

    total = len(offsets)
    print(f"\ntotal records: {total}", file=sys.stderr)
    if drops:
        print("drops:", file=sys.stderr)
        for k, v in drops.most_common():
            print(f"  {v:6d}  {k}", file=sys.stderr)
    print("slice counts:", file=sys.stderr)
    for k, v in counters.most_common():
        print(f"  {k:10s} {v:8d}", file=sys.stderr)

    print(f"\nshuffling {total} offsets with seed={args.seed}...", file=sys.stderr)
    rng = random.Random(args.seed)
    rng.shuffle(offsets)

    train_out = args.out_dir / "train.jsonl"
    print(f"writing {train_out} by seeking on intermediate...", file=sys.stderr)
    with open(tmp_path, "rb") as f_in, open(train_out, "wb") as f_final:
        for i, (offset, length) in enumerate(offsets):
            f_in.seek(offset)
            data = f_in.read(length)
            f_final.write(data)
            if (i + 1) % 100000 == 0:
                print(f"  wrote {i+1}/{total}", file=sys.stderr)

    print(f"removing intermediate {tmp_path}", file=sys.stderr)
    os.remove(tmp_path)

    val_out = args.out_dir / "val.jsonl"
    print(f"copying {args.val} -> {val_out}...", file=sys.stderr)
    shutil.copy(args.val, val_out)

    train_lines = sum(1 for _ in open(train_out))
    val_lines = sum(1 for _ in open(val_out))
    stats = {
        "seed": args.seed,
        "slice_counts": dict(counters),
        "drops": dict(drops),
        "total_train": train_lines,
        "val_records": val_lines,
    }
    with open(args.out_dir / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nwrote {args.out_dir / 'stats.json'}", file=sys.stderr)
    print(json.dumps(stats, indent=2), file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

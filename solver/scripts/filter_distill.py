"""Filter a teacher-distill jsonl to a clean training set.

Drops:
  - rows with an `error` field
  - rows whose response contains multiple <action>...</action> tags (teacher
    deliberated to one answer in <think> then re-tagged the GT outside;
    a contradiction signal)
  - rows where the final (last) <action> tag disagrees with ground_truth_action

The script is self-contained — it re-parses each response with the corrected
last-action regex, so it cleans up output from the original parser bug too.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

ACTION_RE = re.compile(r"<action>\s*([^<]+?)\s*</action>", re.IGNORECASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--keep-mismatches", action="store_true",
                    help="Don't drop teacher!=GT rows (still drops contradictions and errors).")
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    n = {"total": 0, "error": 0, "multi_tag": 0, "no_tag": 0,
         "mismatch": 0, "kept": 0}

    with args.input.open() as fin, args.output.open("w") as fout:
        for line in fin:
            r = json.loads(line)
            n["total"] += 1

            if "error" in r:
                n["error"] += 1
                continue

            resp = r.get("response", "")
            tags = ACTION_RE.findall(resp)
            gt = r.get("ground_truth_action")

            if not tags:
                n["no_tag"] += 1
                continue
            if len(tags) > 1:
                n["multi_tag"] += 1
                continue

            final = tags[-1].strip()
            if final != gt:
                n["mismatch"] += 1
                if not args.keep_mismatches:
                    continue

            # Re-emit with corrected match flag, drop debugging fields
            clean = {
                "prompt": r["prompt"],
                "response": resp,
                "metadata": {
                    **(r.get("metadata", {}) or {}),
                    "teacher_action": final,
                    "ground_truth_action": gt,
                    "match": final == gt,
                },
            }
            fout.write(json.dumps(clean, ensure_ascii=False) + "\n")
            n["kept"] += 1

    print(f"input rows         : {n['total']}")
    print(f"  errors           : {n['error']}")
    print(f"  no <action> tag  : {n['no_tag']}")
    print(f"  multiple tags    : {n['multi_tag']}  (deliberation/contradiction)")
    print(f"  teacher!=GT      : {n['mismatch']}  ({'dropped' if not args.keep_mismatches else 'kept'})")
    print(f"  kept             : {n['kept']}  ({100*n['kept']/max(n['total'],1):.1f}%)")


if __name__ == "__main__":
    main()

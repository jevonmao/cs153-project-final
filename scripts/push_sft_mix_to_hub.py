#!/usr/bin/env python3
"""Push data/sft_mix_v1/{train,val}.jsonl + stats.json to a private HF Hub
dataset repo so the omniverse training node can pull them via `hf download`.

The omniverse cluster has no SSH access — code/data move via git + HF Hub.

Usage:
    hf auth login   # one-time
    python scripts/push_sft_mix_to_hub.py \\
        --src-dir /vision/u/jevon/cs153-project/data/sft_mix_v1 \\
        --repo-id jevonmao/poker-sft-mix-v1
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi, create_repo


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-dir", required=True, type=Path)
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--private", action="store_true", default=True)
    args = ap.parse_args()

    api = HfApi()
    create_repo(args.repo_id, repo_type="dataset", private=args.private, exist_ok=True)

    for fname in ("train.jsonl", "val.jsonl", "stats.json"):
        path = args.src_dir / fname
        if not path.exists():
            print(f"missing {path} — skip", file=sys.stderr)
            continue
        size_mb = path.stat().st_size / 1e6
        print(f"uploading {fname} ({size_mb:.1f} MB) -> {args.repo_id}", file=sys.stderr)
        api.upload_file(
            path_or_fileobj=str(path),
            path_in_repo=fname,
            repo_id=args.repo_id,
            repo_type="dataset",
        )

    print(f"\ndone — https://huggingface.co/datasets/{args.repo_id}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

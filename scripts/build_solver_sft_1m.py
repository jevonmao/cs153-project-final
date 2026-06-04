#!/usr/bin/env python3
"""Generate a large action_sft.jsonl from raw postflop-solver outputs.

Source corpus (on the cluster):
    /vision/u/jevon/postflop-solver/solves/{SRP,3BP,4BP}/<NNNN>_<flop>.jsonl.zst

Defaults produce 1M rows with:
  * Matchup split 75:15:10 (SRP:3BP:4BP) — mirrors real-game frequency
  * Street split 1:1:2 (flop:turn:river) — river gets double weight to address
    the known river-accuracy weakness in fine-tuned models
  * Aggressive-node boost (default 4×): nodes where the solver plays bet/raise/
    allin ≥20% of the time are oversampled to fight call/fold dominance
  * Mixed-node boost (default 3×): unchanged from v1, overlaps with aggressive
    but also captures indifferent check/call spots
  * min_action_freq filter: rows where the sampled action has solver frequency
    < 0.15 are dropped (low-signal, noisy labels)
  * bet_size_class tag in metadata: small/medium/large/overbet/allin (enables
    downstream curriculum filtering without regenerating)

Schema (output JSONL):
    {"prompt": str, "response": "<action>...</action>", "metadata": {
        matchup, street, board, to_act, hero_hand, action_freq, bet_size_class}}

Usage (on cluster):
    pip install zstandard orjson   # orjson optional but ~5-10x faster
    python build_solver_sft_1m.py \\
        --solves-dir /vision/u/jevon/postflop-solver/solves \\
        --out /vision/u/jevon/postflop-solver/data/dataset_1m_v2/action_sft.jsonl \\
        --target-rows 1000000 \\
        --seed 42
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterator

import zstandard as zstd

try:
    import orjson
    def _loads(b: bytes) -> dict:
        return orjson.loads(b)
except ImportError:
    def _loads(b: bytes) -> dict:
        return json.loads(b)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_BB = 100

_PREFLOP_SUMMARY = {
    "SRP": "Before the flop, SB raised, BB called.",
    "3BP": "Before the flop, SB raised, BB raised, SB called.",
    "4BP": "Before the flop, SB raised, BB raised, SB raised, BB called.",
}

_RANK_NAMES = {
    "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six",
    "7": "Seven", "8": "Eight", "9": "Nine", "T": "Ten",
    "J": "Jack", "Q": "Queen", "K": "King", "A": "Ace",
}
_SUIT_NAMES = {"c": "Club", "d": "Diamond", "h": "Heart", "s": "Spade"}


def card_eng(card: str) -> str:
    return f"{_RANK_NAMES[card[0].upper()]} of {_SUIT_NAMES[card[1].lower()]}"


def fmt_chips(n: int) -> str:
    return f"{int(n)}"


def fmt_action(action: str) -> str:
    if action in ("check", "call", "fold"):
        return action
    m = re.match(r"bet_(\d+)$", action)
    if m:
        return f"bet {m.group(1)}"
    m = re.match(r"raise_to_(\d+)$", action)
    if m:
        return f"raise {m.group(1)}"
    m = re.match(r"allin_(\d+)$", action)
    if m:
        return f"all-in {m.group(1)}"
    return action


def fmt_action_phrase(actor: str, action: str) -> str:
    if action == "check":
        return f"{actor} checked"
    if action == "call":
        return f"{actor} called"
    if action == "fold":
        return f"{actor} folded"
    m = re.match(r"bet_(\d+)$", action)
    if m:
        return f"{actor} bet {m.group(1)} chips"
    m = re.match(r"raise_to_(\d+)$", action)
    if m:
        return f"{actor} raised to {m.group(1)} chips"
    m = re.match(r"allin_(\d+)$", action)
    if m:
        return f"{actor} went all-in ({m.group(1)} chips)"
    return f"{actor} {action}"


# ---------------------------------------------------------------------------
# Node classification helpers
# ---------------------------------------------------------------------------

def _is_mixed(prob_list: list[float], threshold: float = 0.95) -> bool:
    return max(prob_list) < threshold if prob_list else False


def _is_aggressive_node(actions: list[str], range_strategy: list[float],
                        threshold: float = 0.2) -> bool:
    """True if any bet/raise/allin has range-level frequency >= threshold."""
    for i, a in enumerate(actions):
        if i >= len(range_strategy):
            break
        if (a.startswith("bet_") or a.startswith("raise_to_") or a.startswith("allin_")):
            if range_strategy[i] >= threshold:
                return True
    return False


def _bet_size_class(action: str, pot: int) -> str:
    """Classify a bet/raise/allin by size relative to pot."""
    if action.startswith("allin_"):
        return "allin"
    m = re.match(r"(?:bet|raise_to)_(\d+)$", action)
    if not m:
        return "none"
    pct = int(m.group(1)) / max(pot, 1)
    if pct <= 0.33:
        return "small"
    if pct <= 0.75:
        return "medium"
    if pct <= 1.5:
        return "large"
    return "overbet"


# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

def render_postflop_narrative(history: list[str], board: list[str],
                              oop_first: str, ip_first: str) -> str:
    streets: list[list[str]] = [[]]
    for tok in history:
        if tok.startswith("deal_"):
            streets.append([])
        else:
            streets[-1].append(tok)

    street_names = ["flop", "turn", "river"]
    street_boards = [board[:3], board[:4], board[:5]]
    sentences: list[str] = []

    for s_idx, st_actions in enumerate(streets):
        if s_idx >= len(street_names):
            break
        street_name = street_names[s_idx]
        cards = street_boards[s_idx]
        if s_idx == 0:
            new_str = ", ".join(card_eng(c) for c in cards)
        else:
            new_str = card_eng(cards[-1])
        header = f"The {street_name} comes {new_str}"

        if not st_actions:
            sentences.append(header + ".")
            continue

        phrases = []
        actor = "BB"
        for act in st_actions:
            phrases.append(fmt_action_phrase(actor, act))
            actor = "SB" if actor == "BB" else "BB"

        sentences.append(header + ", then " + ", ".join(phrases) + ".")

    return "\n".join(sentences)


def _range_advantage_line(ra: str, oop_eq: float, ip_eq: float) -> str:
    if ra == "EVEN":
        return (f"Range advantage: Neither player has a clear range advantage "
                f"(OOP range_eq={oop_eq:.3f}, IP range_eq={ip_eq:.3f})")
    if ra == "OOP":
        return (f"Range advantage: OOP (BB) has range advantage "
                f"(OOP range_eq={oop_eq:.3f}, IP range_eq={ip_eq:.3f})")
    return (f"Range advantage: IP (SB) has range advantage "
            f"(OOP range_eq={oop_eq:.3f}, IP range_eq={ip_eq:.3f})")


def _nut_advantage_line(na: str) -> str:
    if na == "EVEN":
        return "Nut advantage: Neither player has a clear nut advantage"
    if na == "OOP":
        return "Nut advantage: OOP (BB) has nut advantage"
    return "Nut advantage: IP (SB) has nut advantage"


def _range_stats_line(actor_label: str, stats: dict) -> str:
    return (f"{actor_label} range: {stats['nut']*100:.1f}% nut / "
            f"{stats['strong']*100:.1f}% strong / "
            f"{stats['marginal']*100:.1f}% marginal / "
            f"{stats['air']*100:.1f}% air")


def build_prompt(*, matchup, board, history, to_act, pot, hero_stack,
                 actions, oop_stats, ip_stats, range_advantage, nut_advantage,
                 hero_hand, hero_equity, hero_ev) -> str:
    pos = "SB" if to_act == "I" else "BB"
    hole = f"[{card_eng(hero_hand[:2])} and {card_eng(hero_hand[2:])}]"
    street = {3: "flop", 4: "turn", 5: "river"}[len(board)]
    pre = _PREFLOP_SUMMARY[matchup]
    postflop = render_postflop_narrative(history, board, oop_first="BB", ip_first="SB")
    legal_str = ", ".join(fmt_action(a) for a in actions)

    parts = [
        "You are a specialist in playing Heads Up No Limit Texas Holdem. "
        "The following will be a game scenario and you need to make the optimal decision.",
        "",
        "Here is a game summary:",
        "",
        "The small blind is 50 chips and the big blind is 100 chips. "
        "Everyone started with 20000 chips.",
        "The player positions involved in this game are BB, SB.",
        f"In this hand, your position is {pos}, and your holding is {hole}.",
        pre,
        postflop,
        "",
        "",
        f"Now it is your turn to make a move on the {street}.",
        f"To remind you, the current pot size is {fmt_chips(pot)} chips, "
        f"and your holding is {hole}.",
        f"Your current stack: {fmt_chips(hero_stack)} chips.",
        f"Legal actions: {legal_str}.",
        "",
        "GTO SOLVER CONTEXT:",
        f"Your equity: {hero_equity*100:.1f}%",
        f"Your EV: {int(round(hero_ev))} chips",
        _range_advantage_line(range_advantage, oop_stats["range_eq"], ip_stats["range_eq"]),
        _nut_advantage_line(nut_advantage),
        _range_stats_line("OOP", oop_stats),
        _range_stats_line("IP ", ip_stats),
        "",
        "Decide on an action based on the strength of your hand and the "
        "GTO solver context above. Do not explain your answer.",
        "Your optimal action is:",
    ]
    return "\n".join(parts)


# ---------------------------------------------------------------------------
# Per-file sampler
# ---------------------------------------------------------------------------

# Estimated decision nodes per street per file — used to set acceptance probs
# so each street's quota is hit roughly on the first pass.
_NODES_PER_STREET_PER_FILE = {
    "SRP": {"flop":  30, "turn": 1400, "river": 27400},
    "3BP": {"flop":  20, "turn":  600, "river": 11700},
    "4BP": {"flop":  10, "turn":  200, "river":  3900},
}


def _flop_bucket(path: Path, mod: int) -> int:
    """Assign a file to a bucket [0, mod) based on its flop string.

    Filename format: 0001_2c2d2h.jsonl.zst → flop key "2c2d2h".
    MD5-based so the distribution is uniform across all flop textures —
    specifically not biased by rank order (files are enumerated low→high rank).
    """
    name = path.name
    for _ in range(2):          # strip .zst then .jsonl
        name = name.rsplit(".", 1)[0]
    flop = name.split("_", 1)[1] if "_" in name else name
    digest = hashlib.md5(flop.encode()).hexdigest()
    return int(digest, 16) % mod


def _street_of_board(board: list[str]) -> str:
    n = len(board)
    if n == 3: return "flop"
    if n == 4: return "turn"
    return "river"


def _resolve_combo_strategy(combo_strategy, n_actions: int) -> list[float]:
    if isinstance(combo_strategy, int):
        out = [0.0] * n_actions
        out[combo_strategy] = 1.0
        return out
    return list(combo_strategy)


def iter_jsonl_zst(path: Path) -> Iterator[dict]:
    with open(path, "rb") as fh:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            buf = b""
            while True:
                chunk = reader.read(1 << 16)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    if line:
                        yield _loads(line)
            if buf:
                yield _loads(buf)


def sample_from_file(
    file_path: Path,
    matchup: str,
    rng: random.Random,
    target_rows: int,
    *,
    street_quotas: dict[str, int],       # {"flop": N, "turn": N, "river": N}
    mixed_node_boost: float = 3.0,
    aggressive_node_boost: float = 4.0,
    mixed_combo_boost: float = 3.0,
    combos_per_node: int = 6,
    min_action_freq: float = 0.15,
) -> Iterator[dict]:
    """Stream one solve file and yield up to target_rows (spot, combo) rows.

    Street quotas are independent caps per street (not equal thirds). Node
    acceptance probability is boosted for mixed-strategy nodes AND aggressive
    nodes (bet/raise/allin with range-level freq >= 0.2). Per-combo rows with
    sampled action frequency < min_action_freq are dropped.
    """
    per_street_estimates = _NODES_PER_STREET_PER_FILE.get(
        matchup, {"flop": 30, "turn": 700, "river": 14000})
    rows_per_street = {"flop": 0, "turn": 0, "river": 0}
    street_base_p = {
        st: min(1.0, street_quotas[st] / max(1, per_street_estimates[st] * combos_per_node))
        for st in ("flop", "turn", "river")
    }

    header = None
    rows_emitted = 0
    for rec in iter_jsonl_zst(file_path):
        if rows_emitted >= target_rows:
            break
        if header is None:
            if rec.get("type") != "header":
                return
            header = rec
            continue

        actions = rec.get("actions") or []
        if not actions:
            continue
        board = rec.get("board") or header["flop"]
        street = _street_of_board(board)
        if rows_per_street[street] >= street_quotas[street]:
            continue

        rs = rec.get("range_strategy") or []
        is_mixed = _is_mixed(rs, threshold=0.95)
        is_aggressive = _is_aggressive_node(actions, rs, threshold=0.2)

        boost = 1.0
        if is_mixed:
            boost = max(boost, mixed_node_boost)
        if is_aggressive:
            boost = max(boost, aggressive_node_boost)
        node_p = min(1.0, street_base_p[street] * boost)
        if rng.random() >= node_p:
            continue

        cd = rec.get("combo_data") or {}
        actor_code = rec.get("to_act")
        actor_side = "oop" if actor_code == "O" else "ip"
        actor_combos = header["combos_oop"] if actor_code == "O" else header["combos_ip"]

        side = cd.get(actor_side, {})
        idxs      = side.get("idx") or []
        eqs       = side.get("eq")  or []
        evs       = side.get("ev")  or []
        weights   = side.get("w")   or []
        strategies = cd.get("strategy") or []
        if not idxs or len(strategies) != len(idxs):
            continue

        n_actions = len(actions)
        pot = int(rec.get("pot", header["starting_pot"]))
        hero_stack = int(rec.get("eff_stack", header["effective_stack"]))
        oop_stats = rec.get("oop") or {}
        ip_stats  = rec.get("ip")  or {}
        range_advantage = rec.get("range_advantage", "EVEN")
        nut_advantage   = rec.get("nut_advantage", "EVEN")
        history = rec.get("history") or []

        # Per-combo weight: prefer mixed combos.
        combo_weights = []
        for i in range(len(idxs)):
            ps = _resolve_combo_strategy(strategies[i], n_actions)
            w = max(1e-6, weights[i] if i < len(weights) else 1.0)
            if _is_mixed(ps, threshold=0.95):
                w *= mixed_combo_boost
            combo_weights.append(w)
        if not any(combo_weights):
            continue

        n_pick = min(combos_per_node, len(idxs))
        picks = rng.choices(range(len(idxs)), weights=combo_weights, k=n_pick * 3)
        seen_local: set[int] = set()

        for local_i in picks:
            if len(seen_local) >= n_pick or rows_emitted >= target_rows:
                break
            if local_i in seen_local:
                continue
            seen_local.add(local_i)

            combo_idx_global = idxs[local_i]
            hero_hand  = actor_combos[combo_idx_global]
            hero_eq    = float(eqs[local_i] if local_i < len(eqs) else 0.0)
            hero_ev    = float(evs[local_i] if local_i < len(evs) else 0.0)
            strategy_ps = _resolve_combo_strategy(strategies[local_i], n_actions)
            total_p = sum(strategy_ps)
            if total_p <= 0:
                continue
            normed = [p / total_p for p in strategy_ps]
            chosen_idx = rng.choices(range(n_actions), weights=normed, k=1)[0]
            chosen_action = actions[chosen_idx]
            chosen_freq = float(normed[chosen_idx])

            # Drop low-confidence rows — noisy labels, mostly call/fold.
            if chosen_freq < min_action_freq:
                continue

            prompt = build_prompt(
                matchup=matchup, board=board, history=history,
                to_act=actor_code, pot=pot, hero_stack=hero_stack,
                actions=actions, oop_stats=oop_stats, ip_stats=ip_stats,
                range_advantage=range_advantage, nut_advantage=nut_advantage,
                hero_hand=hero_hand, hero_equity=hero_eq, hero_ev=hero_ev,
            )

            yield {
                "prompt": prompt,
                "response": f"<action>{fmt_action(chosen_action)}</action>",
                "metadata": {
                    "matchup": matchup,
                    "street": street,
                    "board": "".join(board),
                    "to_act": "SB" if actor_code == "I" else "BB",
                    "hero_hand": hero_hand,
                    "action_freq": round(chosen_freq, 3),
                    "bet_size_class": _bet_size_class(chosen_action, pot),
                },
            }
            rows_emitted += 1
            rows_per_street[street] += 1
            if rows_per_street[street] >= street_quotas[street]:
                break


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _worker_one_file(args_tuple) -> list[dict]:
    (file_path, matchup, target_per_file, street_quotas,
     combos_per_node, aggressive_node_boost, min_action_freq, seed) = args_tuple
    rng = random.Random(seed)
    try:
        return list(sample_from_file(
            Path(file_path), matchup, rng,
            target_rows=target_per_file,
            street_quotas=street_quotas,
            combos_per_node=combos_per_node,
            aggressive_node_boost=aggressive_node_boost,
            min_action_freq=min_action_freq,
        ))
    except Exception as exc:
        sys.stderr.write(f"[skip] {Path(file_path).name} ({matchup}): {exc}\n")
        return []


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def _parse_ratio(s: str) -> list[int]:
    return [int(x) for x in s.split(":")]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--solves-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--target-rows", type=int, default=1_000_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--matchups", default="SRP,3BP,4BP")
    ap.add_argument("--hash-mod", type=int, default=5,
                    help="Partition files into this many buckets by flop-string MD5 hash. "
                         "Default 5 → 20%% per bucket. Ensures every texture class is "
                         "proportionally represented in each partition (unlike index slicing, "
                         "which would bias by board rank since files are enumerated low→high). "
                         "Use 0 to disable partitioning.")
    ap.add_argument("--hash-keep", type=int, nargs="+", default=[0, 1, 2, 3],
                    help="Which bucket(s) to include. Default [0 1 2 3] = 80%% for SFT. "
                         "Use [4] for the 20%% DPO hold-out.")
    ap.add_argument("--matchup-weights", default="75:15:10",
                    help="Colon-separated integer weights for each matchup (default 75:15:10)")
    ap.add_argument("--street-weights", default="1:1:2",
                    help="flop:turn:river row weight (default 1:1:2, doubles river)")
    ap.add_argument("--aggressive-node-boost", type=float, default=4.0,
                    help="Acceptance probability multiplier for aggressive nodes (default 4.0)")
    ap.add_argument("--min-action-freq", type=float, default=0.15,
                    help="Drop rows where sampled action freq < this (default 0.15)")
    ap.add_argument("--combos-per-node", type=int, default=6)
    ap.add_argument("--workers", type=int,
                    default=max(2, os.cpu_count() // 2 if os.cpu_count() else 4))
    ap.add_argument("--progress-every", type=int, default=200)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)

    matchups = [m.strip() for m in args.matchups.split(",") if m.strip()]
    mw = _parse_ratio(args.matchup_weights)
    if len(mw) != len(matchups):
        ap.error(f"--matchup-weights has {len(mw)} entries but --matchups has {len(matchups)}")
    mw_total = sum(mw)
    per_matchup_target = {m: max(1, args.target_rows * w // mw_total)
                          for m, w in zip(matchups, mw)}

    sw = _parse_ratio(args.street_weights)
    if len(sw) != 3:
        ap.error("--street-weights must be exactly 3 values (flop:turn:river)")
    sw_total = sum(sw)

    print(f"target rows: {args.target_rows:,}")
    print(f"matchup split: {dict(zip(matchups, mw))} → "
          f"{dict((m, per_matchup_target[m]) for m in matchups)}")
    print(f"street weights: flop={sw[0]} turn={sw[1]} river={sw[2]}")
    print(f"aggressive_node_boost={args.aggressive_node_boost}  "
          f"min_action_freq={args.min_action_freq}")
    print(f"workers: {args.workers}")

    n_total = 0
    matchup_counts: Counter = Counter()
    street_counts: Counter = Counter()
    action_counts: Counter = Counter()
    bet_size_counts: Counter = Counter()

    with open(args.out, "w") as out_f:
        for matchup in matchups:
            m_dir = args.solves_dir / matchup
            files = sorted(m_dir.glob("*.jsonl.zst"))
            if not files:
                print(f"[warn] no solve files under {m_dir}")
                continue
            if args.hash_mod > 0:
                keep = set(args.hash_keep)
                files = [f for f in files if _flop_bucket(f, args.hash_mod) in keep]
                if not files:
                    print(f"[warn] hash filter (mod={args.hash_mod} keep={sorted(keep)}) "
                          f"matched 0 files for {matchup}")
                    continue
                print(f"  hash filter: mod={args.hash_mod} keep={sorted(keep)} "
                      f"→ {len(files)} files ({100*len(files)/1755:.0f}%)")

            m_target = per_matchup_target[matchup]
            target_per_file = max(1, m_target // len(files))

            # Per-file street quotas scaled by street weights.
            file_street_quotas = {
                "flop":  max(1, target_per_file * sw[0] // sw_total),
                "turn":  max(1, target_per_file * sw[1] // sw_total),
                "river": max(1, target_per_file * sw[2] // sw_total),
            }

            print(f"\n=== {matchup}: {len(files)} files, ~{target_per_file} rows/file "
                  f"(flop={file_street_quotas['flop']} "
                  f"turn={file_street_quotas['turn']} "
                  f"river={file_street_quotas['river']}) ===", flush=True)

            tasks = [
                (str(p), matchup, target_per_file, file_street_quotas,
                 args.combos_per_node, args.aggressive_node_boost,
                 args.min_action_freq,
                 args.seed + hash(matchup + p.name) % (1 << 31))
                for p in files
            ]

            emitted = 0
            completed = 0
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                for rows in pool.map(_worker_one_file, tasks, chunksize=4):
                    for row in rows:
                        out_f.write(json.dumps(row) + "\n")
                        n_total += 1
                        matchup_counts[row["metadata"]["matchup"]] += 1
                        street_counts[row["metadata"]["street"]] += 1
                        a = row["response"].split("<action>")[1].split("</action>")[0].split()[0]
                        action_counts[a] += 1
                        bet_size_counts[row["metadata"]["bet_size_class"]] += 1
                    emitted += len(rows)
                    completed += 1
                    if completed % args.progress_every == 0:
                        print(f"  [{matchup}] file {completed}/{len(files)}  "
                              f"rows so far: {emitted:,}", flush=True)
            print(f"  [{matchup}] DONE: {emitted:,} rows from {len(files)} files", flush=True)

    print(f"\nwrote {n_total:,} rows to {args.out}")
    print(f"by matchup: {dict(matchup_counts)}")
    print(f"by street:  {dict(street_counts)}")
    print(f"by action:  {dict(action_counts.most_common())}")
    print(f"by bet_size:{dict(bet_size_counts.most_common())}")


if __name__ == "__main__":
    main()

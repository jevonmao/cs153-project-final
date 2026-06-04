"""
Analyze GTO Wizard opponent betting patterns and sizings from HUNL200BB_v2_api.jsonl.

The action_history uses tokens like:
  b<N>  = bet/raise to N chips
  c     = call
  k     = check
  f     = fold
  _     = street separator (preflop/flop/turn/river)

We reconstruct each street for each hand, identify which player acted when,
and extract GTO Wizard's bets/raises with pot-relative sizing.
"""

import json
import sys
from collections import defaultdict
from pathlib import Path
import statistics

DATAFILE = Path(__file__).parent / "HUNL200BB_v2_api.jsonl"
BB = 100.0  # big blind chip value


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def streets_from_history(history: list[str]) -> list[list[str]]:
    """Split action_history on '_' separators into per-street action lists."""
    streets, cur = [], []
    for tok in history:
        if tok == "_":
            streets.append(cur)
            cur = []
        else:
            cur.append(tok)
    if cur:
        streets.append(cur)
    return streets


STREET_NAMES = ["preflop", "flop", "turn", "river"]


def parse_amount(tok: str) -> float:
    """Return chip amount from 'b<N>' token, or 0 for other tokens."""
    if tok.startswith("b"):
        return float(tok[1:])
    return 0.0


def reconstruct_hand(record: dict):
    """
    Replay a completed hand and yield events:
      (hand_id, street, action_idx, actor, token, bet_amount, pot_before_action)

    actor is 'GTO Wizard' or 'Stanford PokerLM'.
    Preflop: SB acts first (posts small blind effectively), then BB.
    Post-flop: BB acts first (out of position) then SB.

    In HUNL heads-up:
      - SB is the button and acts FIRST preflop, LAST postflop
      - BB acts LAST preflop, FIRST postflop
    """
    gs = record["game_state"]
    if not gs.get("is_hand_over"):
        return  # skip in-progress hands

    players = gs["players"]
    # Identify positions
    pos_map = {p["position"]: p["name"] for p in players}
    sb_name = pos_map.get("SB", "")
    bb_name = pos_map.get("BB", "")

    history = gs["action_history"]
    streets = streets_from_history(history)
    blinds = record["game"]["blinds"]  # [BB_amount, SB_amount]
    sb_blind = blinds[1]  # 50
    bb_blind = blinds[0]  # 100
    starting_stack = record["game"]["starting_stack"]  # 20000

    hand_id = record["hand_id"]

    for street_idx, actions in enumerate(streets):
        street_name = STREET_NAMES[street_idx] if street_idx < 4 else f"street{street_idx}"

        # --- Pot before this street ---
        if street_idx == 0:
            # Preflop: blinds already in pot
            pot = sb_blind + bb_blind  # 150
            # SB is first to act preflop (button)
            actor_order = [sb_name, bb_name]
            # track individual contributions to compute pot correctly
            # SB put in sb_blind, BB put in bb_blind
            last_bet_amount = bb_blind  # BB's blind counts as a bet
            contributions = {sb_name: sb_blind, bb_name: bb_blind}
        else:
            # Pot carried over; no need to recompute (we'll track it incrementally)
            # Actor order: BB first postflop
            actor_order = [bb_name, sb_name]
            contributions = {sb_name: 0.0, bb_name: 0.0}
            last_bet_amount = 0.0

        # We need to track pot carefully; easiest is to just track it as we go.
        # pot is already set from previous street end.
        if street_idx == 0:
            pot_before = pot  # 150 after blinds posted
        else:
            # pot continues from previous streets; we need to track across streets
            # We'll handle this by storing running_pot in the outer scope
            pass  # handled below

        # Use a simple action pointer
        actor_idx = 0  # index into actor_order (alternates, resets on raise)
        n = len(actions)
        i = 0

        # We need running pot across streets — handled by caller via generator send or closure.
        # Since we yield events, we need a different approach: just emit relative to pot at each step.
        yield street_idx, street_name, actions, actor_order, hand_id, pot_before if street_idx == 0 else None


def analyze(datafile: Path):
    with open(datafile) as f:
        records = [json.loads(line) for line in f if line.strip()]

    # -----------------------------------------------------------------------
    # Pass 1: For each completed hand, replay street-by-street and collect
    # GTO Wizard's bet/raise amounts relative to pot.
    # -----------------------------------------------------------------------
    gto_bets = defaultdict(list)    # street -> list of (bet_chips, pot_before)
    hero_bets = defaultdict(list)   # street -> list of (bet_chips, pot_before)

    # Frequency counts
    gto_action_counts = defaultdict(lambda: defaultdict(int))   # street -> action_type -> count
    hero_action_counts = defaultdict(lambda: defaultdict(int))

    completed = 0
    skipped = 0

    for record in records:
        gs = record["game_state"]
        if not gs.get("is_hand_over") or gs.get("winnings") is None:
            skipped += 1
            continue
        completed += 1

        players = gs["players"]
        pos_map = {p["position"]: p["name"] for p in players}
        sb_name = pos_map.get("SB", "")
        bb_name = pos_map.get("BB", "")

        gto_name = "GTO Wizard"
        hero_name = "Stanford PokerLM"

        history = gs["action_history"]
        streets = streets_from_history(history)
        blinds = record["game"]["blinds"]
        sb_blind, bb_blind = blinds[1], blinds[0]

        running_pot = 0.0
        stacks = {p["name"]: record["game"]["starting_stack"] for p in players}
        stacks[sb_name] -= sb_blind
        stacks[bb_name] -= bb_blind
        running_pot = sb_blind + bb_blind

        for street_idx, actions in enumerate(streets):
            street_name = STREET_NAMES[street_idx] if street_idx < 4 else f"street{street_idx}"

            if street_idx == 0:
                actor_order = [sb_name, bb_name]
                last_raise_to = bb_blind
                contributions = {sb_name: sb_blind, bb_name: bb_blind}
            else:
                actor_order = [bb_name, sb_name]
                last_raise_to = 0.0
                contributions = {n: 0.0 for n in stacks}

            actor_ptr = 0

            for tok in actions:
                actor = actor_order[actor_ptr % 2]
                pot_before = running_pot

                if tok == "k":
                    atype = "check"
                    if actor == gto_name:
                        gto_action_counts[street_name]["check"] += 1
                    else:
                        hero_action_counts[street_name]["check"] += 1
                    actor_ptr += 1

                elif tok == "c":
                    atype = "call"
                    call_amount = last_raise_to - contributions[actor]
                    call_amount = min(call_amount, stacks[actor])
                    stacks[actor] -= call_amount
                    contributions[actor] += call_amount
                    running_pot += call_amount
                    if actor == gto_name:
                        gto_action_counts[street_name]["call"] += 1
                    else:
                        hero_action_counts[street_name]["call"] += 1
                    actor_ptr += 1

                elif tok == "f":
                    atype = "fold"
                    if actor == gto_name:
                        gto_action_counts[street_name]["fold"] += 1
                    else:
                        hero_action_counts[street_name]["fold"] += 1
                    actor_ptr += 1

                elif tok.startswith("b"):
                    amount = parse_amount(tok)
                    # amount is the total bet TO (not the raise amount added)
                    added = amount - contributions[actor]
                    added = max(0, min(added, stacks[actor]))
                    stacks[actor] -= added
                    contributions[actor] += added
                    running_pot += added
                    last_raise_to = amount

                    # First bet on street vs re-raise
                    is_raise = any(c > 0 for name, c in contributions.items() if name != actor)
                    if is_raise:
                        atype = "raise"
                    else:
                        atype = "bet"

                    if actor == gto_name:
                        gto_action_counts[street_name][atype] += 1
                        gto_bets[street_name].append((amount, pot_before))
                    else:
                        hero_action_counts[street_name][atype] += 1
                        hero_bets[street_name].append((amount, pot_before))

                    # Raise resets the actor alternation — opponent goes next
                    actor_order = [actor_order[actor_ptr % 2], actor_order[(actor_ptr + 1) % 2]]
                    actor_order = [actor_order[1], actor_order[0]]
                    actor_ptr = 1  # opponent is next
                else:
                    actor_ptr += 1

            # End of street — settle the pot carry-over (no chip movement needed beyond what's tracked)

    # -----------------------------------------------------------------------
    # Report
    # -----------------------------------------------------------------------
    print("=" * 70)
    print("GTO WIZARD OPPONENT BETTING PATTERN ANALYSIS")
    print(f"Completed hands: {completed} | Skipped (in-progress): {skipped}")
    print("=" * 70)

    for street in STREET_NAMES:
        gc = gto_action_counts[street]
        hc = hero_action_counts[street]
        total_gto = sum(gc.values())
        total_hero = sum(hc.values())
        if total_gto == 0 and total_hero == 0:
            continue

        print(f"\n{'─'*70}")
        print(f"  STREET: {street.upper()}")
        print(f"{'─'*70}")

        # Action frequency table
        all_actions = sorted(set(list(gc.keys()) + list(hc.keys())))
        print(f"  {'Action':<10} {'GTO Wizard':>20} {'Stanford PokerLM':>20}")
        print(f"  {'':<10} {'count  %':>20} {'count  %':>20}")
        for act in all_actions:
            g = gc.get(act, 0)
            h = hc.get(act, 0)
            gpct = f"{g / total_gto * 100:.1f}%" if total_gto else "—"
            hpct = f"{h / total_hero * 100:.1f}%" if total_hero else "—"
            print(f"  {act:<10} {g:>10}  {gpct:>7}   {h:>10}  {hpct:>7}")

        # Bet/raise sizing
        gb = gto_bets[street]
        hb = hero_bets[street]

        if gb:
            pot_fracs_g = [amt / pot if pot > 0 else 0 for amt, pot in gb]
            bb_sizes_g = [amt / BB for amt, _ in gb]
            print(f"\n  GTO Wizard bet/raise sizing ({len(gb)} samples):")
            print(f"    Pot fraction  — mean: {statistics.mean(pot_fracs_g):.2f}x  "
                  f"median: {statistics.median(pot_fracs_g):.2f}x  "
                  f"stdev: {statistics.stdev(pot_fracs_g):.2f}x" if len(pot_fracs_g) > 1
                  else f"    Pot fraction  — mean: {statistics.mean(pot_fracs_g):.2f}x")
            print(f"    BB size       — mean: {statistics.mean(bb_sizes_g):.1f}bb  "
                  f"median: {statistics.median(bb_sizes_g):.1f}bb  "
                  f"min: {min(bb_sizes_g):.1f}bb  max: {max(bb_sizes_g):.1f}bb")

            # Bucket pot fractions
            buckets = {"micro(≤0.25x)": 0, "small(0.25-0.5x)": 0,
                       "half(0.5-0.75x)": 0, "pot(0.75-1.1x)": 0,
                       "overbet(>1.1x)": 0, "allin_ish(>5x)": 0}
            for pf in pot_fracs_g:
                if pf > 5:
                    buckets["allin_ish(>5x)"] += 1
                elif pf > 1.1:
                    buckets["overbet(>1.1x)"] += 1
                elif pf > 0.75:
                    buckets["pot(0.75-1.1x)"] += 1
                elif pf > 0.5:
                    buckets["half(0.5-0.75x)"] += 1
                elif pf > 0.25:
                    buckets["small(0.25-0.5x)"] += 1
                else:
                    buckets["micro(≤0.25x)"] += 1
            n = len(pot_fracs_g)
            print(f"    Sizing buckets:")
            for bname, cnt in buckets.items():
                bar = "█" * int(cnt / n * 30)
                print(f"      {bname:<22} {cnt:>3} ({cnt/n*100:5.1f}%)  {bar}")

        if hb:
            pot_fracs_h = [amt / pot if pot > 0 else 0 for amt, pot in hb]
            bb_sizes_h = [amt / BB for amt, _ in hb]
            print(f"\n  Stanford PokerLM bet/raise sizing ({len(hb)} samples):")
            print(f"    Pot fraction  — mean: {statistics.mean(pot_fracs_h):.2f}x  "
                  f"median: {statistics.median(pot_fracs_h):.2f}x  "
                  f"stdev: {statistics.stdev(pot_fracs_h):.2f}x" if len(pot_fracs_h) > 1
                  else f"    Pot fraction  — mean: {statistics.mean(pot_fracs_h):.2f}x")
            print(f"    BB size       — mean: {statistics.mean(bb_sizes_h):.1f}bb  "
                  f"median: {statistics.median(bb_sizes_h):.1f}bb  "
                  f"min: {min(bb_sizes_h):.1f}bb  max: {max(bb_sizes_h):.1f}bb")

    # -----------------------------------------------------------------------
    # Overall summary
    # -----------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("OVERALL BET/RAISE SIZING SUMMARY")
    print(f"{'='*70}")

    all_gto = [(amt, pot, s) for s in STREET_NAMES for amt, pot in gto_bets[s]]
    all_hero = [(amt, pot, s) for s in STREET_NAMES for amt, pot in hero_bets[s]]

    for label, data in [("GTO Wizard", all_gto), ("Stanford PokerLM", all_hero)]:
        if not data:
            continue
        pf_all = [amt / pot if pot > 0 else 0 for amt, pot, _ in data]
        bb_all = [amt / BB for amt, _, _ in data]
        print(f"\n  {label} — {len(data)} total bets/raises")
        print(f"    Pot fraction: mean={statistics.mean(pf_all):.2f}x  "
              f"median={statistics.median(pf_all):.2f}x  stdev={statistics.stdev(pf_all):.2f}x")
        print(f"    BB size:      mean={statistics.mean(bb_all):.1f}bb  "
              f"median={statistics.median(bb_all):.1f}bb")

    # -----------------------------------------------------------------------
    # GTO Wizard continuation bet (c-bet) analysis
    # -----------------------------------------------------------------------
    print(f"\n{'='*70}")
    print("GTO WIZARD C-BET / DONK-BET ANALYSIS (per position)")
    print(f"{'='*70}")

    # Track position-specific aggression on flop/turn/river
    pos_aggression = defaultdict(lambda: defaultdict(lambda: {"bet": 0, "check": 0, "call": 0, "fold": 0}))
    # pos_aggression[street][gto_position][action]

    for record in records:
        gs = record["game_state"]
        if not gs.get("is_hand_over") or gs.get("winnings") is None:
            continue

        players = gs["players"]
        pos_map = {p["position"]: p["name"] for p in players}
        sb_name = pos_map.get("SB", "")
        bb_name = pos_map.get("BB", "")

        gto_pos = "SB" if sb_name == "GTO Wizard" else "BB"

        history = gs["action_history"]
        streets = streets_from_history(history)
        blinds = record["game"]["blinds"]
        sb_blind, bb_blind = blinds[1], blinds[0]
        stacks = {p["name"]: record["game"]["starting_stack"] for p in players}
        stacks[sb_name] -= sb_blind
        stacks[bb_name] -= bb_blind
        running_pot = sb_blind + bb_blind

        for street_idx, actions in enumerate(streets):
            if street_idx == 0:
                continue  # skip preflop for c-bet analysis
            street_name = STREET_NAMES[street_idx] if street_idx < 4 else f"street{street_idx}"

            actor_order = [bb_name, sb_name]
            contributions = {n: 0.0 for n in stacks}
            last_raise_to = 0.0
            actor_ptr = 0

            for tok in actions:
                actor = actor_order[actor_ptr % 2]
                if actor != "GTO Wizard":
                    if tok.startswith("b"):
                        amount = parse_amount(tok)
                        added = amount - contributions[actor]
                        added = max(0, min(added, stacks.get(actor, 0)))
                        stacks[actor] = stacks.get(actor, 0) - added
                        contributions[actor] += added
                        running_pot += added
                        last_raise_to = amount
                        actor_order = [actor_order[(actor_ptr + 1) % 2], actor_order[actor_ptr % 2]]
                        actor_ptr = 1
                    elif tok == "c":
                        call_amount = last_raise_to - contributions[actor]
                        call_amount = min(call_amount, stacks.get(actor, 0))
                        stacks[actor] = stacks.get(actor, 0) - call_amount
                        contributions[actor] += call_amount
                        running_pot += call_amount
                        actor_ptr += 1
                    else:
                        actor_ptr += 1
                    continue

                # GTO Wizard's action
                if tok == "k":
                    pos_aggression[street_name][gto_pos]["check"] += 1
                    actor_ptr += 1
                elif tok == "c":
                    pos_aggression[street_name][gto_pos]["call"] += 1
                    call_amount = last_raise_to - contributions[actor]
                    call_amount = min(call_amount, stacks.get(actor, 0))
                    stacks[actor] = stacks.get(actor, 0) - call_amount
                    contributions[actor] += call_amount
                    running_pot += call_amount
                    actor_ptr += 1
                elif tok == "f":
                    pos_aggression[street_name][gto_pos]["fold"] += 1
                    actor_ptr += 1
                elif tok.startswith("b"):
                    pos_aggression[street_name][gto_pos]["bet"] += 1
                    amount = parse_amount(tok)
                    added = amount - contributions[actor]
                    added = max(0, min(added, stacks.get(actor, 0)))
                    stacks[actor] = stacks.get(actor, 0) - added
                    contributions[actor] += added
                    running_pot += added
                    last_raise_to = amount
                    actor_order = [actor_order[(actor_ptr + 1) % 2], actor_order[actor_ptr % 2]]
                    actor_ptr = 1

    for street in ["flop", "turn", "river"]:
        print(f"\n  {street.upper()} — GTO Wizard aggression by position")
        for pos in ["SB", "BB"]:
            d = pos_aggression[street][pos]
            total = sum(d.values())
            if total == 0:
                continue
            bet_pct = d["bet"] / total * 100
            chk_pct = d["check"] / total * 100
            call_pct = d["call"] / total * 100
            fold_pct = d["fold"] / total * 100
            print(f"    {pos}: n={total:>4}  bet={bet_pct:5.1f}%  check={chk_pct:5.1f}%  "
                  f"call={call_pct:5.1f}%  fold={fold_pct:5.1f}%")

    print()


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DATAFILE
    analyze(path)

"""Extract the hero's exact per-combo GTO strategy from a spot record.

The solve file's header lists explicit hole-card strings for each player's
range (`combos_oop` / `combos_ip`). A spot's `combo_data.strategy[j]` is the
action-frequency vector for the combo at `combo_data.{oop,ip}.idx[j]`, where
`idx` indexes into the header combo list. `strategy` aligns with the OOP
side when `to_act == "O"`, the IP side when `to_act == "I"`.
"""

from __future__ import annotations

from gto_lookup.iso import sort_cards


def normalize_strategy(entry, n_actions: int) -> list[float]:
    """Normalize a `combo_data.strategy` entry to a frequency list.

    The combo-v2 schema stores a pure strategy as a bare int (the chosen
    action index) and a mixed strategy as a list of `n_actions` floats.
    """
    if isinstance(entry, int):
        freqs = [0.0] * n_actions
        if 0 <= entry < n_actions:
            freqs[entry] = 1.0
        return freqs
    return list(entry)


def hand_key(hole: list[str]) -> str:
    """Canonical hand string: two cards rank/suit-sorted, concatenated.

    Matches the header combo format (e.g. '2dKc', '2d2h').
    """
    return "".join(sort_cards(hole))


def hero_combo_strategy(spot: dict, header: dict, hero_hole_canon: list[str]) -> dict | None:
    """Return hero's per-combo GTO strategy for this spot, or None if the
    hand is not in the acting player's range.

    Result dict:
      hand      — canonical hand key
      strategy  — list of frequencies aligned with spot['actions']
      equity    — combo equity
      ev        — combo EV (chips)
      weight    — combo weight (how often it reaches this spot)
    """
    to_act = spot["to_act"]  # 'O' or 'I'
    side = "oop" if to_act == "O" else "ip"
    combos = header["combos_oop"] if to_act == "O" else header["combos_ip"]
    cd = spot["combo_data"]
    cd_side = cd[side]

    key = hand_key(hero_hole_canon)
    try:
        header_idx = combos.index(key)
    except ValueError:
        return None  # hero hand not in the acting range at this spot

    idx_list = cd_side["idx"]
    try:
        row = idx_list.index(header_idx)
    except ValueError:
        return None

    n_actions = len(spot["actions"])
    return {
        "hand": key,
        "strategy": normalize_strategy(cd["strategy"][row], n_actions),
        "equity": cd_side["eq"][row],
        "ev": cd_side["ev"][row],
        "weight": cd_side["w"][row],
    }

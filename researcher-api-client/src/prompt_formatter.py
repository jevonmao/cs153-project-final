"""Translation layer between GTOWizard API response and LLM prompt format.

Converts GameServiceResponse → natural-language prompt, and parses
natural-language action strings → ActRequest for the API.
"""

import re

from models import ActRequest, GameServiceResponse

# Position action orders
_PREFLOP_ORDER_HUNL = ["SB", "BB"]
_POSTFLOP_ORDER_HUNL = ["BB", "SB"]
_PREFLOP_ORDER_6MAX = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]
_POSTFLOP_ORDER_6MAX = ["SB", "BB", "UTG", "HJ", "CO", "BTN"]

_RANK_NAMES = {
    "2": "Two", "3": "Three", "4": "Four", "5": "Five", "6": "Six",
    "7": "Seven", "8": "Eight", "9": "Nine", "T": "Ten",
    "J": "Jack", "Q": "Queen", "K": "King", "A": "Ace",
}
_SUIT_NAMES = {"s": "Spade", "h": "Heart", "d": "Diamond", "c": "Club"}


# ---------------------------------------------------------------------------
# Card formatting
# ---------------------------------------------------------------------------


def _format_card(card: str) -> str:
    """'Kd' → 'King of Diamond'"""
    return f"{_RANK_NAMES[card[0].upper()]} of {_SUIT_NAMES[card[1].lower()]}"


def _parse_cards(card_str: str) -> list[str]:
    """Split a concatenated card string into individual 2-char cards."""
    return [card_str[i:i + 2] for i in range(0, len(card_str), 2)]


def _format_hole_cards(hole_cards: str) -> str:
    """'KdJs' → '[King of Diamond and Jack of Spade]'"""
    cards = _parse_cards(hole_cards)
    return f"[{_format_card(cards[0])} and {_format_card(cards[1])}]"


def _format_board_group(cards: list[str]) -> str:
    """Format 1–5 cards as English, Oxford-comma style for the last pair."""
    fmt = [_format_card(c) for c in cards]
    if len(fmt) == 1:
        return fmt[0]
    if len(fmt) == 2:
        return f"{fmt[0]} and {fmt[1]}"
    return ", ".join(fmt[:-1]) + f", and {fmt[-1]}"


def _board_by_street(board_cards: str) -> dict[str, str]:
    """Return per-street board card descriptions from the cumulative board."""
    cards = _parse_cards(board_cards) if board_cards else []
    result: dict[str, str] = {}
    if len(cards) >= 3:
        result["flop"] = _format_board_group(cards[:3])
    if len(cards) >= 4:
        result["turn"] = _format_card(cards[3])
    if len(cards) >= 5:
        result["river"] = _format_card(cards[4])
    return result


# ---------------------------------------------------------------------------
# Action history simulation
# ---------------------------------------------------------------------------


def _split_streets(action_history: list[str]) -> list[list[str]]:
    streets: list[list[str]] = []
    current: list[str] = []
    for token in action_history:
        if token == "_":
            streets.append(current)
            current = []
        else:
            current.append(token)
    # Always append the trailing street, even when empty: a history ending in
    # `_` means the previous street completed and the hero is now first-to-act
    # on the next street with zero actions yet. Dropping that empty street
    # would skip the "The flop/turn/river comes [cards]" narrative for
    # first-to-act spots — exactly the case that yielded 33% of postflop
    # training prompts with no board info in v3 before the fix.
    streets.append(current)
    return streets


def _action_order(active_positions: list[str], is_preflop: bool, num_players: int) -> list[str]:
    if num_players == 2:
        full = _PREFLOP_ORDER_HUNL if is_preflop else _POSTFLOP_ORDER_HUNL
    else:
        full = _PREFLOP_ORDER_6MAX if is_preflop else _POSTFLOP_ORDER_6MAX
    return [p for p in full if p in active_positions]


def _fmt_amount(amount: float) -> str:
    return str(int(amount)) if amount == int(amount) else str(amount)


def _simulate_round(
    actions: list[str],
    order: list[str],
    initial_bet: float,
) -> list[tuple[str, str, float | None]]:
    """
    Walk through action tokens and attribute each to a position.
    Returns list of (position, verb, amount_or_None).
    """
    result: list[tuple[str, str, float | None]] = []
    active = list(order)
    current_bet = initial_bet
    pos_idx = 0

    for action in actions:
        if not active:
            break
        pos = active[pos_idx % len(active)]

        if action == "f":
            result.append((pos, "fold", None))
            active.remove(pos)
            if not active:
                break
            pos_idx = pos_idx % len(active)
        elif action == "k":
            result.append((pos, "check", None))
            pos_idx = (pos_idx + 1) % len(active)
        elif action == "c":
            result.append((pos, "call", None))
            pos_idx = (pos_idx + 1) % len(active)
        elif action.startswith("b"):
            amount = float(action[1:])
            verb = "bet" if current_bet == 0 or amount <= current_bet else "raise"
            current_bet = max(current_bet, amount)
            result.append((pos, verb, amount))
            pos_idx = (pos_idx + 1) % len(active)

    return result


def _reconstruct_streets(
    action_history: list[str],
    all_positions: list[str],
    blinds: list[float],
) -> list[list[tuple[str, str, float | None]]]:
    """
    Return per-street attributed actions as (position, verb, amount|None).
    Folds are included so callers can track active players.
    """
    streets = _split_streets(action_history)
    result: list[list[tuple[str, str, float | None]]] = []
    active = list(all_positions)
    num_players = len(all_positions)

    for i, street_actions in enumerate(streets):
        is_preflop = i == 0
        order = _action_order(active, is_preflop, num_players)

        if is_preflop:
            # First 2 tokens are blind posts (SB and BB); skip them.
            meaningful = street_actions[2:] if len(street_actions) >= 2 else street_actions
            attributed = _simulate_round(meaningful, order, blinds[0])
        else:
            attributed = _simulate_round(street_actions, order, 0.0)

        for pos, verb, _ in attributed:
            if verb == "fold" and pos in active:
                active.remove(pos)

        result.append(attributed)

    return result


# ---------------------------------------------------------------------------
# Narrative construction
# ---------------------------------------------------------------------------


def _join_actions(phrases: list[str]) -> str:
    if not phrases:
        return ""
    if len(phrases) == 1:
        return phrases[0]
    if len(phrases) == 2:
        return f"{phrases[0]}, and {phrases[1]}"
    return ", ".join(phrases[:-1]) + f", and {phrases[-1]}"


def _to_phrases(attributed: list[tuple[str, str, float | None]], skip_folds: bool = True) -> list[str]:
    phrases = []
    for pos, verb, amount in attributed:
        if skip_folds and verb == "fold":
            continue
        if amount is not None:
            phrases.append(f"{pos} {verb} {_fmt_amount(amount)} chips")
        else:
            phrases.append(f"{pos} {verb}")
    return phrases


def _build_street_narrative(
    street_idx: int,
    attributed: list[tuple[str, str, float | None]],
    board_by_street: dict[str, str],
    has_folds_preflop: bool,
) -> str:
    street_name = ["preflop", "flop", "turn", "river"][min(street_idx, 3)]
    phrases = _to_phrases(attributed, skip_folds=True)

    if street_idx == 0:
        if not phrases:
            return ""
        line = f"Before the flop, {_join_actions(phrases)}."
        if has_folds_preflop:
            line += " Assume that all other players that is not mentioned folded."
        return line

    board_desc = board_by_street.get(street_name, "")
    if phrases:
        return f"The {street_name} comes {board_desc}, then {_join_actions(phrases)}."
    return f"The {street_name} comes {board_desc}."


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def format_prompt(response: GameServiceResponse) -> str:
    """Convert a GTOWizard API GameServiceResponse to an LLM-readable prompt."""
    game = response.game
    gs = response.game_state

    hero = next((p for p in gs.players if p.hole_cards is not None), None)
    if hero is None:
        raise ValueError("No hero found: no player has hole_cards in this game state")

    all_positions = [p.position for p in gs.players]
    num_players = len(all_positions)
    assert hero.hole_cards is not None
    hero_cards = _format_hole_cards(hero.hole_cards)

    game_type = (
        "Heads Up No Limit Texas Holdem"
        if num_players == 2
        else f"{num_players}-handed No Limit Texas Holdem"
    )

    # API returns blinds as [BB, SB] (e.g. HUNL 200BB → [100.0, 50.0]).
    bb = game.blinds[0]
    sb = game.blinds[1]
    starting = game.starting_stack

    attributed_streets = _reconstruct_streets(gs.action_history, all_positions, game.blinds)
    board = _board_by_street(gs.board_cards)

    has_folds_preflop = any(
        entry[1] == "fold"
        for entry in (attributed_streets[0] if attributed_streets else [])
    )

    narratives = [
        _build_street_narrative(i, attrs, board, has_folds_preflop)
        for i, attrs in enumerate(attributed_streets)
    ]
    narratives = [n for n in narratives if n]

    pot = gs.total_pot
    positions_str = ", ".join(all_positions)

    _LEGAL_NAMES = {"k": "check", "c": "call", "f": "fold", "b": "bet/raise"}
    legal_english = [_LEGAL_NAMES[a] for a in ("k", "c", "f", "b") if a in gs.legal_actions]
    constraint_lines = [
        f"Your current stack: {_fmt_amount(hero.stack)} chips.",
        f"Legal actions: {', '.join(legal_english)}.",
    ]
    if "b" in gs.legal_actions and gs.raise_range is not None:
        rng = gs.raise_range
        constraint_lines.append(
            f"If you bet or raise, the amount must be between "
            f"{_fmt_amount(rng.min)} and {_fmt_amount(rng.max)} chips "
            f"(your stack is {_fmt_amount(hero.stack)} chips)."
        )

    lines = [
        f"You are a specialist in playing {game_type}. The following will be a game scenario and you need to make the optimal decision.",
        "",
        "Here is a game summary:",
        "",
        f"The small blind is {_fmt_amount(sb)} chips and the big blind is {_fmt_amount(bb)} chips. Everyone started with {_fmt_amount(starting)} chips.",
        f"The player positions involved in this game are {positions_str}.",
        f"In this hand, your position is {hero.position}, and your holding is {hero_cards}.",
        *narratives,
        "",
        "",
        "Now it is your turn to make a move.",
        f"To remind you, the current pot size is {_fmt_amount(pot)} chips, and your holding is {hero_cards}.",
        *constraint_lines,
        "",
        "Decide on an action based on the strength of your hand on this board, your position, and actions before you. Do not explain your answer.",
        "Your optimal action is:",
    ]
    return "\n".join(lines)


def pokerbench_instruction_as_user_prompt(instruction: str) -> str:
    """Normalize a PokerBench HF/JSON ``instruction`` string for chat templates.

    PokerBench instructions follow the same narrative layout as ``format_prompt`` would
    produce for an equivalent ``GameServiceResponse``.
    """
    return instruction.strip()


def parse_action_input(action_str: str, response: GameServiceResponse) -> ActRequest:
    """
    Parse a natural-language action string into an ActRequest.

    Accepted inputs (case-insensitive):
        check / k
        call / c
        fold / f
        bet <amount>
        raise <amount>
        all in / allin / shove  → bets the maximum legal raise
    """
    text = action_str.strip().lower()

    if text in ("check", "k"):
        return ActRequest(action="k")
    if text in ("call", "c"):
        return ActRequest(action="c")
    if text in ("fold", "f"):
        return ActRequest(action="f")

    if text in ("all in", "allin", "all-in", "shove"):
        rng = response.game_state.raise_range
        if rng is None:
            raise ValueError("All-in not available: no raise range in current game state")
        return ActRequest(action="b", amount=int(rng.max))

    m = re.match(r"^(?:bet|raise|b)(?:\s+(?:by|to))?\s+(\d+(?:\.\d+)?)", text)
    if m:
        return ActRequest(action="b", amount=int(float(m.group(1))))

    raise ValueError(
        f"Cannot parse action '{action_str}'. "
        "Use: check, call, fold, bet <N>, raise <N>, or all in."
    )
